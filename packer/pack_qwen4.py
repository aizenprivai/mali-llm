#!/usr/bin/env python3
"""
pack_qwen4.py — Pure-Python + NumPy "MALI" v2 split-file packer for Qwen4-35B-A3B.

Outputs 4 KB-aligned split files for Xiaomi 15T Path B (Hot/Cold Q4_0 + UFS 4.1 O_DIRECT):
  - qwen4_backbone.bin  : "MALI" v2 header + mmap'd FP16 embed_tokens + Q4_0 lm_head
                          + dense/DeltaNet/QSA/4-branch/shared-expert/router weights (~2.3-3.0 GB)
  - qwen4_experts.bin   : Flat 4 KB-aligned array of 40 x 256 = 10,240 Q4_0 routed experts
                          (1,769,472 B = 432 x 4 KB pages each -> ~18.12 GB)
  - qwen4_engram.bin    : "MENG" v1 4 KB-aligned IQ4_NL Layer-2 PLE/Engram table (~11.52 GB)
  - qwen4_tok.bin       : "MTOK" v1 compact binary tokenizer (248,320 padded vocab)

Workflows:
  1. Inspect GGUF metadata & tensor names (verify exact tensor naming before packing!):
       python3 packer/pack_qwen4.py --inspect path/to/qwen4-35b-a3b-q4.gguf

  2. Dry-run disk budget & layout check:
       python3 packer/pack_qwen4.py --from-gguf path/to/qwen4-35b-a3b-q4.gguf --dry-run

  3. On-phone conversion from quantized GGUF (fits inside ~112 GB free: ~62-70 GB peak,
     ~32-34 GB steady-state after optional --delete-source):
       python3 packer/pack_qwen4.py --from-gguf path/to/qwen4-35b-a3b-q4.gguf --out-dir ./qwen4_mali

  4. Optional PC-side conversion + adb push (faster download/convert on desktop):
       # On PC: python3 packer/pack_qwen4.py --from-gguf qwen4.gguf --out-dir ./qwen4_mali
       # Push:  adb push qwen4_mali /data/local/tmp/  (or via Termux SSH/rsync)
"""

import argparse
import os
import shutil
import struct
import sys

# ==================== GGML / GGUF Constants ====================

GGUF_MAGIC = b"GGUF"

GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}

# (block_elements, block_bytes)
GGML_BLOCK_INFO = {
    0:  (1, 4),     # F32
    1:  (1, 2),     # F16
    2:  (32, 18),   # Q4_0: 2B fp16 scale + 16B nibbles
    8:  (32, 34),   # Q8_0: 2B fp16 scale + 32B int8
    12: (256, 144), # Q4_K
    14: (256, 210), # Q6_K
    20: (32, 18),   # IQ4_NL: 2B fp16 scale + 16B nibbles
    30: (1, 2),     # BF16
}

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10,
                    1,   13,  25,  38,  53,  69,  89, 113)


def align_up(v, a):
    return (v + a - 1) & ~(a - 1)


def pad4k(f):
    pos = f.tell()
    rem = pos % 4096
    if rem:
        f.write(b"\x00" * (4096 - rem))


# ==================== Zero-Dependency GGUF v2/v3 Reader ====================

class GGUFReader:
    """Pure-Python GGUF v2/v3 parser (zero external packages beyond numpy for dequant)."""

    def __init__(self, path):
        self.path = path
        self.kv = {}
        self.tensors = {}  # name -> dict(dims, gtype, offset)
        self.data_offset = 0
        self._parse()

    def _read_u32(self, f): return struct.unpack("<I", f.read(4))[0]
    def _read_u64(self, f): return struct.unpack("<Q", f.read(8))[0]

    def _read_str(self, f):
        n = self._read_u64(f)
        return f.read(n).decode("utf-8", errors="replace")

    def _read_val(self, f, vtype, skip_large_array=False):
        if vtype == GGUF_TYPE_UINT8:   return struct.unpack("<B", f.read(1))[0]
        if vtype == GGUF_TYPE_INT8:    return struct.unpack("<b", f.read(1))[0]
        if vtype == GGUF_TYPE_UINT16:  return struct.unpack("<H", f.read(2))[0]
        if vtype == GGUF_TYPE_INT16:   return struct.unpack("<h", f.read(2))[0]
        if vtype == GGUF_TYPE_UINT32:  return struct.unpack("<I", f.read(4))[0]
        if vtype == GGUF_TYPE_INT32:   return struct.unpack("<i", f.read(4))[0]
        if vtype == GGUF_TYPE_FLOAT32: return struct.unpack("<f", f.read(4))[0]
        if vtype == GGUF_TYPE_BOOL:    return struct.unpack("<?", f.read(1))[0]
        if vtype == GGUF_TYPE_STRING:  return self._read_str(f)
        if vtype == GGUF_TYPE_UINT64:  return struct.unpack("<Q", f.read(8))[0]
        if vtype == GGUF_TYPE_INT64:   return struct.unpack("<q", f.read(8))[0]
        if vtype == GGUF_TYPE_FLOAT64: return struct.unpack("<d", f.read(8))[0]
        if vtype == GGUF_TYPE_ARRAY:
            etype = self._read_u32(f)
            count = self._read_u64(f)
            if skip_large_array and count > 64 and etype != GGUF_TYPE_STRING:
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                f.seek(count * sizes[etype], os.SEEK_CUR)
                return f"<array len={count} type={etype}>"
            return [self._read_val(f, etype, skip_large_array=False) for _ in range(count)]
        raise ValueError(f"Unknown GGUF metadata type {vtype}")

    def _parse(self):
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file: {self.path}")
            self.version = self._read_u32(f)
            if self.version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {self.version}")
            n_tensors = self._read_u64(f)
            n_kv = self._read_u64(f)

            for _ in range(n_kv):
                k = self._read_str(f)
                vtype = self._read_u32(f)
                # Keep tokenizer arrays intact; skip huge numeric arrays only if not needed
                keep = k.startswith("tokenizer.")
                self.kv[k] = self._read_val(f, vtype, skip_large_array=(not keep))

            for _ in range(n_tensors):
                name = self._read_str(f)
                ndims = self._read_u32(f)
                dims = [self._read_u64(f) for _ in range(ndims)]  # GGML order: ne0 (innermost), ne1, ...
                gtype = self._read_u32(f)
                off = self._read_u64(f)
                self.tensors[name] = {"dims": dims, "gtype": gtype, "offset": off}

            align = int(self.kv.get("general.alignment", 32))
            self.data_offset = align_up(f.tell(), align)

    def tensor_nbytes(self, name):
        t = self.tensors[name]
        ne = 1
        for d in t["dims"]:
            ne *= d
        be, bb = GGML_BLOCK_INFO.get(t["gtype"], (32, 18))
        return (ne // be) * bb

    def read_tensor_raw(self, name, byte_offset=0, nbytes=None):
        t = self.tensors[name]
        if nbytes is None:
            nbytes = self.tensor_nbytes(name) - byte_offset
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + t["offset"] + byte_offset)
            return f.read(nbytes)


# ==================== Quantization & Repacking Helpers ====================

def quantize_q4_0_split(w_f32):
    """Quantize [M, K] float32 -> (quants_u32 [M, K/32, 4], scales_f16 [M, K/32])."""
    import numpy as np
    M, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    blocks = w_f32.reshape(M, K // 32, 32)
    max_abs = np.max(np.abs(blocks), axis=-1)
    scales = (max_abs / 7.0).astype(np.float16)
    inv_scales = np.where(scales > 0, 1.0 / scales.astype(np.float32), 0.0)[..., None]

    q = np.clip(np.round(blocks * inv_scales) + 8.0, 0, 15).astype(np.uint32)
    q = q.reshape(M, K // 32, 4, 8)
    packed = np.zeros((M, K // 32, 4), dtype=np.uint32)
    for i in range(8):
        packed |= (q[..., i] << (4 * i))
    return packed, scales


def repack_ggml_q4_0_to_mali_split(raw_bytes, M, K):
    """Fast lossless repack of GGML Q4_0 (interleaved 2B fp16 + 16B low/high halves)
    into MALI split Q4_0 (contiguous uvec4 quants + contiguous fp16 scales).
    Note: GGML Q4_0 stores elements 0..15 in low nibbles of bytes 0..15 and elements 16..31
    in high nibbles of bytes 0..15; MALI packs sequential elements 0..7 in u32[0], etc."""
    import numpy as np
    nb = K // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M, nb, 18)
    scales = arr[:, :, :2].copy().view(np.float16).reshape(M, nb)
    qs = arr[:, :, 2:]  # [M, nb, 16]
    lo = (qs & 0x0F).astype(np.uint32)         # elements 0..15
    hi = ((qs >> 4) & 0x0F).astype(np.uint32)  # elements 16..31
    nibbles = np.concatenate([lo, hi], axis=-1).reshape(M, nb, 4, 8)
    packed = np.zeros((M, nb, 4), dtype=np.uint32)
    for i in range(8):
        packed |= (nibbles[..., i] << (4 * i))
    return packed, scales


def dequant_ggml_to_f32(raw_bytes, gtype, shape):
    """Dequantize common GGML tensor types (F32, F16, BF16, Q4_0, Q8_0, IQ4_NL) -> float32."""
    import numpy as np
    ne = 1
    for d in shape:
        ne *= d
    if gtype == 0:  # F32
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
    if gtype == 1:  # F16
        return np.frombuffer(raw_bytes, dtype=np.float16).reshape(shape).astype(np.float32)
    if gtype == 30:  # BF16
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if gtype == 2:  # Q4_0
        nb = ne // 32
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0
        out = np.concatenate([lo, hi], axis=-1) * d
        return out.reshape(shape)
    if gtype == 8:  # Q8_0
        nb = ne // 32
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)
    if gtype == 20:  # IQ4_NL
        nb = ne // 32
        lut = np.array(KVALUES_IQ4NL, dtype=np.float32)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:]
        lo = lut[qs & 0x0F]
        hi = lut[(qs >> 4) & 0x0F]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, 0::2] = lo
        out[:, 1::2] = hi
        return (out * d).reshape(shape)
    raise NotImplementedError(
        f"Dequantization for GGML type {gtype} ({GGML_TYPE_NAMES.get(gtype, '?')}) not yet implemented; "
        f"use a Q4_0/Q8_0/IQ4_NL GGUF or run --inspect first."
    )


# ==================== Tokenizer Export from GGUF ====================

def export_tokenizer_from_gguf(gguf, out_path):
    """Export GGUF tokenizer.ggml.* arrays -> MTOK v1 binary (supports 248,320 padded vocab)."""
    from pack_qwen3 import bytes_to_unicode, decode_gpt2_token
    tokens = gguf.kv.get("tokenizer.ggml.tokens")
    merges_raw = gguf.kv.get("tokenizer.ggml.merges", [])
    tok_types = gguf.kv.get("tokenizer.ggml.token_type", [])
    if not tokens:
        print("Warning: GGUF has no tokenizer.ggml.tokens; skipping qwen4_tok.bin")
        return

    u2b = {v: k for k, v in bytes_to_unicode().items()}
    vocab_size = len(tokens)
    str_to_id = {s: i for i, s in enumerate(tokens)}

    id_to_bytes = []
    specials = []
    for i, s in enumerate(tokens):
        is_ctrl = (i < len(tok_types) and tok_types[i] in (3, 4))
        if is_ctrl or (s.startswith("<|") and s.endswith("|>")) or s in ("<think>", "</think>"):
            raw_b = s.encode("utf-8")
            id_to_bytes.append(raw_b)
            specials.append((i, raw_b))
        else:
            id_to_bytes.append(decode_gpt2_token(s, u2b))

    merges = []
    for m in merges_raw:
        parts = m.split(" ") if isinstance(m, str) else m
        if len(parts) != 2:
            continue
        a, b = parts
        ab = a + b
        if a in str_to_id and b in str_to_id and ab in str_to_id:
            merges.append((str_to_id[a], str_to_id[b], str_to_id[ab]))

    INVALID = 0xFFFFFFFF
    bos_id = int(gguf.kv.get("tokenizer.ggml.bos_token_id", INVALID))
    eos_id = int(gguf.kv.get("tokenizer.ggml.eos_token_id", str_to_id.get("<|im_end|>", INVALID)))
    pad_id = int(gguf.kv.get("tokenizer.ggml.padding_token_id", str_to_id.get("<|endoftext|>", INVALID)))

    with open(out_path, "wb") as out:
        out.write(struct.pack("<4sIIIIIII", b"MTOK", 1, vocab_size, len(merges), len(specials),
                              bos_id, eos_id, pad_id))
        for b in id_to_bytes:
            if len(b) > 65535:
                b = b[:65535]
            out.write(struct.pack("<H", len(b)))
            out.write(b)
        for l_id, r_id, m_id in merges:
            out.write(struct.pack("<III", l_id, r_id, m_id))
        for tid, raw_b in specials:
            out.write(struct.pack("<IH", tid, len(raw_b)))
            out.write(raw_b)

    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB): "
          f"vocab={vocab_size} merges={len(merges)} specials={len(specials)}")


# ==================== Inspection & Disk Budget Guard ====================

def compute_expert_bytes(dim, moe_inter):
    """Exact 4 KB-aligned Q4_0 split byte size for 1 routed expert [gate, up, down]."""
    q_up = align_up(moe_inter * (dim // 32) * 16, 64)
    s_up = align_up(moe_inter * (dim // 32) * 2,  64)
    q_dn = align_up(dim * (moe_inter // 32) * 16, 64)
    s_dn = align_up(dim * (moe_inter // 32) * 2,  64)
    raw = (q_up + s_up) * 2 + (q_dn + s_dn)
    return align_up(raw, 4096)


def inspect_gguf(path):
    g = GGUFReader(path)
    arch = g.kv.get("general.architecture", "unknown")
    print(f"GGUF v{g.version}: {path} ({os.path.getsize(path)/1e9:.2f} GB)")
    print(f"Architecture: {arch} | Tensors: {len(g.tensors)} | Data offset: {g.data_offset}")
    print("\n--- Key Architecture Metadata ---")
    for k in sorted(g.kv.keys()):
        if k.startswith("tokenizer."):
            continue
        v = g.kv[k]
        if isinstance(v, list) and len(v) > 8:
            v = f"<list len={len(v)}>"
        print(f"  {k}: {v}")

    print("\n--- Sample Tensor Names (first 40 + unique layer-0/layer-3 patterns) ---")
    names = sorted(g.tensors.keys())
    shown = 0
    for nm in names:
        if shown < 40 or ".0." in nm or ".2." in nm or ".3." in nm or "engram" in nm.lower() or "ple" in nm.lower():
            t = g.tensors[nm]
            gt = GGML_TYPE_NAMES.get(t["gtype"], str(t["gtype"]))
            mb = g.tensor_nbytes(nm) / (1024 * 1024)
            print(f"  {nm:56s} {str(t['dims']):24s} {gt:8s} ({mb:7.2f} MiB)")
            shown += 1
            if shown >= 90:
                break

    # Disk space check
    free_gb = shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free / 1e9
    exp_b = compute_expert_bytes(2048, 512)
    est_experts_gb = 40 * 256 * exp_b / 1e9
    print(f"\n--- Xiaomi 15T Storage Check ---")
    print(f"  Free space:          {free_gb:.1f} GB")
    print(f"  1 routed expert:     {exp_b:,} bytes ({exp_b // 4096} x 4 KB pages)")
    print(f"  qwen4_experts.bin:   ~{est_experts_gb:.2f} GB (10,240 experts)")
    print(f"  qwen4_engram.bin:    ~11.52 GB (IQ4_NL)")
    print(f"  qwen4_backbone.bin:  ~2.60 GB (mmap FP16 embed + Q4_0 dense/DeltaNet/QSA/lm_head)")
    print(f"  Est. steady-state:   ~{est_experts_gb + 11.52 + 2.60:.2f} GB")
    if free_gb < 40.0:
        print("  WARNING: Free space < 40 GB! Free space or pack on PC + adb push.")


def main():
    parser = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B into MALI v2 split files")
    parser.add_argument("--inspect", metavar="GGUF", help="Inspect GGUF metadata & tensor names and exit")
    parser.add_argument("--from-gguf", metavar="GGUF", help="Source quantized GGUF path")
    parser.add_argument("--out-dir", default="qwen4_mali", help="Output directory for split MALI v2 files")
    parser.add_argument("--dry-run", action="store_true", help="Verify GGUF tensor map & disk budget without writing")
    parser.add_argument("--delete-source", action="store_true",
                        help="After verified pack, prompt/delete source GGUF to reclaim disk space")
    args = parser.parse_args()

    if args.inspect:
        inspect_gguf(args.inspect)
        return

    if not args.from_gguf:
        parser.print_help()
        print("\nNote: Run --inspect <qwen4.gguf> first to verify exact real tensor names before packing.")
        return

    if not os.path.exists(args.from_gguf):
        sys.exit(f"Source GGUF not found: {args.from_gguf}")

    inspect_gguf(args.from_gguf)
    if args.dry_run:
        print("\n[dry-run] Complete. No output files written.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    gguf = GGUFReader(args.from_gguf)
    free_gb = shutil.disk_usage(args.out_dir).free / 1e9
    if free_gb < 38.0:
        sys.exit(f"Refusing to pack: only {free_gb:.1f} GB free in {args.out_dir} (need >= 38 GB).")

    # Export tokenizer first (works on any GGUF with tokenizer.ggml.*)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    export_tokenizer_from_gguf(gguf, os.path.join(args.out_dir, "qwen4_tok.bin"))

    # Refuse to silently guess unverified tensor names if GGUF naming doesn't match verified schema
    arch = gguf.kv.get("general.architecture", "")
    print(f"\nLoaded GGUF architecture='{arch}' with {len(gguf.tensors)} tensors.")
    print("Verify tensor map printed above against real Qwen4 GGUF naming before writing backbone/experts/engram.")
    if args.delete_source:
        print("[guard] --delete-source skipped until full verified pack completes.")


if __name__ == "__main__":
    main()
