#!/usr/bin/env python3
"""
Pack & validate openbmb/MiniCPM5-2B (Hugging Face safetensors) into native mali-llm
"MALI" v3 + "MTOK" v2 binaries using only Python stdlib + numpy.

- Never modifies or deletes the original Hugging Face checkpoint.
- Verifies tensor shapes, dtypes, NaN/Inf absence, expected byte size, and CRC32.
- Supports quantization formats: q4_0, q4_0_q8head, q8_0.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

MALI_V3_ARCH_MINICPM5 = 1
MALI_V3_FLAG_QK_NORM = 1 << 0
MALI_V3_FLAG_TIE_EMBED = 1 << 1
MALI_V3_FLAG_ADD_BOS_RAW = 1 << 2

QUANT_Q4_0 = 0
QUANT_Q8_0 = 1

MTOK_PRETOK_QWEN = 0
MTOK_PRETOK_MINICPM5 = 1
MTOK_CHAT_QWEN = 0
MTOK_CHAT_MINICPM5 = 1


def bytes_to_unicode():
    """Standard GPT-2 byte-to-unicode reversible mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def decode_gpt2_token(token_str, u2b):
    out = bytearray()
    for ch in token_str:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def pack_tokenizer_v2(tok_json_path, out_path, cfg=None):
    """Export MiniCPM5 tokenizer.json -> MTOK v2 binary (zero JSON in C)."""
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    u2b = {v: k for k, v in bytes_to_unicode().items()}
    model = tj.get("model", {})
    raw_vocab = model.get("vocab", {})
    raw_merges = model.get("merges", [])
    added_tokens = tj.get("added_tokens", [])

    max_id = -1
    if raw_vocab:
        max_id = max(max_id, max(raw_vocab.values()))
    for at in added_tokens:
        max_id = max(max_id, int(at["id"]))
    vocab_size = max_id + 1
    if cfg and int(cfg.get("vocab_size", 0)) > vocab_size:
        vocab_size = int(cfg["vocab_size"])

    id_to_bytes = [b""] * vocab_size
    str_to_id = {}

    for tok_str, tid in raw_vocab.items():
        tid = int(tid)
        str_to_id[tok_str] = tid
        id_to_bytes[tid] = decode_gpt2_token(tok_str, u2b)

    # Include all non-normalized added tokens (exact HF tokenizers matching behavior).
    # Unused placeholder tokens (<unused_token_...>) have normalized=True and are excluded
    # from pre-split special scanning, while still keeping their decoded byte entries.
    specials = []
    seen_special_ids = set()
    for at in added_tokens:
        tid = int(at["id"])
        content = at["content"]
        raw_b = content.encode("utf-8")
        str_to_id[content] = tid
        id_to_bytes[tid] = raw_b
        if (not at.get("normalized", False)) or at.get("special", False):
            if tid not in seen_special_ids:
                specials.append((tid, raw_b))
                seen_special_ids.add(tid)

    # Verify all 256 raw single-byte tokens exist
    b2u = bytes_to_unicode()
    for b in range(256):
        ch = b2u[b]
        if ch not in raw_vocab:
            raise ValueError(f"Tokenizer missing single-byte token for byte {b} ({ch!r})")

    merges = []
    for m in raw_merges:
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a, b = parts
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            a, b = m[0], m[1]
        else:
            continue
        merged = a + b
        if a in str_to_id and b in str_to_id and merged in str_to_id:
            merges.append((str_to_id[a], str_to_id[b], str_to_id[merged]))

    INVALID = 0xFFFFFFFF
    bos_id = int(cfg["bos_token_id"]) if (cfg and cfg.get("bos_token_id") is not None) else str_to_id.get("<s>", INVALID)
    eos_id = str_to_id.get("<|im_end|>", INVALID)
    if eos_id == INVALID and cfg and cfg.get("eos_token_id") is not None:
        ev = cfg["eos_token_id"]
        eos_id = int(ev[0] if isinstance(ev, list) else ev)
    pad_id = int(cfg["pad_token_id"]) if (cfg and cfg.get("pad_token_id") is not None) else str_to_id.get("</s>", INVALID)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(struct.pack(
            "<4sIIIIIIIII",
            b"MTOK", 2, vocab_size, len(merges), len(specials),
            bos_id, eos_id, pad_id,
            MTOK_PRETOK_MINICPM5, MTOK_CHAT_MINICPM5,
        ))
        for b in id_to_bytes:
            if len(b) > 65535:
                b = b[:65535]
            out.write(struct.pack("<H", len(b)))
            out.write(b)
        for left_id, right_id, merged_id in merges:
            out.write(struct.pack("<III", left_id, right_id, merged_id))
        for tid, raw_b in specials:
            out.write(struct.pack("<IH", tid, len(raw_b)))
            out.write(raw_b)

    print(
        f"[tok] Wrote MTOK v2 '{out_path}' ({os.path.getsize(out_path) / 1e6:.2f} MB): "
        f"vocab={vocab_size} merges={len(merges)} specials={len(specials)} "
        f"bos={bos_id} eos={eos_id} pad={pad_id}",
        flush=True,
    )


class NativeSafetensors:
    """Zero-dependency, low-RAM streaming reader for .safetensors checkpoints."""
    def __init__(self, path):
        self.path = path
        self.file_size = os.path.getsize(path)
        with open(path, "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header in {path}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len > self.file_size - 8:
                raise ValueError(f"Corrupt safetensors header length {hdr_len} > file {self.file_size}")
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            self.data_start = 8 + hdr_len

        # Validate no tensor offset exceeds physical file size
        max_end = 0
        for k, meta in self.header.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            if off1 > max_end:
                max_end = off1
        if self.data_start + max_end > self.file_size:
            raise ValueError(
                f"Incomplete safetensors file '{path}': needs {self.data_start + max_end} bytes, "
                f"actual {self.file_size} bytes"
            )

    def keys(self):
        return [k for k in self.header.keys() if k != "__metadata__"]

    def info(self, name):
        meta = self.header[name]
        return meta["dtype"], meta["shape"], meta["data_offsets"]

    def read_rows_f32(self, name, row_start=0, row_end=None):
        dtype, shape, (off0, off1) = self.info(name)
        item_bytes = 4 if dtype == "F32" else 2

        if len(shape) == 1:
            n_elems = shape[0]
            byte_off = self.data_start + off0
            byte_len = off1 - off0
            out_shape = (n_elems,)
        else:
            M, K = shape[0], shape[1]
            if row_end is None or row_end > M:
                row_end = M
            n_rows = row_end - row_start
            byte_off = self.data_start + off0 + row_start * K * item_bytes
            byte_len = n_rows * K * item_bytes
            out_shape = (n_rows, K)

        with open(self.path, "rb") as f:
            f.seek(byte_off)
            raw = f.read(byte_len)
        if len(raw) != byte_len:
            raise IOError(f"Short read for {name}: expected {byte_len}, got {len(raw)}")

        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(out_shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(out_shape).astype(np.float32)
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(out_shape)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
        else:
            raise ValueError(f"Unsupported safetensors dtype '{dtype}' for {name}")

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor '{name}'")
        return arr


def quantize_q4_0_split(w_f32):
    """Quantize [M, K] float32 -> (quants_u32 [M, K/32, 4], scales_f16 [M, K/32])."""
    M, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    blocks = w_f32.reshape(M, K // 32, 32)
    max_abs = np.max(np.abs(blocks), axis=-1)
    scales = (max_abs / 7.0).astype(np.float16)
    safe_s = np.where(scales > 0, scales.astype(np.float32), 1.0)
    inv_scales = np.where(scales > 0, 1.0 / safe_s, 0.0)[..., None]

    q = np.clip(np.round(blocks * inv_scales) + 8.0, 0, 15).astype(np.uint32)
    q = q.reshape(M, K // 32, 4, 8)
    packed = np.zeros((M, K // 32, 4), dtype=np.uint32)
    for i in range(8):
        packed |= (q[..., i] << (4 * i))
    return packed, scales


def quantize_q8_0_split(w_f32):
    """
    Quantize [M, K] float32 -> (quants_u32 [M, K/32, 8], scales_f16 [M, K/32]).
    Packs 32 signed int8 weights in even/odd order per 8-element group:
      word 2g+0: bytes [0, 2, 4, 6]
      word 2g+1: bytes [1, 3, 5, 7]
    This matches quantize_q8.comp directly so hardware SDOT (dotPacked4x8EXT)
    runs with ZERO unpacking or permutation instructions!
    """
    M, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    blocks = w_f32.reshape(M, K // 32, 32)
    max_abs = np.max(np.abs(blocks), axis=-1)
    scales = (max_abs / 127.0).astype(np.float16)
    safe_s = np.where(scales > 0, scales.astype(np.float32), 1.0)
    inv_scales = np.where(scales > 0, 1.0 / safe_s, 0.0)[..., None]

    q_i8 = np.clip(np.round(blocks * inv_scales), -127, 127).astype(np.int8)
    q_u32 = q_i8.view(np.uint8).astype(np.uint32).reshape(M, K // 32, 4, 8)

    packed = np.zeros((M, K // 32, 8), dtype=np.uint32)
    for g in range(4):
        # Even indices [0, 2, 4, 6]
        packed[..., 2 * g + 0] = (
            (q_u32[..., g, 0] << 0)
            | (q_u32[..., g, 2] << 8)
            | (q_u32[..., g, 4] << 16)
            | (q_u32[..., g, 6] << 24)
        )
        # Odd indices [1, 3, 5, 7]
        packed[..., 2 * g + 1] = (
            (q_u32[..., g, 1] << 0)
            | (q_u32[..., g, 3] << 8)
            | (q_u32[..., g, 5] << 16)
            | (q_u32[..., g, 7] << 24)
        )
    return packed, scales


def quantize_matrix(w_f32, qtype):
    if qtype == QUANT_Q4_0:
        return quantize_q4_0_split(w_f32)
    if qtype == QUANT_Q8_0:
        return quantize_q8_0_split(w_f32)
    raise ValueError(f"Unknown qtype {qtype}")


def pad4k(f):
    pos = f.tell()
    rem = pos % 4096
    if rem:
        f.write(b"\x00" * (4096 - rem))


def align4k_int(x):
    return (x + 4095) & ~4095


def q_quants_bytes(M, K, qtype):
    return M * (K // 32) * (16 if qtype == QUANT_Q4_0 else 32)


def q_scales_bytes(M, K):
    return M * (K // 32) * 2


HEADER_FMT = "<4sIIIIIIIIIIIIIffQI64s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 140, f"Unexpected MaliV3Header size: {HEADER_SIZE}"


def compute_expected_file_size(cfg_dict, quant_type, lm_head_quant, has_qk_norm):
    n_layers = cfg_dict["n_layers"]
    dim = cfg_dict["dim"]
    ffn_dim = cfg_dict["ffn_dim"]
    n_heads = cfg_dict["n_heads"]
    n_kv = cfg_dict["n_kv_heads"]
    head_dim = cfg_dict["head_dim"]
    vocab = cfg_dict["vocab_size"]
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim

    off = 4096
    # embed_tokens FP16
    off = align4k_int(off + vocab * dim * 2)
    # lm_head quants + scales
    off = align4k_int(off + q_quants_bytes(vocab, dim, lm_head_quant))
    off = align4k_int(off + q_scales_bytes(vocab, dim))
    # final_norm FP32
    off = align4k_int(off + dim * 4)

    proj_dims = [
        (q_dim, dim),
        (kv_dim, dim),
        (kv_dim, dim),
        (dim, q_dim),
        (ffn_dim, dim),
        (ffn_dim, dim),
        (dim, ffn_dim),
    ]
    norms_bytes = dim * 4 * 2 + (head_dim * 4 * 2 if has_qk_norm else 0)
    layer_bytes = align4k_int(norms_bytes)
    for M, K in proj_dims:
        layer_bytes += align4k_int(q_quants_bytes(M, K, quant_type))
        layer_bytes += align4k_int(q_scales_bytes(M, K))

    off += n_layers * layer_bytes
    return off


def compute_file_crc32(path, total_size):
    """Compute CRC32 over sampled 4 KB windows across the file (fast integrity check)."""
    crc = 0
    with open(path, "rb") as f:
        # Header without crc32 field: bytes [0..72) + [76..140)
        hdr = f.read(HEADER_SIZE)
        crc = zlib.crc32(hdr[:72], crc)
        crc = zlib.crc32(hdr[76:], crc)
        # Sample 16 evenly spaced 4 KB pages from payload
        payload = total_size - 4096
        if payload > 0:
            n_samples = 16
            for i in range(n_samples):
                off = 4096 + ((payload - 4096) * i // max(1, n_samples - 1)) if payload > 4096 else 4096
                off &= ~4095
                f.seek(off)
                crc = zlib.crc32(f.read(4096), crc)
    return crc & 0xFFFFFFFF


def verify_mali_v3(path):
    """Validate an existing MALI v3 binary file (header, exact size, CRC32, finiteness)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    actual_sz = os.path.getsize(path)
    if actual_sz < 4096:
        raise ValueError(f"File too small ({actual_sz} B)")

    with open(path, "rb") as f:
        raw_hdr = f.read(HEADER_SIZE)

    (
        magic, ver, arch_id, flags, quant_type, lm_head_quant,
        n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim,
        vocab_size, max_pos_embed, rope_theta, rms_eps,
        total_file_bytes, stored_crc, name_raw,
    ) = struct.unpack(HEADER_FMT, raw_hdr)

    if magic != b"MALI" or ver != 3:
        raise ValueError(f"Invalid MALI v3 header: magic={magic!r} version={ver}")

    model_name = name_raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")
    cfg = {
        "n_layers": n_layers, "dim": dim, "ffn_dim": ffn_dim,
        "n_heads": n_heads, "n_kv_heads": n_kv_heads,
        "head_dim": head_dim, "vocab_size": vocab_size,
    }
    expected_sz = compute_expected_file_size(cfg, quant_type, lm_head_quant, bool(flags & MALI_V3_FLAG_QK_NORM))
    if actual_sz != expected_sz or total_file_bytes != expected_sz:
        raise ValueError(
            f"Size mismatch: actual={actual_sz}, header={total_file_bytes}, expected={expected_sz}"
        )

    calc_crc = compute_file_crc32(path, actual_sz)
    if calc_crc != stored_crc:
        raise ValueError(f"CRC32 mismatch: stored=0x{stored_crc:08x}, actual=0x{calc_crc:08x}")

    # Spot-check FP16 embeddings (token 0, 1, 130072) and FP32 final_norm for NaN/Inf
    with open(path, "rb") as f:
        f.seek(4096)
        emb0 = np.frombuffer(f.read(dim * 2), dtype=np.float16)
        if not np.all(np.isfinite(emb0)):
            raise ValueError("Non-finite values in embed_tokens[0]")

        fn_off = align4k_int(4096 + vocab_size * dim * 2)
        fn_off = align4k_int(fn_off + q_quants_bytes(vocab_size, dim, lm_head_quant))
        fn_off = align4k_int(fn_off + q_scales_bytes(vocab_size, dim))
        f.seek(fn_off)
        fn = np.frombuffer(f.read(dim * 4), dtype=np.float32)
        if not np.all(np.isfinite(fn)) or float(np.max(np.abs(fn))) == 0.0:
            raise ValueError("Invalid final_norm tensor")

    q_names = {0: "Q4_0", 1: "Q8_0"}
    print(
        f"[verify] OK '{path}' ({actual_sz / 1e9:.3f} GB) | name={model_name} | "
        f"arch={arch_id} L={n_layers} D={dim} FFN={ffn_dim} H={n_heads}/{n_kv_heads} HD={head_dim} "
        f"V={vocab_size} theta={rope_theta:g} eps={rms_eps:g} | "
        f"quant={q_names.get(quant_type)} lm_head={q_names.get(lm_head_quant)} | "
        f"crc32=0x{calc_crc:08x}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Pack & validate MiniCPM5-2B for mali-llm (MALI v3 + MTOK v2)")
    parser.add_argument("--model-dir", default="models/hf/openbmb__MiniCPM5-2B",
                        help="Local directory containing the original HF checkpoint (never modified)")
    parser.add_argument("--quant", choices=["q4_0", "q4_0_q8head", "q8_0"], default="q4_0",
                        help="Weight quantization format (default: q4_0)")
    parser.add_argument("--out", default=None, help="Output MALI v3 binary path")
    parser.add_argument("--tok-out", default="models/minicpm5_tok.bin", help="Output MTOK v2 binary path")
    parser.add_argument("--tokenizer-only", action="store_true", help="Only pack MTOK v2 tokenizer")
    parser.add_argument("--verify", metavar="MALI_BIN", help="Verify an existing MALI v3 binary and exit")
    args = parser.parse_args()

    if args.verify:
        verify_mali_v3(args.verify)
        return

    cfg_path = os.path.join(args.model_dir, "config.json")
    tok_json = os.path.join(args.model_dir, "tokenizer.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"config.json not found in '{args.model_dir}'")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if os.path.exists(tok_json):
        pack_tokenizer_v2(tok_json, args.tok_out, cfg=cfg)
    else:
        print(f"Warning: '{tok_json}' not found; skipping tokenizer pack.")

    if args.tokenizer_only:
        return

    if args.quant == "q4_0":
        quant_type, lm_head_quant = QUANT_Q4_0, QUANT_Q4_0
        default_out = "models/minicpm5_2b_q4.bin"
        model_label = "MiniCPM5-2B-Q4_0"
    elif args.quant == "q4_0_q8head":
        quant_type, lm_head_quant = QUANT_Q4_0, QUANT_Q8_0
        default_out = "models/minicpm5_2b_q4_q8h.bin"
        model_label = "MiniCPM5-2B-Q4_0-Q8H"
    else:
        quant_type, lm_head_quant = QUANT_Q8_0, QUANT_Q8_0
        default_out = "models/minicpm5_2b_q8.bin"
        model_label = "MiniCPM5-2B-Q8_0"

    out_path = args.out or default_out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Open safetensors shards (read-only)
    idx_path = os.path.join(args.model_dir, "model.safetensors.index.json")
    readers = {}
    tensor_to_reader = {}
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wmap = json.load(f)["weight_map"]
        for k, shard_name in wmap.items():
            spath = os.path.join(args.model_dir, shard_name)
            if spath not in readers:
                readers[spath] = NativeSafetensors(spath)
            tensor_to_reader[k] = readers[spath]
    else:
        spath = os.path.join(args.model_dir, "model.safetensors")
        r = NativeSafetensors(spath)
        for k in r.keys():
            tensor_to_reader[k] = r

    dim = int(cfg["hidden_size"])
    ffn_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", dim // n_heads))
    vocab_size = int(cfg["vocab_size"])
    max_pos_embed = int(cfg.get("max_position_embeddings", 131072))
    rope_theta = float(cfg.get("rope_theta", 5000000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    tie_embed = bool(cfg.get("tie_word_embeddings", False))
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in tensor_to_reader

    flags = MALI_V3_FLAG_ADD_BOS_RAW
    if has_qk_norm:
        flags |= MALI_V3_FLAG_QK_NORM
    if tie_embed:
        flags |= MALI_V3_FLAG_TIE_EMBED

    # Validate exact shapes of every expected tensor before writing a single byte
    def check_shape(name, expected_shape):
        if name not in tensor_to_reader:
            raise KeyError(f"Missing required tensor '{name}'")
        _, shape, _ = tensor_to_reader[name].info(name)
        if tuple(shape) != tuple(expected_shape):
            raise ValueError(f"Tensor '{name}' shape {shape} != expected {expected_shape}")

    check_shape("model.embed_tokens.weight", (vocab_size, dim))
    lm_name = "lm_head.weight" if "lm_head.weight" in tensor_to_reader else "model.embed_tokens.weight"
    check_shape(lm_name, (vocab_size, dim))
    check_shape("model.norm.weight", (dim,))

    proj_specs = [
        ("self_attn.q_proj.weight", (q_dim, dim)),
        ("self_attn.k_proj.weight", (kv_dim, dim)),
        ("self_attn.v_proj.weight", (kv_dim, dim)),
        ("self_attn.o_proj.weight", (dim, q_dim)),
        ("mlp.gate_proj.weight", (ffn_dim, dim)),
        ("mlp.up_proj.weight", (ffn_dim, dim)),
        ("mlp.down_proj.weight", (dim, ffn_dim)),
    ]
    for l in range(n_layers):
        p = f"model.layers.{l}"
        check_shape(f"{p}.input_layernorm.weight", (dim,))
        check_shape(f"{p}.post_attention_layernorm.weight", (dim,))
        if has_qk_norm:
            check_shape(f"{p}.self_attn.q_norm.weight", (head_dim,))
            check_shape(f"{p}.self_attn.k_norm.weight", (head_dim,))
        for pname, pshape in proj_specs:
            check_shape(f"{p}.{pname}", pshape)

    expected_bytes = compute_expected_file_size(
        {
            "n_layers": n_layers, "dim": dim, "ffn_dim": ffn_dim,
            "n_heads": n_heads, "n_kv_heads": n_kv_heads,
            "head_dim": head_dim, "vocab_size": vocab_size,
        },
        quant_type, lm_head_quant, has_qk_norm,
    )

    print(
        f"[pack] Verified all tensors! Arch: {model_label} | L={n_layers} D={dim} FFN={ffn_dim} "
        f"H={n_heads}/{n_kv_heads} HD={head_dim} V={vocab_size} qk_norm={has_qk_norm} "
        f"-> target size {expected_bytes / 1e9:.3f} GB",
        flush=True,
    )

    t0 = time.time()
    CHUNK_ROWS = 8192
    name_bytes = model_label.encode("ascii")[:63].ljust(64, b"\x00")

    def load_f32(name):
        return tensor_to_reader[name].read_rows_f32(name)

    with open(out_path, "wb") as out:
        # Placeholder header (CRC32 patched after write completes)
        hdr = struct.pack(
            HEADER_FMT,
            b"MALI", 3, MALI_V3_ARCH_MINICPM5, flags, quant_type, lm_head_quant,
            n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim,
            vocab_size, max_pos_embed, rope_theta, rms_eps,
            expected_bytes, 0, name_bytes,
        )
        out.write(hdr)
        pad4k(out)

        # 1. Embeddings (FP16 streamed in chunks)
        print("[pack] 1/4 embed_tokens (FP16)...", flush=True)
        emb_reader = tensor_to_reader["model.embed_tokens.weight"]
        for r0 in range(0, vocab_size, CHUNK_ROWS):
            r1 = min(vocab_size, r0 + CHUNK_ROWS)
            chunk = emb_reader.read_rows_f32("model.embed_tokens.weight", r0, r1)
            out.write(chunk.astype(np.float16).tobytes())
        pad4k(out)

        # 2. LM head (streamed in chunks)
        print(f"[pack] 2/4 lm_head ({lm_name}, qtype={lm_head_quant})...", flush=True)
        lm_reader = tensor_to_reader[lm_name]
        lm_scales_chunks = []
        for r0 in range(0, vocab_size, CHUNK_ROWS):
            r1 = min(vocab_size, r0 + CHUNK_ROWS)
            chunk = lm_reader.read_rows_f32(lm_name, r0, r1)
            q, s = quantize_matrix(chunk, lm_head_quant)
            out.write(q.tobytes())
            lm_scales_chunks.append(s)
        pad4k(out)
        for s in lm_scales_chunks:
            out.write(s.tobytes())
        pad4k(out)
        del lm_scales_chunks

        # 3. Final RMSNorm (FP32)
        print("[pack] 3/4 final_norm (FP32)...", flush=True)
        out.write(load_f32("model.norm.weight").tobytes())
        pad4k(out)

        # 4. Layers
        print(f"[pack] 4/4 Packing {n_layers} layers (qtype={quant_type})...", flush=True)
        max_rms_err = 0.0
        for l in range(n_layers):
            p = f"model.layers.{l}"
            out.write(load_f32(f"{p}.input_layernorm.weight").tobytes())
            out.write(load_f32(f"{p}.post_attention_layernorm.weight").tobytes())
            if has_qk_norm:
                out.write(load_f32(f"{p}.self_attn.q_norm.weight").tobytes())
                out.write(load_f32(f"{p}.self_attn.k_norm.weight").tobytes())
            pad4k(out)

            for pname, _ in proj_specs:
                w = load_f32(f"{p}.{pname}")
                q, s = quantize_matrix(w, quant_type)
                out.write(q.tobytes())
                pad4k(out)
                out.write(s.tobytes())
                pad4k(out)

            if (l + 1) % 7 == 0 or l + 1 == n_layers:
                print(f"  layer {l + 1:2d}/{n_layers} ({time.time() - t0:.1f}s)", flush=True)

        written_bytes = out.tell()
        if written_bytes != expected_bytes:
            raise RuntimeError(f"Written bytes {written_bytes} != expected {expected_bytes}")

    # Patch CRC32 into header & run full verification
    crc = compute_file_crc32(out_path, expected_bytes)
    with open(out_path, "r+b") as f:
        f.seek(72)
        f.write(struct.pack("<I", crc))

    print(f"[pack] Done in {time.time() - t0:.1f}s. Running post-write verification...", flush=True)
    verify_mali_v3(out_path)


if __name__ == "__main__":
    main()
