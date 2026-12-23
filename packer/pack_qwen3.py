import argparse, json, os, struct, subprocess, sys


def bytes_to_unicode():
    """Standard GPT-2 / Qwen byte-to-unicode reversible mapping."""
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
    """Convert a GPT-2 byte-level BPE unicode token string back to raw bytes."""
    out = bytearray()
    for ch in token_str:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def pack_tokenizer(tok_json_path, out_path, cfg=None):
    """Export HuggingFace tokenizer.json -> compact MTOK v1 binary for C (zero JSON in C)."""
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

    specials = []
    for at in added_tokens:
        tid = int(at["id"])
        content = at["content"]
        raw_b = content.encode("utf-8")
        str_to_id[content] = tid
        id_to_bytes[tid] = raw_b
        specials.append((tid, raw_b))

    seen_special_ids = {tid for tid, _ in specials}
    for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        if name in str_to_id and str_to_id[name] not in seen_special_ids:
            tid = str_to_id[name]
            specials.append((tid, name.encode("utf-8")))
            seen_special_ids.add(tid)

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
    bos_id = int(cfg["bos_token_id"]) if (cfg and cfg.get("bos_token_id") is not None) else INVALID
    eos_id = str_to_id.get("<|im_end|>", INVALID)
    if eos_id == INVALID and cfg and cfg.get("eos_token_id") is not None:
        ev = cfg["eos_token_id"]
        eos_id = int(ev[0] if isinstance(ev, list) else ev)
    pad_id = str_to_id.get("<|endoftext|>", INVALID)
    if pad_id == INVALID and cfg and cfg.get("pad_token_id") is not None:
        pad_id = int(cfg["pad_token_id"])

    with open(out_path, "wb") as out:
        out.write(struct.pack(
            "<4sIIIIIII",
            b"MTOK", 1, vocab_size, len(merges), len(specials),
            bos_id, eos_id, pad_id,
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
        f"Wrote tokenizer {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB): "
        f"vocab={vocab_size} merges={len(merges)} specials={len(specials)} "
        f"eos={eos_id} pad={pad_id}",
        flush=True,
    )


# ==================== Zero-Dependency Native Safetensors Reader ====================

class NativeSafetensors:
    """Minimal, low-RAM .safetensors reader using only stdlib + numpy."""
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len).decode("utf-8"))
            self.data_start = 8 + hdr_len

    def keys(self):
        return [k for k in self.header.keys() if k != "__metadata__"]

    def info(self, name):
        meta = self.header[name]
        return meta["dtype"], meta["shape"], meta["data_offsets"]

    def read_rows_f32(self, name, row_start=0, row_end=None):
        import numpy as np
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

        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(out_shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(out_shape).astype(np.float32)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(out_shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise ValueError(f"Unsupported safetensors dtype '{dtype}' for {name}")


def quantize_q4_0_split(w_f32):
    """Quantize [M, K] float32 -> (quants_u32 [M, K/32, 4], scales_f16 [M, K/32])"""
    import numpy as np
    M, K = w_f32.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    blocks = w_f32.reshape(M, K // 32, 32)
    max_abs = np.max(np.abs(blocks), axis=-1)
    scales = (max_abs / 7.0).astype(np.float16)
    inv_scales = np.where(scales > 0, 1.0 / scales.astype(np.float32), 0.0)[..., None]

    # Map [-8, 7] -> [0, 15]
    q = np.clip(np.round(blocks * inv_scales) + 8.0, 0, 15).astype(np.uint32)
    # Pack 8 nibbles per uint32 -> 4 uint32s (1 uvec4) per 32-weight block
    q = q.reshape(M, K // 32, 4, 8)
    packed = np.zeros((M, K // 32, 4), dtype=np.uint32)
    for i in range(8):
        packed |= (q[..., i] << (4 * i))
    return packed, scales


def pad4k(f):
    pos = f.tell()
    rem = pos % 4096
    if rem:
        f.write(b"\x00" * (4096 - rem))


def hf_remote_size(url):
    p = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True)
    size = None
    for line in p.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                size = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return size


def hf_download_file(model_id, filename, dest_dir, quiet=False):
    os.makedirs(dest_dir, exist_ok=True)
    dst = os.path.join(dest_dir, filename)
    url = f"https://huggingface.co/{model_id}/resolve/main/{filename}"
    remote_sz = hf_remote_size(url)
    if os.path.exists(dst) and remote_sz is not None and os.path.getsize(dst) == remote_sz:
        print(f"Cached {filename} ({remote_sz / 1e9:.2f} GB)", flush=True)
        return dst
    print(f"Fetching {filename}...", flush=True)
    cmd = ["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "3"]
    if quiet:
        cmd.append("-sS")
    cmd.extend(["-o", dst, url])
    subprocess.run(cmd, check=True)
    print(f"Finished {filename} ({os.path.getsize(dst) / 1e9:.2f} GB)", flush=True)
    return dst


def ensure_model_dir(model_id, cache_dir):
    from concurrent.futures import ThreadPoolExecutor
    if os.path.isdir(model_id):
        return model_id
    safe_name = model_id.replace("/", "__")
    model_dir = os.path.join(cache_dir, safe_name)
    os.makedirs(model_dir, exist_ok=True)

    hf_download_file(model_id, "config.json", model_dir, quiet=True)
    hf_download_file(model_id, "tokenizer.json", model_dir, quiet=True)

    # Check sharded index vs single model.safetensors
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        hf_download_file(model_id, "model.safetensors.index.json", model_dir, quiet=True)
        with open(idx_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        # Download all shards concurrently (resumable via curl -C -)
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [ex.submit(hf_download_file, model_id, s, model_dir, True) for s in shards]
            for fut in futs:
                fut.result()
    except subprocess.CalledProcessError:
        if os.path.exists(idx_path):
            os.remove(idx_path)
        hf_download_file(model_id, "model.safetensors", model_dir)

    return model_dir


def main():
    parser = argparse.ArgumentParser(description="Pack Qwen3 weights + tokenizer for mali-llm")
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="HuggingFace model ID or local directory")
    parser.add_argument("--cache-dir", default=".hf_cache", help="Local download cache directory")
    parser.add_argument("--out", default="qwen3_4b_q4.bin", help="Output weight binary path")
    parser.add_argument("--tok-out", default="qwen3_tok.bin", help="Output tokenizer binary path")
    parser.add_argument("--tokenizer-only", metavar="TOKENIZER_JSON",
                        help="Only pack tokenizer.json -> --tok-out without downloading weights")
    args = parser.parse_args()

    if args.tokenizer_only:
        cfg = None
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(args.tokenizer_only)), "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
        pack_tokenizer(args.tokenizer_only, args.tok_out, cfg=cfg)
        return

    model_dir = ensure_model_dir(args.model, args.cache_dir)

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)

    # Export binary tokenizer alongside weights
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        pack_tokenizer(tok_json, args.tok_out, cfg=cfg)
    else:
        print("Warning: tokenizer.json not found in model directory; skipping tokenizer pack.")

    # Map every tensor name -> NativeSafetensors shard reader
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    readers = {}
    tensor_to_reader = {}
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            wmap = json.load(f)["weight_map"]
        for k, shard_name in wmap.items():
            spath = os.path.join(model_dir, shard_name)
            if spath not in readers:
                readers[spath] = NativeSafetensors(spath)
            tensor_to_reader[k] = readers[spath]
    else:
        spath = os.path.join(model_dir, "model.safetensors")
        r = NativeSafetensors(spath)
        for k in r.keys():
            tensor_to_reader[k] = r

    def load_f32(name):
        return tensor_to_reader[name].read_rows_f32(name)

    dim        = cfg["hidden_size"]
    ffn_dim    = cfg["intermediate_size"]
    n_layers   = cfg["num_hidden_layers"]
    n_heads    = cfg["num_attention_heads"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim   = cfg.get("head_dim", dim // n_heads)
    vocab_size = cfg["vocab_size"]
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    rms_eps    = float(cfg.get("rms_norm_eps", 1e-6))

    print(
        f"Arch: layers={n_layers} dim={dim} ffn={ffn_dim} "
        f"heads={n_heads}/{n_kv_heads} head_dim={head_dim} vocab={vocab_size}",
        flush=True,
    )

    import numpy as np
    CHUNK_ROWS = 8192

    with open(args.out, "wb") as out:
        # 4KB Header: Magic "MALI", version=1, dims, floats
        header = struct.pack(
            "<4sIIIIIIIIff",
            b"MALI", 1, n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim, vocab_size,
            rope_theta, rms_eps,
        )
        out.write(header)
        pad4k(out)

        # 1. Embeddings (FP16 streamed in chunks to stay <150 MB RAM)
        print("Packing embed_tokens (FP16, chunked)...", flush=True)
        emb_reader = tensor_to_reader["model.embed_tokens.weight"]
        for r0 in range(0, vocab_size, CHUNK_ROWS):
            r1 = min(vocab_size, r0 + CHUNK_ROWS)
            chunk = emb_reader.read_rows_f32("model.embed_tokens.weight", r0, r1)
            out.write(chunk.astype(np.float16).tobytes())
        pad4k(out)

        # LM head Q4_0 (chunked: write quants directly, accumulate tiny scales in RAM)
        lm_name = "lm_head.weight" if "lm_head.weight" in tensor_to_reader else "model.embed_tokens.weight"
        print(f"Packing lm_head ({lm_name}, Q4_0 chunked)...", flush=True)
        lm_reader = tensor_to_reader[lm_name]
        lm_scales_chunks = []
        for r0 in range(0, vocab_size, CHUNK_ROWS):
            r1 = min(vocab_size, r0 + CHUNK_ROWS)
            chunk = lm_reader.read_rows_f32(lm_name, r0, r1)
            q, s = quantize_q4_0_split(chunk)
            out.write(q.tobytes())
            lm_scales_chunks.append(s)
        pad4k(out)
        for s in lm_scales_chunks:
            out.write(s.tobytes())
        pad4k(out)
        del lm_scales_chunks

        # 2. Final RMSNorm (FP32)
        out.write(load_f32("model.norm.weight").tobytes())
        pad4k(out)

        # 3. Transformer Layers
        for l in range(n_layers):
            p = f"model.layers.{l}"
            print(f"  Packing layer {l+1}/{n_layers}...", flush=True)
            for n in ["input_layernorm.weight", "post_attention_layernorm.weight",
                      "self_attn.q_norm.weight", "self_attn.k_norm.weight"]:
                out.write(load_f32(f"{p}.{n}").tobytes())
            pad4k(out)

            for proj in ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
                         "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                         "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]:
                w = load_f32(f"{p}.{proj}")
                q, s = quantize_q4_0_split(w)
                out.write(q.tobytes()); pad4k(out)
                out.write(s.tobytes()); pad4k(out)

    print(f"Done! Wrote {args.out} ({os.path.getsize(args.out) / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
