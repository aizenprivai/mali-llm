# Security Policy

## Scope & Threat Model

`mali-llm` is a local bare-metal inference engine designed for single-user execution on personal mobile or Linux hardware.

- **HTTP Server (`--serve`):**
  - Binds to loopback (`127.0.0.1:8080`) by default.
  - Provides **no authentication, TLS, or rate limiting**.
  - **Do not** expose `--host 0.0.0.0` to untrusted LANs or the public internet without placing it behind an authenticated reverse proxy.
- **Model & GGUF/MALI Binary Parsing:**
  - `mali-llm` and `packer/*.py` parse binary model headers (`MALI` v1/v2, `MENG` v1, `MTOK` v1, GGUF v2/v3) and `mmap()` weight files from disk. Only load model binaries and GGUF files from trusted sources.
  - The embedded web UI HTML-escapes assistant output before applying minimal inline/fenced formatting (`escHtml` in `src/server.c`).

## Reporting a Vulnerability

If you discover a memory safety issue (e.g., out-of-bounds read/write in the HTTP/JSON parser, BPE tokenizer, or binary header loader) or XSS in the embedded UI:

- Please report it privately via **GitHub Security Advisories** on this repository (or contact `<security-contact-email>` — replace with maintainer contact before publishing).
- Include a minimal reproduction payload or malformed header sample along with build flags and platform details.
