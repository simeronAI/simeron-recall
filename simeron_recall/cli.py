"""Command-line interface for Simeron Recall (`simeron-recall index|search|ask|inspect`)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

from .store import RecallStore

_TEXT_EXTS = {".txt", ".md", ".markdown", ".py", ".rst", ".csv", ".json", ".yaml", ".yml", ".tex"}
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
_MAX_INDEX_FILE_BYTES = 10 * 1024 * 1024


def _collect_files(root: pathlib.Path) -> list[pathlib.Path]:
    if root.is_file():
        return [root] if (not root.is_symlink() and root.stat().st_size <= _MAX_INDEX_FILE_BYTES) else []
    out: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        base = pathlib.Path(dirpath)
        for fn in sorted(filenames):
            p = base / fn
            if p.is_symlink() or p.suffix.lower() not in _TEXT_EXTS:
                continue
            try:
                if p.stat().st_size <= _MAX_INDEX_FILE_BYTES:
                    out.append(p)
            except OSError:
                continue
    return out


def _resolve_secret(cli_val: str | None, env_name: str) -> str | None:
    if cli_val is not None:
        if not cli_val:
            raise ValueError(
                f"Empty secret passed on CLI for {env_name}. Omit the flag for unencrypted mode, "
                f"or pass a non-empty value / set {env_name}."
            )
        return cli_val
    env_val = os.environ.get(env_name)
    return env_val if env_val else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simeron-recall", description="Encrypted portable dual-plane memory for local & cloud LLMs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Chunk and pack local text/markdown/code files into a .srm v2 file.")
    p_idx.add_argument("source", type=str, help="File or directory to index.")
    p_idx.add_argument("-o", "--output", type=str, required=True, help="Output .srm path.")
    p_idx.add_argument("--embedder", type=str, default="BAAI/bge-large-en-v1.5")
    p_idx.add_argument("--key-bits", type=int, default=4, choices=[1, 2, 4])
    p_idx.add_argument("--chunk-size", type=int, default=280)
    p_idx.add_argument("--chunk-overlap", type=int, default=40)
    p_idx.add_argument("--secret-key", type=str, default=None, help="Enable per-bucket AES-256-GCM + keyed LexBloom (prefer SIMERON_SECRET_KEY env var).")
    p_idx.add_argument("--passphrase", type=str, default=None, help="Wrap whole .srm file in SRM2ENC AES-256-GCM (prefer SIMERON_PASSPHRASE env var).")
    p_idx.add_argument("--trust-remote-code", action="store_true", help="Allow Hugging Face embedders that require custom remote Python code.")

    p_s = sub.add_parser("search", help="Retrieve top-k passages from a .srm v2 file (no LLM required).")
    p_s.add_argument("srm", type=str)
    p_s.add_argument("query", type=str)
    p_s.add_argument("--top-k", type=int, default=5)
    p_s.add_argument("--secret-key", type=str, default=None)
    p_s.add_argument("--passphrase", type=str, default=None)
    p_s.add_argument("--trust-remote-code", action="store_true")
    p_s.add_argument("--allow-arbitrary-embedder", action="store_true")

    p_a = sub.add_parser("ask", help="Retrieve passages and answer with Ollama, llama-server, Marlin-4B, or OpenAI API.")
    p_a.add_argument("srm", type=str)
    p_a.add_argument("query", type=str)
    p_a.add_argument("--model", "--llm", dest="model", type=str, default="ollama:hf.co/SimeronAI/Marlin-4B")
    p_a.add_argument("--base-url", type=str, default=None)
    p_a.add_argument("--top-k", type=int, default=5)
    p_a.add_argument("--secret-key", type=str, default=None)
    p_a.add_argument("--passphrase", type=str, default=None)
    p_a.add_argument("--trust-remote-code", action="store_true")
    p_a.add_argument("--allow-arbitrary-embedder", action="store_true")

    p_i = sub.add_parser("inspect", help="Inspect .srm v2 header, disk size, and encryption status.")
    p_i.add_argument("srm", type=str)
    p_i.add_argument("--passphrase", type=str, default=None)

    args = ap.parse_args(argv)
    cli_secret = getattr(args, "secret_key", None)
    cli_pass = getattr(args, "passphrase", None)
    secret_key = _resolve_secret(cli_secret, "SIMERON_SECRET_KEY")
    passphrase = _resolve_secret(cli_pass, "SIMERON_PASSPHRASE")
    if args.cmd == "inspect":
        p_srm = pathlib.Path(args.srm)
        if not p_srm.is_file():
            print(f"File not found or not a regular file: {args.srm}", file=sys.stderr)
            return 1
        info = RecallStore.inspect(p_srm, passphrase=passphrase)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "index":
        files = _collect_files(pathlib.Path(args.source))
        if not files:
            print(f"No readable text files found under {args.source}", file=sys.stderr)
            return 1
        docs, metas = [], []
        for fp in files:
            txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                docs.append(txt)
                metas.append({"source": fp.name})
        if not docs:
            print(f"No non-empty text files found under {args.source}", file=sys.stderr)
            return 1
        store = RecallStore.create(
            embedder_id=args.embedder,
            key_bits=args.key_bits,
            secret_key=secret_key,
            trust_remote_code=bool(args.trust_remote_code),
        )
        ids = store.add_documents(docs, metadata=metas, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        store.save(args.output, passphrase=passphrase)
        sz_mb = pathlib.Path(args.output).stat().st_size / 1048576.0
        print(f"Indexed {len(docs)} files -> {len(ids)} chunks into {args.output} ({sz_mb:.2f} MiB, encrypted={bool(secret_key or passphrase)})")
        return 0

    if args.cmd in ("search", "ask"):
        p_srm = pathlib.Path(args.srm)
        if not p_srm.is_file():
            print(f"File not found or not a regular file: {args.srm}", file=sys.stderr)
            return 1
        # Always pass secret_key and passphrase fail-closed (never silently strip env-var secrets on unencrypted files).
        store = RecallStore.load(
            p_srm,
            secret_key=secret_key,
            passphrase=passphrase,
            trust_remote_code=bool(args.trust_remote_code),
            allow_arbitrary_embedder=bool(args.allow_arbitrary_embedder),
        )
        if args.cmd == "search":
            hits = store.search(args.query, top_k=args.top_k)
            for rank, h in enumerate(hits, 1):
                print(f"[{rank}] id={h.record_id} score={h.score:.4f}\n{h.text}\n")
            return 0
        resp = store.ask(args.query, generator=args.model, base_url=args.base_url, top_k=args.top_k)
        print(resp.answer)
        print(f"\n(retrieved_ids={resp.retrieved_ids}, latency={resp.latency_ms:.0f} ms)", file=sys.stderr)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
