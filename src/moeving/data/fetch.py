"""Fetch a published routing corpus and verify it against its manifest.

```
python -m moeving.data.fetch --repo <owner>/moe-routing-traces --name qwen235b_oct1023 --out data/corpora
python -m moeving.data.fetch --verify-only data/corpora/qwen235b_oct1023
```

Corpora are published as one directory per corpus inside a Hugging Face
dataset repository; the manifest carries the SHA-256 of every file, so a
download is checked without any side channel.  ``huggingface_hub`` is only
needed for the download (``pip install "moeving[data]"``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from moeving.runtime.corpus import CORPUS_SCHEMA, routes_file_names


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_corpus(root: str | Path) -> dict[str, Any]:
    """Check sizes and SHA-256 of every file a corpus manifest names."""

    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    if meta.get("schema") != CORPUS_SCHEMA:
        problems.append(f"schema {meta.get('schema')!r}")
    width = int(meta["num_layers"]) * int(meta["top_k"])
    checked: list[dict[str, Any]] = []
    digests = [f.get("sha256") for f in meta.get("routes_files", [])] or [meta.get("routes_sha256")]
    entries = [(name, tokens, sha) for (name, tokens), sha in zip(routes_file_names(meta), digests, strict=True)]
    entries.append((str(meta.get("requests_file", "requests.jsonl")), None, meta.get("requests_sha256")))
    for name, tokens, sha in entries:
        path = root / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        size = path.stat().st_size
        if tokens is not None and size != tokens * width:
            problems.append(f"{name}: {size} bytes, expected {tokens * width}")
        digest = _sha256_file(path)
        if sha and digest != sha:
            problems.append(f"{name}: sha256 mismatch")
        checked.append({"file": name, "bytes": size, "sha256": digest})
    return {"ok": not problems, "problems": problems, "files": checked, "requests": meta.get("requests"), "tokens": meta.get("tokens")}


def fetch_corpus(repo_id: str, name: str, out_root: str | Path, *, revision: str | None = None, verify: bool = True, token: str | None = None) -> Path:
    """Download ``<name>/`` from a Hugging Face dataset repository into ``out_root/<name>``."""

    from huggingface_hub import snapshot_download

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=[f"{name}/*"], local_dir=str(out_root), revision=revision, token=token)
    root = out_root / name
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"{repo_id} has no corpus named {name}")
    if verify:
        report = verify_corpus(root)
        if not report["ok"]:
            raise RuntimeError(f"downloaded corpus failed verification: {report['problems']}")
    return root


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", help="Hugging Face dataset repository id")
    p.add_argument("--name", help="corpus directory inside the repository")
    p.add_argument("--out", default="data/corpora")
    p.add_argument("--revision")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--verify-only", metavar="PATH", help="verify a local corpus and exit")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_only:
        report = verify_corpus(args.verify_only)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    if not (args.repo and args.name):
        raise SystemExit("--repo and --name are required (or --verify-only)")
    root = fetch_corpus(args.repo, args.name, args.out, revision=args.revision, verify=not args.no_verify)
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
