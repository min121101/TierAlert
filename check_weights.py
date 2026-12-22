"""Verify task-specific model files. Optionally fetch the public base models."""
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "weights/manifest.json").read_text(encoding="utf-8"))


def verify(f, expected):
    if not f.is_file():
        raise SystemExit(f"Missing: {f}")
    h = hashlib.sha256()
    with f.open("rb") as src:
        for b in iter(lambda: src.read(2 ** 20), b""):
            h.update(b)
    if h.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch: {f}")


def check(root, fetch=False, bases=False):
    for name, expected in MANIFEST["finetuned"].items():
        verify(root / name, expected)
    print("Verified LEV adapter, pointer head and NLI adapter.")
    if not (bases or fetch):
        return
    from huggingface_hub import snapshot_download

    for name, m in MANIFEST["base_models"].items():
        if name == "ouro":
            snapshot_download(
                repo_id=m["repo"],
                revision=m["revision"],
                local_files_only=not fetch,
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.py", "*.model", "*.jinja"],
            )
            print("Ouro cache revision:", m["revision"])
            continue
        if fetch:
            snapshot_download(
                repo_id=m["repo"],
                local_dir=root / name,
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "vocab.txt",
                    "spm.model",
                    "model.safetensors",
                ],
            )
        verify(root / name / "model.safetensors", m["sha256"])
        print("Verified base weights:", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--fetch-bases", action="store_true")
    p.add_argument("--check-bases", action="store_true")
    args = p.parse_args()
    check(args.weights, args.fetch_bases, args.check_bases)
