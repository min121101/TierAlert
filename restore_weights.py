"""Reassemble the local review archive and verify all task weights before writing."""
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "weights"
DIGEST = "037d6a69845eb5675cafa51de65ec2fdc346c2956d8c108d0f7e3141ec89f1fb"


def restore():
    expected = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["finetuned"]
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as tmp:
        for part in sorted((ROOT / "parts").glob("adapters.*.bin")):
            chunk = part.read_bytes()
            digest.update(chunk)
            tmp.write(chunk)
        if digest.hexdigest() != DIGEST:
            raise SystemExit("Incomplete or changed archive. Download all parts from weights/parts.")
        with zipfile.ZipFile(tmp) as archive:
            for name, checksum in expected.items():
                dest = ROOT / name
                if not dest.resolve().is_relative_to(ROOT.resolve()):
                    raise SystemExit("Invalid destination")
                data = dest.read_bytes() if dest.exists() else archive.read("TierAlert/weights/" + name)
                if hashlib.sha256(data).hexdigest() != checksum:
                    raise SystemExit(f"Digest mismatch: {name}. Existing files are never overwritten.")
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(data)
                print("Verified", name)


if __name__ == "__main__":
    restore()
