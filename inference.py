"""Run either synthetic replay or local neural inference."""
import argparse, json
from pathlib import Path
from tieralert.pipeline import Pipeline
from tieralert.graph import from_csv
from tieralert.backends import LocalModels

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["neural", "replay"], required=True)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = from_csv(a.graph) if a.graph.suffix.lower() == ".csv" else read(a.graph)
    config = read(a.config)
    backend = (
        LocalModels(a.weights, data["profiles"], config, a.device) if a.mode == "neural" else None
    )
    try:
        app = Pipeline(data, config, backend)
        result = [row for doc in read(a.reports) for row in app.run(doc)]
    finally:
        if backend:
            backend.close()
    content = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        with a.output.open("x", encoding="utf-8") as f:
            f.write(content + "\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
