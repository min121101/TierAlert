"""Evaluate predictions against a separate reference file."""
import json, argparse
from pathlib import Path
from inference import read
from tieralert.metrics import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(read(args.predictions), read(args.reference)), indent=2))
