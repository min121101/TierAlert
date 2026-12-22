"""Neural runner for TierAlert. Use the local cache for the pinned LEV base."""
import os, json, subprocess, sys
from pathlib import Path


def check_weights(root):
    root = Path(root)
    missing = []
    for name in ("lev", "nli-adapter", "nli-base", "bge"):
        d = root / name
        if not d.is_dir() or not any(
            p.is_file() and p.stat().st_size for p in d.rglob("*.safetensors")
        ):
            missing.append(str(d))
    if missing:
        raise FileNotFoundError("Supply local checkpoints in: " + ", ".join(missing))


class LocalModels:
    def __init__(self, root, profiles, config, device):
        root = Path(root)
        check_weights(root)
        import torch
        from kev.api import SystemOneRequest, to_record
        from kev.checkpoint import Checkpoint, LoadOptions
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from peft import PeftModel

        self.torch = torch
        self.device = device
        self.depth = config["depth"]
        self.encode = lambda state, questions: to_record(
            SystemOneRequest(state=state, questions=questions)
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tokenizer, self.model = Checkpoint(str(root / "lev")).load(
            device, LoadOptions(dtype=dtype, temperature=1.0)
        )
        if not self.model.native_loop or self.model.depth != self.depth:
            raise ValueError("Expected a native four-step LEV checkpoint")
        self.model.set_depth(self.depth)
        self.model.eval()

        self.ntok = AutoTokenizer.from_pretrained(root / "nli-base", local_files_only=True)
        nbase = AutoModelForSequenceClassification.from_pretrained(
            root / "nli-base", local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        self.nmodel = (
            PeftModel.from_pretrained(nbase, str(root / "nli-adapter"), local_files_only=True)
            .merge_and_unload()
            .to(dtype=dtype, device=device)
            .eval()
        )
        self.entail = next(
            i for i, s in self.nmodel.config.id2label.items() if s.lower() == "entailment"
        )

        self.worker = None
        sea_python = os.environ.get("TIERALERT_SEA_PYTHON")
        if sea_python:
            self.worker = subprocess.Popen(
                [sea_python, "-P", "-u", str(Path(__file__).with_name("sea.py"))],
                text=True,
                encoding="utf8",
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            try:
                self.request(dict(profiles=profiles, weights=str(root / "bge"), device=device))
            except BaseException:
                self.close()
                raise
        else:
            from .sea import build

            self.select = build(profiles, root / "bge", device)

    def request(self, payload):
        self.worker.stdin.write(json.dumps(payload) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("SEA worker stopped; check the SEA environment")
        return json.loads(line)

    def close(self):
        if self.worker is not None:
            self.worker.stdin.close()
            self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

    def additions(self, item):
        if self.worker is not None:
            return self.request(item)
        return self.select([item])[0][0][0]

    def score(self, state, questions):
        record, meta = self.encode(state, questions)
        with self.torch.inference_mode():
            encoded = self.model.encode(
                self.tokenizer, record, max_state=8192, max_branch=9216, strict=True
            )
            if len(encoded["ids"]) > 4096:
                raise ValueError("LEV input exceeds 4096 tokens")
            outputs = self.model.forward_batch([encoded])[0]
            return {
                m["id"]: dict(
                    zip(m["keys"], logits.float().softmax(-1).cpu().tolist(), strict=True)
                )
                for m, logits in zip(meta, outputs, strict=True)
            }

    def support(self, text, hypotheses):
        if not 1 <= len(hypotheses) <= 24:
            raise ValueError("NLI expects 1 to 24 hypotheses")
        inputs = self.ntok(
            [text] * len(hypotheses),
            hypotheses,
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            return self.nmodel(**inputs).logits.softmax(-1)[:, self.entail].tolist()
