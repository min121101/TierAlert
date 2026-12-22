"""EMM/BGE entity retrieval. Instantiate once per graph."""
import re, time
from collections import defaultdict


def build(profiles, weights, device):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer
    from emm import PandasEntityMatching

    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    encoder = AutoModel.from_pretrained(weights, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def embed(strings):
        result = []
        for start in range(0, len(strings), 96):
            batch = tokenizer(
                strings[start : start + 96],
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors="pt",
            ).to(device)
            result.append(
                torch.nn.functional.normalize(encoder(**batch).last_hidden_state[:, 0], dim=1)
                .cpu()
                .numpy()
            )
        return np.vstack(result)

    def norm(s):
        return " ".join(re.findall(r"\w+", s.lower()))

    # Industry vocabulary is independent of company and event identifiers.
    contexts = {
        "Aerospace & Defense": "aerospace aircraft aviation",
        "Automotive": "automotive automaker car vehicle auto assembly",
        "Cable & Satellite": "television cable satellite broadcasting",
        "Chemicals": "chemicals chemical petrochemical fertilizer polymer",
        "Construction Materials": "cement concrete aggregates gypsum",
        "Diversified Industrials": "industrial products",
        "Electric Utilities": "grid utility hydropower electricity generation",
        "Electrical Equipment": "electrical switchgear transformer battery",
        "Engineering & Construction": "contractor infrastructure construction",
        "Gas & Water Utilities": "water utility distribution wastewater",
        "Industrial Intermediate Prod": "components industrial products",
        "Machinery": "machine machinery equipment",
        "Medical Equipment & Devices": "medical hospital device diagnostic",
        "Metals & Mining": "mining mine mineral copper nickel aluminium aluminum alumina bauxite smelter",
        "Oil & Gas Producers": "oil crude petroleum drilling gas",
        "Oil & Gas Services & Equip": "oilfield drilling pipeline equipment",
        "Renewable Energy": "solar wind renewable photovoltaic",
        "Semiconductors": "chip semiconductor wafer foundry",
        "Steel": "iron steel steelmaking furnace",
        "Technology Hardware": "hardware electronics computer",
        "Technology Services": "software cloud computing IT services",
        "Telecommunications": "telecom telecommunications mobile broadband",
        "Transportation & Logistics": "shipping freight port rail logistics cargo",
        "Transportation Equipment": "railcar vessel shipbuilding locomotive",
    }
    terms = defaultdict(list)
    for j, p in enumerate(profiles):
        for word in set(p["core"].split()):
            terms[word].append(j)
    stop = set(
        "the and industrial group plant sector limited global national international power holdings bank north east west south central companies company industry business association public operations production united city northern southern general corporation market government services factory state corporation january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday technologies capital first workers".split()
    )
    stop.update(w for p in profiles for c in p["countries"] for w in norm(c).split())
    stop.update(w for name in contexts for w in norm(name).split())
    names = pd.DataFrame(
        [dict(name=p["core"] or p["name"], entity_id=i) for i, p in enumerate(profiles)]
    )
    emm = PandasEntityMatching(
        {
            "indexers": [
                {
                    "type": "cosine_similarity",
                    "tokenizer": "characters",
                    "ngram": 2,
                    "num_candidates": 12,
                    "cos_sim_lower_bound": 0.12,
                }
            ],
            "name_only": True,
            "supervised_on": False,
        }
    )
    emm.fit(names)
    vectors = embed(
        [
            p["name"]
            + " | "
            + p["industry"]
            + " | "
            + contexts.get(p["industry"], "")
            + " | "
            + ", ".join(p["countries"])
            for p in profiles
        ]
    )
    pattern = re.compile(r"(?<!\w)[A-Z][a-zA-Z0-9-]{2,}(?!\w)")
    subject = re.compile(
        r"^[\s'\W]{1,5}(?:s|has|have|is|was|said|reported|announced|operates|shut|halted|corporation|inc|ltd|group|motor|corp|suspended|closed|confirmed|warned|issued)\b",
        re.I,
    )

    def mentions(t):
        out = {}
        for m in pattern.finditer(t):
            w = norm(m[0])
            if w in stop or not 0 < len(terms[w]) <= 12 or (len(w) < 5 and not m[0].isupper()):
                continue
            if not subject.search(t[m.end() : m.end() + 30]) and not any(
                profiles[j]["core"] == w for j in terms[w]
            ):
                continue
            out.setdefault(w, (m[0], m.start()))
        return out

    def select(batch):
        start = time.perf_counter()
        per = [mentions(r["text"]) for r in batch]
        words = sorted(set().union(*per))
        idx = defaultdict(dict)
        if words:
            candidates = emm.transform(
                pd.DataFrame({"name": words, "entity_id": range(len(words))})
            )
            for c in candidates.itertuples():
                if pd.notna(c.gt_entity_id):
                    idx[words[int(c.entity_id)]][int(c.gt_entity_id)] = float(c.score_0)
        for w in words:
            for j in terms[w]:
                idx[w].setdefault(j, 0.0)
        pairs = [(i, w) for i, m in enumerate(per) for w in sorted(m)]

        def snippet(i, w):
            t = batch[i]["text"]
            pos = per[i][w][1]
            return w + " | " + t[max(0, pos - 100) : pos + 240] + " | " + t[:150]

        feats = embed([snippet(i, w) for i, w in pairs]) if pairs else []
        out = [{} for r in batch]
        trace = [[] for r in batch]
        for (i, w), v in zip(pairs, feats):
            r = batch[i]
            original = per[i][w][0]
            tokens = set(norm(r["text"]).split())
            options = []
            for j, similarity in idx[w].items():
                p = profiles[j]
                core = p["core"]
                pieces = core.split()
                if w not in pieces and similarity < 0.78:
                    continue
                if core == w:
                    lex = 1.0
                elif w in pieces:
                    lex = 0.80 - 0.045 * max(0, len(pieces) - 2)
                else:
                    lex = min(0.55, similarity * 0.60)
                industry = set(contexts.get(p["industry"], "").lower().split())
                evidence = sorted(tokens & industry)
                sector = min(1.0, len(evidence) / 2.0)
                geo = float(bool(set(p["countries"]) & set(r["countries"])))
                sem = float(v @ vectors[j])
                score = 0.46 * lex + 0.26 * sem + 0.14 * sector + 0.09 * geo + 0.05 * similarity
                options.append(
                    dict(
                        name=p["name"],
                        mention=original,
                        score=score,
                        semantic=sem,
                        lex=lex,
                        geo=geo,
                        industry=evidence,
                        exact=core == w,
                    )
                )
            options.sort(key=lambda x: (-x["score"], x["name"]))
            if not options:
                continue
            best = options[0]
            gap = best["score"] - options[1]["score"] if len(options) > 1 else 1.0
            accept = best["exact"] or (
                best["score"] >= 0.55 and gap >= 0.038 and best["lex"] >= 0.65
            )
            trace[i].append(
                dict(mention=original, alternatives=options[:4], gap=gap, accept=accept)
            )
            if accept and best["name"] not in r["companies"]:
                old = out[i].get(best["name"])
                if not old or old["score"] < best["score"]:
                    out[i][best["name"]] = best
        return (
            [
                (sorted(z.values(), key=lambda x: (-x["score"], x["name"]))[:3], tr)
                for z, tr in zip(out, trace)
            ],
            time.perf_counter() - start,
        )

    return select


if __name__ == "__main__":
    import sys, json, contextlib

    sys.stdin.reconfigure(encoding="utf-8")
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        select = build(**json.loads(sys.stdin.readline()))
        print("true", file=out, flush=True)
        for line in sys.stdin:
            result = select([json.loads(line)])[0][0][0]
            print(json.dumps(result), file=out, flush=True)
