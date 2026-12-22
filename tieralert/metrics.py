"""Binary alert metrics and supplier-evidence metrics, on different denominators."""
from math import sqrt


def ratio(x, n):
    return x / n if n else None


def keyed(rows):
    d = {}
    for r in rows:
        k = (r["report_id"], r["buyer"])
        if k in d:
            raise ValueError("Duplicate report/buyer pair")
        if type(r["alert"]) is not bool:
            raise ValueError("Expected boolean alert")
        d[k] = r
    return d


def evaluate(predictions, reference):
    p = keyed(predictions)
    g = keyed(reference)
    if not g or p.keys() != g.keys():
        raise ValueError("Expected identical nonempty report/buyer keys")
    tp = fp = fn = tn = saa = aec = eligible = 0
    entities = {}
    for k, r in g.items():
        pred = p[k]
        if r["alert"]:
            if pred["alert"]:
                tp += 1
            else:
                fn += 1
        elif pred["alert"]:
            fp += 1
        else:
            tn += 1
        if r.get("supplier") and r["alert"] and pred["alert"]:
            eligible += 1
            saa += r["supplier"] in pred["explicit"]
            aec += any(path[-1] == r["supplier"] for path in pred["paths"])
        if r.get("entities") is not None:
            pair = (set(r["entities"]), set(pred["candidates"]))
            if entities.setdefault(k[0], pair) != pair:
                raise ValueError(
                    "Report-level candidates and reference entities must be consistent"
                )
    denom = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    n = sum(len(a) for a, b in entities.values())
    return dict(
        n=len(g),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        accuracy=ratio(tp + tn, len(g)),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        mcc=ratio(tp * tn - fp * fn, denom),
        entity_count=n,
        er=ratio(sum(len(a & b) for a, b in entities.values()), n),
        labeled_tp=eligible,
        saa=ratio(saa, eligible),
        aec=ratio(aec, eligible),
    )
