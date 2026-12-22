import copy
from .scope import features, decide


def entity_verify(dm, article, score, config):
    info = {"changes": [], "scope_support": {}, "industry_support": {}}
    industries = dm["involved"]["industries"]
    if not dm["ongoing_disruption"] or dm["scope"] != "industries" or len(industries) < 2:
        return dm, info
    countries = dm["involved"]["countries"]
    loc = " in " + countries[0] if len(countries) == 1 else ""
    hypotheses = [
        f"The event is currently causing direct operational disruption in the {industry.replace('&', 'and')} sector{loc}."
        for industry in industries
    ]
    support = dict(zip(industries, score(article, hypotheses), strict=True))
    info["industry_support"] = support
    if max(support.values()) < config["industry_anchor"]:
        return dm, info
    removed = [name for name, score in support.items() if score < config["industry_keep"]]
    if not removed:
        return dm, info
    result = copy.deepcopy(dm)
    result["involved"]["industries"] = [name for name in industries if name not in removed]
    info["changes"].append({"removed_industries": removed})
    return result, info


def score_local(text, candidates, dm, score):
    f = features({"text": text})
    if not candidates or f["wide"] or f["recovered"]:
        return f
    for c in f["claims"]:
        hypotheses = [
            "This incident is currently interrupting production, operations or deliveries.",
            "The interruption is only a future possibility or has already ended.",
        ]
        c["shared"] = score(c["excerpt"], hypotheses)
    return f


def revise(text, candidates, dm, features, mode="full"):
    if not candidates:
        return dm, dict(action="retain", evidence=None)
    return decide(text, candidates, dm, features, mode)
