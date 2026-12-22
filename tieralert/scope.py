"""Extract a bounded operating interruption and determine admissible graph expansion."""
import re
from collections import defaultdict
from copy import deepcopy

rx = lambda s: re.compile(s, re.I)
FAC = rx(
    r"\b(?:plants?|facilit(?:y|ies)|factor(?:y|ies)|mines?|smelters?|refiner(?:y|ies)|mills?|mining|processing|assembly|furnaces?|production|manufacturing|operations?|output|shipments?|deliveries|ports?|warehouses?|pipelines?|terminals?|airports?|transportation|lines?|distribution|supply|exports?|drilling)\b"
)
ACT = rx(
    r"\b(?:suspend(?:ed|s|ing)?|suspension|halt(?:ed|s|ing)?|paus(?:e|ed|es|ing)|shut(?:s|ting)?[ -]?(?:down|in)|shutter(?:ed|s)?|clos(?:ed|es|ure|ing)|stop(?:page|ped|s|ping)?|outage|interrupt(?:ions?|ed|s)|evacuat(?:ed|ion)|force majeure|idled|curtail(?:ed|ment|s)|blockad(?:e|ed)|disrupt(?:ed|s|ing)|crippl(?:ed|es|ing))\b"
)
NON = rx(
    r"\b(?:could|might|may|would|will|can|planning|plans? to|propos(?:es|ed|al)|scheduled to|potential|threatens?|risk of|expected to|if|avert(?:ed)?|unaffected|without|not|never|no longer|last year|years ago|previously|historical)\b"
)
REC = rx(
    r"\b(?:resumed|resumes|restarted|restarts|reopened|reopens|back (?:in operation|to normal)|returned to normal|restored|lifted|ended|fully operational|operating normally|normal operations have resumed)\b"
)
BROAD = rx(
    r"\b(?:nationwide|countrywide|economy.wide|industry.wide|sector.wide|across (?:the )?(?:entire |whole )?(?:country|nation|sector|industry)|multiple (?:companies|producers|operators)|all (?:companies|operators|producers)|national (?:strike|lockdown)|export ban|import ban)\b"
)
STRONG = rx(
    r"\b(?:until further notice|effective immediately|immediately|has been|have been|is now|are now|currently|remains?|temporarily|temporary|is stopped|has halted|has suspended|are suspended|is suspended|has shut|has stopped|declared force majeure|suspended operations|halted production)\b"
)


def chunks(text):
    return [z.strip() for z in re.split(r"\n+|(?<=[.!?;])\s+(?=[A-Z])", text) if z.strip()]


def claims(text):
    seq = chunks(text)
    items = []
    for i, s in enumerate(seq):
        for a in ACT.finditer(s):
            start = max(0, a.start() - 100)
            window = s[start : a.end() + 105]
            if not FAC.search(window):
                continue
            prefix = s[start : a.start()].lower()
            if NON.search(re.split(r"[,;:]| but | while | after ", prefix)[-1]):
                continue
            if REC.search(s[: a.start()]) or re.search(
                r"\b(?:no|without)\s+(?:\w+\s+){0,3}$", prefix
            ):
                continue
            items.append(dict(i=i, excerpt=s[:700], verb=a[0], strong=bool(STRONG.search(window))))
            break
    return items


def features(r):
    text = r["text"]
    seq = chunks(text)
    cl = claims(text)
    return dict(
        claims=cl,
        wide=bool(BROAD.search(text)),
        recovered=bool(REC.search(" ".join(seq[:2])))
        or bool(cl and any(REC.search(z) and not NON.search(z) for z in seq[cl[-1]["i"] + 1 :])),
        strong=any(x["strong"] for x in cl),
    )


# An operator can be inferred only from an unambiguous name in the article.
LEGAL = rx(
    r"\b(?:corp(?:oration)?|inc(?:orporated)?|co|company|holdings?|group|llc|limited|ltd|plc|ag|se|ab|sa|asa|spa|nv|gmbh|pjsc|oyj)\b"
)


def norm(t):
    return " ".join(re.findall(r"\w+", t.casefold()))


def anchored(name, text):
    # A mention in a quotation or a later paragraph cannot establish the operator.
    core = LEGAL.sub(" ", name.replace("&", " and "))
    parts = re.findall(r"\w+", core)
    if not parts or len("".join(parts)) < 3:
        return False
    if len(parts) == 1 and parts[0].lower() in {
        "energy",
        "power",
        "national",
        "international",
        "logistics",
        "industry",
        "global",
        "united",
        "services",
        "industrial",
        "technology",
        "products",
        "metals",
        "electric",
        "general",
        "first",
        "steel",
        "petroleum",
        "engineering",
        "reliability",
        "transport",
        "shipping",
        "market",
        "automotive",
    }:
        return False
    # Preserve punctuation inside a name. Possessive letters cannot join to a sector noun.
    form = r"[ -]+".join(map(re.escape, parts))
    lead = " ".join(chunks(text)[:2]).replace("&", " and ")
    return bool(re.search(r"(?<![\w'\u2019])" + form + r"(?!\w)", lead, re.I))


DIRECT = rx(
    r"\b(?:operations?|production|manufacturing|work|output|processing|shipments?|deliveries|assembly lines?)\b[^.;:]{0,65}?\b(?:is|are|was|were|have been|has been|remain|remains)\s+(?:(?:immediately|currently|temporarily|completely|indefinitely|partially|fully|now|still)\s+){0,2}(?:suspended|halted|stopped|shut down|shut in|interrupted|closed|idled)\b"
)
ONGOING = rx(
    r"\b(?:immediately|until further notice|remain(?:s)?|indefinitely|currently|is|are|has been|have been|effective today)\b"
)


def literal(s):
    for m in DIRECT.finditer(s):
        if ONGOING.search(m[0]) and not NON.search(m[0]) and not REC.search(s):
            return True
    return False


def decide(text, candidates, dm, f, mode="full"):
    """Pure input function. The target automaker and reference graph are deliberately unavailable."""
    prediction = deepcopy(dm)
    v = prediction["involved"]
    why = {"action": "retain", "evidence": None}
    if mode == "v2" or f["wide"] or f["recovered"] or not f["claims"]:
        return prediction, why
    accepted = list(v["companies"])
    current = prediction["ongoing_disruption"]
    best = None
    for z in f["claims"]:
        a, b = z["shared"]
        semantic = a >= 0.65 and a - b >= 0.25
        declarative = literal(z["excerpt"])
        qualified = {"neural": semantic, "literal": declarative}.get(mode, semantic or declarative)
        if qualified:
            best = dict(i=z["i"], verb=z["verb"], nli=a, contrast=b, direct=declarative)
            break
    reason = None
    if current and accepted and mode not in ("rescue",):
        # An explicit, bounded facility event must not propagate via unrelated peers.
        if (best and any(anchored(n, text) for n in accepted)) or (
            mode == "scope_all" and f["claims"]
        ):
            reason = "bind"
    elif not accepted and mode not in ("bind", "scope_all") and best:
        names = [x for x in candidates if anchored(x, text)]
        if len(set(names)) == 1 and len(set(candidates)) == 1:
            accepted = names
            reason = "recover_link" if current else "recover_event"
    if not reason:
        return prediction, why
    prediction["ongoing_disruption"] = True
    if not current:
        prediction["type"] = "Other"
    prediction["scope"] = "industries"
    v.update(companies=accepted, countries=[], industries=[])
    return prediction, dict(action=reason, evidence=best)
