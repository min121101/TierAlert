"""Restrict only when the article supports a specific reporting operator.
No company-specific overrides, feed identifiers, label or monitored-firm input."""
from collections import defaultdict
import re, copy
from .scope import ACT, LEGAL, NON, REC, rx, norm


def norm2(t):
    return norm(t.replace("&", " and "))


def core(t):
    return norm2(LEGAL.sub(" ", t))


common = set(
    "operations resources holdings global national international industrial international services energy manufacturing logistics transport shipping industry general electric steel petroleum engineering reliability market automotive metals automotive equipment government technologies technology products united water gas group regional enterprise first area storm export management southern western eastern northern rail production development oil chemical plant mining company natural china india australia japan europe canada".split()
)


def unique_name(s):
    return len(s.replace(" ", "")) >= 3 and s not in common


def make_index(profiles):
    names = defaultdict(set)
    prefix = defaultdict(set)
    for z in profiles:
        n = core(z["name"])
        if not unique_name(n):
            continue
        names[n].add(z["name"])
        w = n.split()[0]
        if unique_name(w):
            prefix[w].add(n)
    return names, prefix


corp = rx(
    r"^\s+(?:corporation|corp|inc|plc|limited|ltd|company|co|group|holdings|ag|asa|sa|ab|se|llc|nv|gmbh)\b"
)
active = rx(
    r"\b(?:ha(?:s|ve) (?:temporarily |parti(?:ally|al) |now |already )?(?:suspended|halted|stopped|shut|closed|declared|paused)|(?:remains?|are|is|were|was|has been|have been) (?:currently |partially |temporarily |indefinitely |immediately |now )?(?:suspended|halted|stopped|shut|closed|idled)|suspends|halts|stops|shuts down|until further notice|declares? force majeure|outage affecting|immediate effect|suspended today|effective immediately)\b"
)
specific = rx(
    r"\b(?:mine|refinery|plant|factory|facility|line|operations?|production|complex|site|shipment|output|deliveries|supply|rail|transport|export|port|processing|power|assembly|manufacturing|distribution|order|pipeline|smelter|mill|employees?)\b"
)


def lead(text):
    return " ".join([p for p in text.splitlines() if p.strip()][:2])[:490]


def ownership(text, cand, accepted, index, expand=True):
    names, prefix = index
    # Operators reported in the headline or dateline carry more weight than names inside the body.
    source = lead(text)
    headline = text.splitlines()[0]
    w = norm2(source).split()
    full = " " + norm2(text) + " "
    cap = set(re.findall(r"\b[A-Z][\w-]*\b", source))
    strong = set(core(x) for x in cap)
    seen = {}
    for i, stem in enumerate(w):
        if stem not in prefix or (
            stem not in strong and not any(n in [core(x) for x in cand] for n in prefix[stem])
        ):
            continue
        for n in prefix[stem]:
            size = len(n.split())
            if w[i : i + size] != n.split():
                continue
            if w[max(0, i - 1) : i] == ["s"]:
                continue
            if size == 1 and stem not in strong:
                continue
            if (
                i > 0
                and w[i - 1] in ["united", "of", "del", "de"]
                and size == 1
                and stem not in norm2(headline).split()
            ):
                continue
            if len(names[n]) != 1:
                continue
            company = next(iter(names[n]))
            in_title = (" " + n + " ") in (" " + norm2(headline) + " ")
            after = " " + " ".join(w[i + size : i + size + 3])
            legal = bool(corp.search(after))
            repeat = full.count(" " + n + " ") >= 2
            if company not in cand and (not expand or not (in_title and repeat or legal)):
                continue
            if size == 1 and not (legal or in_title or company in accepted):
                continue
            score = (
                (6 if legal else 0)
                + (3 if in_title else 0)
                + min(size, 3)
                + (1 if repeat else 0)
                + (2 if company in accepted else 0)
            )
            if company not in seen or score > seen[company][0]:
                seen[company] = (score, n)
    # Use a short subject only if the detector already accepts exactly one matching company.
    if not seen and len(accepted) == 1:
        short = core(accepted[0]).split()
        if short and unique_name(short[0]) and short[0] in strong:
            if re.search(
                r"\b"
                + re.escape(short[0])
                + r"(?:['\u2019]s|\s+(?:has|is|have|said|reported|announced|confirms|suspended|halted|temporarily|will|declares))\b",
                source,
                re.I,
            ):
                return accepted[0]
    if not seen:
        return None
    # A longer corporate name takes precedence over its contained short alias.
    for k, (s, n) in list(seen.items()):
        if any(m.startswith(n + " ") and len(m) > len(n) for _, m in seen.values()):
            seen.pop(k)
    out = sorted(seen, key=lambda k: (-seen[k][0], k))
    if not out or seen[out[0]][0] < 5:
        return None
    if len(out) > 1 and seen[out[0]][0] - seen[out[1]][0] < 2:
        return None
    return out[0]


def resolve(text, candidates, dm, f, v3, index, mode="joint"):
    """V3 is the original decision under continuing ambiguity."""
    if f["wide"] or f["recovered"]:
        return v3, "unchanged", None
    accepted = dm["involved"]["companies"]
    owner = ownership(text, candidates, accepted, index, mode != "no_expand")
    if not owner:
        return v3, "unchanged", None
    current = dm["ongoing_disruption"]
    semantic = any(
        c.get("shared", [0, 0])[0] >= 0.65 and c["shared"][0] - c["shared"][1] >= 0.25
        for c in f["claims"]
    )
    local = False
    for sent in re.split(r"\n+|(?<=[.!?;])\s+(?=[A-Z])", text):
        # An adverbial marker by itself does not establish an interruption.
        if not ACT.search(sent):
            continue
        for a in active.finditer(sent):
            if not specific.search(sent[max(0, a.start() - 135) : a.end() + 125]):
                continue
            if NON.search(
                re.split(r"[,;:]| but | while | after ", sent[max(0, a.start() - 80) : a.start()])[
                    -1
                ]
            ):
                continue
            if REC.search(sent[: a.start()]):
                continue
            local = True
    reported = bool(f["claims"]) or bool(re.search(r"\bforce majeure\b", text, re.I))
    if current and owner in accepted and (reported or local) and mode != "recover_only":
        why = "specific"
    elif (local or semantic) and not accepted and mode != "restrict_only":
        why = "rescue"
    else:
        return v3, "unchanged", owner
    z = copy.deepcopy(dm)
    z.update(ongoing_disruption=True, scope="industries")
    if not current:
        z["type"] = "Other"
    z["involved"].update(companies=[owner], countries=[], industries=[])
    return z, why, owner
