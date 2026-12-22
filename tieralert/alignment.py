"""Adapter between the SEA matcher and the frozen LEV detector."""
from dataclasses import dataclass
import re


@dataclass
class Alignment:
    canonical: list
    presented: list
    reverse: dict

    def resolve(self, selected):
        return list(dict.fromkeys(self.reverse.get(c, c) for c in selected))


def route(companies, additions, mode="mention"):
    """Keep original candidates unchanged. Never reassign an existing name."""
    if mode not in ("rank", "mention"):
        raise ValueError("mode must be 'rank' or 'mention'")
    canonical = [item["name"] for item in additions]
    presented = []
    reverse = {}
    reserved = set(companies).union(canonical)
    for item in additions:
        name = item["name"]
        alias = item["mention"]
        if mode == "mention" and alias not in reserved:
            presented.append(alias)
            reverse[alias] = name
            reserved.add(alias)
        else:
            presented.append(name)
    return Alignment(canonical, presented, reverse)


def detect(lev, client, scene, original_options, additions, mode="mention"):
    """After this call, run the original NLI verifier and graph query unchanged."""
    row = route(original_options["companies"], additions, mode)

    class Candidates:
        def get(self, text):
            if text != scene["news_article"]:
                raise ValueError("article changed during detection")
            return dict(original_options, companies=original_options["companies"] + row.presented)

    dm, opts, evidence = lev.detect(client, scene, Candidates())
    dm["involved"]["companies"] = row.resolve(dm["involved"]["companies"])
    return dm, opts, dict(evidence, sea={"reverse": row.reverse, "candidates": additions})


# The public benchmark and four real-report batches informed rule development and version selection.
# Require possessive syntax or a direct subject role, never just a corporate suffix.
_marker = re.compile(
    r"(?:['\u2019]s\b|\s+(?:has|have|had|is|was|were|are|will|said|reported|announced|operates|shut|halted|suspended|closed|confirmed|warned|issued)\b)",
    re.I,
)


def standalone(text, alias):
    for m in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text):
        if _marker.match(text, m.end()):
            return True
    return False


def policy(item, additions):
    aliases = route(item["companies"], additions, "mention").reverse
    if aliases and all(standalone(item["text"], alias) for alias in aliases):
        return "mention"
    return "rank"
