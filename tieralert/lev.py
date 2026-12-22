"""Archived LEV questions with a portable scorer interface."""
KINDS = ("countries", "industries", "companies")


def choice(prompt, criteria):
    return {"type": "choice", "instructions": prompt, "criteria": criteria}


def boolean(prompt, yes, no):
    return {"type": "noul", "instructions": prompt, "criteria": {"true": yes, "false": no}}


def winner(scores):
    return max(scores, key=scores.get)


class Options:
    def __init__(self, options):
        self.options = options

    def get(self, text):
        return self.options


class Detector:
    def __init__(self, config):
        self.events = config["events"]
        self.group = config["question_batch"]
        if self.group < 1:
            raise ValueError("question_batch must be positive")

    def pack(self, items):
        for start in range(0, len(items), self.group):
            yield items[start : start + self.group]

    def detect(self, client, scenario, candidates):
        state = {"article": scenario["news_article"]}
        base = client.score(
            state,
            {
                "ongoing": boolean(
                    "Does the article say something is CURRENTLY disrupting production, supply, transport, or trade?",
                    "An event is currently interrupting operations.",
                    "No current interruption. It is background, historical, resolved, or only a forecast.",
                ),
                "type": choice(
                    "If the article reports a current disruption, what is its most specific cause?",
                    self.events,
                ),
                "scope": choice(
                    "If there is a disruption, does it extend generally across the economy, or is it confined to a sector or site?",
                    {
                        "country": "Affects economic activity in the places generally.",
                        "industries": "Confined to specific industries, facilities or sites.",
                    },
                ),
            },
        )
        ongoing = winner(base["ongoing"]) == "true"
        out = {
            "ongoing_disruption": ongoing,
            "type": winner(base["type"]) if ongoing else "None",
            "scope": winner(base["scope"]) if ongoing else "country",
            "involved": {k: [] for k in KINDS},
        }
        all_candidates = candidates.get(scenario["news_article"])
        evidence = {}
        if ongoing:
            options = [(kind, name) for kind in KINDS for name in all_candidates[kind]]
            singular = {"countries": "country", "industries": "industry", "companies": "company"}
            for group in self.pack(options):
                questions = {
                    str(i): boolean(
                        f"Is the {singular[kind]} {name} directly disrupted according to the article? Use the article's evidence.",
                        f"The current disruption directly affects {name}.",
                        f"{name} is not directly disrupted, is mentioned as background or customer, or is not supported.",
                    )
                    for i, (kind, name) in enumerate(group)
                }
                probabilities = client.score(state, questions)
                for i, (kind, name) in enumerate(group):
                    p = probabilities[str(i)]
                    evidence.setdefault(kind, {})[name] = p
                    if winner(p) == "true":
                        out["involved"][kind].append(name)
        return out, all_candidates, {"primary": base, "entities": evidence}
