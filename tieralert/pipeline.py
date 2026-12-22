"""One report, potentially many buyers. Labels never enter the pipeline."""
from copy import deepcopy
from . import alignment, lev, nli, operator, temporal
from .graph import Network
from .candidates import Candidates


class Pipeline:
    def __init__(self, graph, config, backend=None):
        self.network = Network(graph["profiles"], graph["edges"])
        self.candidates = Candidates(self.network.resolver)
        self.index = operator.make_index(graph["profiles"])
        self.config = config
        self.backend = backend
        self.detector = lev.Detector(config)

    def run(self, report):
        text = report["text"]
        if not text.strip():
            raise ValueError("Empty article")
        opts = report["candidates"] if "candidates" in report else self.candidates.get(text)
        if self.backend is None:
            # Synthetic or user-provided intermediate state, never a measured model prediction.
            raw = deepcopy(report["state"])
            names = opts["companies"]

            def support(article, hypotheses):
                vals = report["support"][article]
                if len(vals) != len(hypotheses):
                    raise ValueError("Missing fixture scores")
                return vals

        else:
            if "state" in report or "support" in report:
                raise ValueError("Neural mode does not accept precomputed states")
            item = dict(text=text, **opts)
            additions = self.backend.additions(item)
            mode = alignment.policy(item, additions)
            raw, presented, ev = alignment.detect(
                self.detector, self.backend, {"news_article": text}, opts, additions, mode
            )
            names = list(
                dict.fromkeys(ev["sea"]["reverse"].get(x, x) for x in presented["companies"])
            )
            support = self.backend.support
        dm, info = nli.entity_verify(raw, text, support, self.config)
        evidence = nli.score_local(text, names, dm, support)
        prior, _ = nli.revise(text, names, dm, evidence)
        final, reason, operator_name = operator.resolve(
            text, names, dm, evidence, prior, self.index
        )
        results = []
        for buyer in report["buyers"]:
            paths = self.network.paths(buyer, final, self.config["max_tier"])
            action = temporal.route(text, bool(paths))
            results.append(
                dict(
                    report_id=report["id"],
                    buyer=buyer,
                    alert=action == "review",
                    action=action,
                    candidates=names,
                    explicit=final["involved"]["companies"],
                    paths=paths,
                    endpoints=sorted({p[-1] for p in paths}),
                    event=final,
                    operator_action=reason,
                    operator_candidate=operator_name,
                    industry_support=info["industry_support"],
                    mode="neural" if self.backend is not None else "replay",
                )
            )
        return results
