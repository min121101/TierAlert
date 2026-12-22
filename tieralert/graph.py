"""Portable graph evaluator using buyer-to-supplier edges."""
from collections import defaultdict
from types import SimpleNamespace
from .names import Resolver, _core_key
import csv


def from_csv(path):
    fields = (
        "Supplier",
        "Supplier Industry",
        "Supplier Country",
        "Customer",
        "Customer Industry",
        "Customer Country",
    )
    nodes = {}
    edges = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not all((row.get(k) or "").strip() for k in fields):
                continue
            s, si, sc, c, ci, cc = (row[k].strip() for k in fields)
            for n, i, t in ((s, si, sc), (c, ci, cc)):
                if n not in nodes:
                    nodes[n] = dict(name=n, core=_core_key(n), industry=i, countries=[])
                if t not in nodes[n]["countries"]:
                    nodes[n]["countries"].append(t)
            edges[c, s] = None
    return dict(profiles=[nodes[n] for n in sorted(nodes)], edges=list(edges))


class Network:
    def __init__(self, profiles, edges):
        self.nodes = {p["name"]: p for p in profiles}
        if not self.nodes or len(self.nodes) != len(profiles):
            raise ValueError("Profiles must have distinct canonical names")
        self.resolver = Resolver(
            SimpleNamespace(
                countries={n: p["countries"] for n, p in self.nodes.items()},
                industry={n: p["industry"] for n, p in self.nodes.items()},
            )
        )
        self.up = defaultdict(set)
        for buyer, supplier in edges:
            if buyer not in self.nodes or supplier not in self.nodes:
                raise ValueError("Edge refers to unknown company")
            self.up[buyer].add(supplier)

    def paths(self, firm, dm, depth):
        if firm not in self.nodes:
            raise ValueError("Unknown buyer: " + firm)
        if dm["scope"] not in {"country", "industries"}:
            raise ValueError("Invalid scope")
        if not dm["ongoing_disruption"]:
            return []
        a = self.resolver.disruption(**dm["involved"], scope=dm["scope"])["match"]

        def hit(u):
            n = self.nodes[u]
            return u in a["companies"] or (
                bool(set(n["countries"]).intersection(a["countries"]))
                and (dm["scope"] == "country" or n["industry"] in a["industries"])
            )

        def visit(path):
            if len(path) > depth:
                return
            for u in sorted(self.up[path[-1]]):
                if u in path:
                    continue
                nxt = path + [u]
                if hit(u):
                    yield nxt
                yield from visit(nxt)

        return list(visit([firm]))
