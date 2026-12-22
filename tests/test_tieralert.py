import unittest
from inference import read, ROOT
from tieralert.pipeline import Pipeline
from tieralert.metrics import evaluate
from tieralert.graph import Network
from tieralert import alignment, operator, temporal, nli


class Tests(unittest.TestCase):
    def setUp(self):
        self.graph = read(ROOT / "examples/graph.json")
        self.conf = read(ROOT / "configs/default.json")
        self.docs = read(ROOT / "examples/replay.json")
        self.dm = self.docs[0]["state"]
        self.net = Network(**self.graph)
        self.app = Pipeline(self.graph, self.conf)

    def test_replay_and_metrics(self):
        results = [r for d in self.docs for r in self.app.run(d)]
        self.assertEqual([r["action"] for r in results], ["review", "skip", "watch", "skip"])
        metrics = evaluate(results, read(ROOT / "examples/reference.json"))
        self.assertEqual((metrics["tp"], metrics["tn"], metrics["entity_count"]), (1, 3, 2))
        self.assertEqual(metrics["aec"], 1)
        self.assertEqual(metrics["saa"], 1)
        self.assertEqual(metrics["er"], 1)

    def test_temporal_never_adds(self):
        self.assertEqual(temporal.route(self.docs[1]["text"], False), "skip")
        self.assertEqual(
            temporal.route(self.docs[1]["text"] + " " + self.docs[0]["text"], True), "review"
        )

    def test_industry_boundary_and_fallback(self):
        self.dm["involved"]["industries"] = ["A", "B", "C"]
        for scores, want in [
            ([0.649, 0.01, 0.2], ["A", "B", "C"]),
            ([0.65, 0.25, 0.249], ["A", "B"]),
        ]:
            out, _ = nli.entity_verify(self.dm, "example", lambda *_: scores, self.conf)
            self.assertEqual(out["involved"]["industries"], want)

    def test_graph(self):
        self.assertEqual(self.net.paths("Aster Mobility", self.dm, 1), [])
        self.assertEqual(
            self.net.paths("Aster Mobility", self.dm, 2),
            [["Aster Mobility", "Cobalt Systems", "Quartz Components"]],
        )
        self.net.up["Cobalt Systems"].add("Aster Mobility")
        self.assertEqual(len(self.net.paths("Aster Mobility", self.dm, 4)), 1)
        self.dm["ongoing_disruption"] = False
        self.assertFalse(self.net.paths("Aster Mobility", self.dm, 4))

    def test_four_hop_boundary(self):
        names = [p["name"] for p in self.graph["profiles"]]
        self.dm["involved"]["companies"] = [names[-1]]
        g = Network(self.graph["profiles"], zip(names, names[1:]))
        self.assertFalse(g.paths(names[0], self.dm, 3))
        self.assertEqual(g.paths(names[0], self.dm, 4), [names])

    def test_same_node(self):
        self.net.nodes["Quartz Components"]["countries"] = ["Mexico"]
        self.dm["involved"] = dict(companies=[], industries=["Metals"], countries=["Canada"])
        self.assertEqual(self.net.paths("Aster Mobility", self.dm, 4), [])
        self.dm["scope"] = "country"
        self.assertEqual(
            self.net.paths("Aster Mobility", self.dm, 4), [["Aster Mobility", "Cobalt Systems"]]
        )

    def test_ambiguous_operator(self):
        index = operator.make_index([{"name": "Quartz Ltd"}, {"name": "Quartz Inc"}])
        self.assertIsNone(operator.ownership("Quartz has suspended production.", [], [], index))

    def test_alias_policy(self):
        adds = [dict(name="Quartz Components", mention="Quartz")]
        self.assertEqual(
            alignment.policy({"text": "Quartz has stopped", "companies": []}, adds), "mention"
        )
        self.assertEqual(
            alignment.policy({"text": "A partner of Quartz", "companies": []}, adds), "rank"
        )
        self.assertEqual(alignment.route([], adds).resolve(["Quartz"]), ["Quartz Components"])

    def test_invalid_labels_and_denominators(self):
        refs = read(ROOT / "examples/reference.json")
        with self.assertRaises(ValueError):
            evaluate([], refs)
        with self.assertRaises(ValueError):
            evaluate(refs + refs, refs)
        rows = self.app.run(self.docs[1])
        z = evaluate(rows, refs[2:])
        self.assertIsNone(z["saa"])
        self.assertIsNone(z["mcc"])

    def test_neural_control_flow_without_models(self):
        class Stub:
            def additions(self, item):
                return []

            def score(self, state, questions):
                answers = {"type": "Other", "scope": "industries"}
                return {k: {answers.get(k, "true"): 1.0} for k in questions}

            def support(self, text, hypotheses):
                return [0.9, 0.1]

        app = Pipeline(self.graph, self.conf, Stub())
        with self.assertRaises(ValueError):
            app.run(self.docs[0])
        row = app.run(read(ROOT / "examples/reports.json")[0])[0]
        self.assertTrue(row["alert"])
        self.assertEqual(row["endpoints"], ["Quartz Components"])

    def test_question_schema(self):
        from tieralert.lev import boolean, choice

        self.assertEqual(boolean("current?", "yes", "no")["type"], "noul")
        self.assertEqual(choice("cause?", {"a": "a"})["type"], "choice")
        self.assertEqual(self.conf["question_batch"], 8)
        self.assertEqual(len(self.conf["events"]), 9)

    def test_csv_import_and_original_options(self):
        import tempfile
        from pathlib import Path
        from tieralert.graph import from_csv

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.csv"
            path.write_text(
                "Supplier,Supplier Industry,Supplier Country,Customer,Customer Industry,Customer Country\nQuartz Inc,Metals,Canada,Aster Ltd,Automotive,USA\n",
                encoding="utf8",
            )
            app = Pipeline(from_csv(path), self.conf)
            opts = app.candidates.get("Quartz announced a Canadian outage.")
            self.assertEqual(opts["companies"], ["Quartz Inc"])
            self.assertEqual(opts["countries"], ["Canada"])
            self.assertEqual(opts["industries"], ["Automotive", "Metals"])

    def test_different_industry_same_country(self):
        self.dm["involved"] = dict(companies=[], industries=["Metals"], countries=["Canada"])
        self.assertEqual(
            self.net.paths("Aster Mobility", self.dm, 4),
            [["Aster Mobility", "Cobalt Systems", "Quartz Components"]],
        )
