import unittest
from dataclasses import replace
from app import solve
from corpus import Record, sample, LINKS
from engine import answer, parse, train, ID
from evaluate import metrics


class TestQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train()
        cls.examples = list(sample())

    def test_disjoint_entities(self):
        sets = [{node for e in sample(split=s) for d in e.docs for node in ID.findall(d.text)}
                for s in ("train", "dev", "test")]
        self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))

    def test_counts(self):
        self.assertEqual(len(self.examples), 240)
        self.assertEqual(sum(e.gold is None for e in self.examples), 120)
        self.assertEqual(sum(e.hops == 3 for e in self.examples), 120)

    def test_evidence(self):
        for e in self.examples:
            r = answer(e.query, e.docs, self.model)
            if r["value"] is not None:
                self.assertEqual(len(r["path"]), e.hops)
                node, route, key = parse(e.query)
                for idx, rel in zip(r["path"], route):
                    self.assertIn(LINKS[rel], e.docs[idx].text)
                    src, dst = ID.findall(e.docs[idx].text)
                    self.assertEqual(src, node)
                    node = dst
                last = e.docs[r["path"][-1]]
                self.assertIn(node, last.text)
                self.assertIn(str(r["value"]), last.text)
                self.assertEqual(last.year, 2026)
                self.assertGreaterEqual(last.quality, r["cut"])
            if e.kind in ("缺项", "断链", "冲突"):
                self.assertIsNone(r["value"])

    def test_bilingual(self):
        self.assertEqual(solve({"id": 1})["value"], 50)
        self.assertIsNone(solve({"id": 1, "mode": "单语"})["value"])
        self.assertNotIn("gold", solve({"id": 1}))

    def test_ambiguous_edge(self):
        e = self.examples[0]
        src, route, _ = parse(e.query)
        edge = Record(f"{src} {LINKS[route[0]]} ID LC99999", 2026, 1)
        self.assertIsNone(answer(e.query, (*e.docs, edge), self.model)["value"])

    def test_shuffled(self):
        for e in self.examples:
            a = answer(e.query, e.docs, self.model)
            b = answer(e.query, list(reversed(e.docs)), self.model)
            self.assertEqual(a["value"], b["value"])

    def test_boundary(self):
        e = self.examples[0]
        docs = [replace(d, quality=.5) for d in e.docs]
        self.assertEqual(answer(e.query, docs, self.model, threshold=.5)["value"], e.gold)
        self.assertIsNone(answer(e.query, docs, self.model, threshold=.51)["value"])

    def test_bad_request(self):
        for data in ({"id": -1}, {"id": 240}, {"id": 0, "threshold": 2},
                     {"id": 0, "query": "unknown"}, {"id": 0, "mode": "unknown"}):
            with self.assertRaises(ValueError):
                solve(data)

    def test_metrics(self):
        m = metrics([(10, 10), (11, None), (None, 12), (None, None)])
        self.assertEqual(m["accuracy"], 50)
        self.assertEqual(m["precision"], 50)
        self.assertEqual(m["unsupported"], 50)


if __name__ == "__main__":
    unittest.main()
