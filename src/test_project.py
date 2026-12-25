import math
import unittest
from collections import defaultdict

from evaluate import metrics, validate
from retrieve import Index, load, tokens


class Checks(unittest.TestCase):
    def test_metrics(self):
        labels = {"a": 2, "b": 1, "c": 2, "z": 0}
        self.assertEqual(metrics([], labels), [0, 0, 0, 0, 0])
        score, rr, recall, coverage, n = metrics(["x", "a", "b", "z"], labels)
        self.assertAlmostEqual(
            score, (3 / math.log2(3) + 0.5) / (3 + 3 / math.log2(3) + 0.5)
        )
        self.assertEqual((rr, recall, coverage, n), (0.5, 0.5, 0.75, 4))
        self.assertEqual(metrics(["a", "c", "b"], labels)[:3], [1, 1, 1])
        self.assertEqual(metrics(list(range(10)) + ["a"], labels)[:3], [0, 0, 0])

    def test_tokens(self):
        idx = Index()
        self.assertEqual(
            list(tokens("asyncio.wait_for()")),
            ["asyncio.wait_for", "asyncio", "wait", "for"],
        )
        self.assertFalse(idx.identifiers("run"))
        self.assertIn("subprocess.run", idx.identifiers("run()"))
        self.assertFalse(idx.identifiers("Asyncio.wait_for"))
        self.assertFalse(idx.identifiers("asyncio.wait_for_more"))
        self.assertIn("capture_output", idx.identifiers("capture_output=True"))

    def test_replay(self):
        qs, _, _ = validate()
        idx = Index()
        ids = {d["doc_id"]: i for i, d in enumerate(idx.docs)}
        for split in ["dev", "test"]:
            runs = defaultdict(list)
            for r in load("results/" + split + ".jsonl"):
                runs[r["query_id"], r["method"]].append(ids[r["doc_id"]])
            for q, row in qs.items():
                if row["split"] != split:
                    continue
                text = row["text"]
                a, b = runs[q, "BM25"], runs[q, "E5"]
                self.assertEqual(list(idx.bm25(text)), a)
                self.assertEqual(len(b), 50)
                base = runs[q, "RRF"]
                self.assertEqual(set(base[:20]), set(runs[q, "CE"]))
                self.assertEqual(list(idx.fuse(text, a, b, 0)), base)
                extra = list(idx.fuse(text, a, b, 0.25))
                self.assertEqual(set(base), set(extra))
                self.assertEqual(extra, runs[q, "ID" if split == "test" else "ID0.25"])
                if not idx.identifiers(text):
                    self.assertEqual(base, extra)


if __name__ == "__main__":
    unittest.main()
