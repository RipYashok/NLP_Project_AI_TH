import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from retrieve import load, sha
from run_experiments import configuration


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def validate():
    queries = load("data/queries.jsonl")
    docs = load("data/corpus.jsonl")
    ids = {d["doc_id"] for d in docs}
    assert len(ids) == len(docs) and all(
        d["text"] and d["url"].endswith(d["doc_id"].split("::")[0]) for d in docs
    )
    qs = {q["query_id"]: q for q in queries}
    assert len(qs) == len(queries) == len({q["text"].lower() for q in queries})
    groups = {}
    for q in queries:
        assert groups.setdefault(q["group_id"], q["split"]) == q["split"]
        assert q["split"] in ("dev", "test") and q["query_type"] in (
            "api",
            "natural",
            "error",
        )
    print(Counter((q["split"], q["query_type"]) for q in queries))
    labels = defaultdict(dict)
    for row in read("data/qrels.tsv"):
        q, d, g = row["query_id"], row["doc_id"], int(row["relevance"])
        assert q in qs and d in ids and g in range(3) and d not in labels[q]
        labels[q][d] = g
    meta = read("data/annotation_metadata.tsv")
    assert (
        len(meta)
        == len({(r["query_id"], r["doc_id"]) for r in meta})
        == sum(map(len, labels.values()))
    )
    assert all(
        r["doc_id"] in labels[r["query_id"]]
        and r["review_status"] in ("ai_draft", "human")
        for r in meta
    )
    assert all(2 in labels[q].values() for q in qs)
    return qs, labels, ids


def metrics(run, label):
    def dcg(g):
        return sum((2**x - 1) / math.log2(i + 2) for i, x in enumerate(g[:10]))

    gains = [label.get(d, 0) for d in run[:10]]
    hits = [i for i, g in enumerate(gains, 1) if g == 2]
    return [
        dcg(gains) / dcg(sorted(label.values(), reverse=True)),
        1 / hits[0] if hits else 0,
        len(hits) / list(label.values()).count(2),
        sum(d in label for d in run[:10]) / len(gains) if gains else 0,
        len(gains),
    ]


def save(name, head, rows):
    with open("results/" + name + ".csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split() + ["ndcg", "mrr", "recall", "judged", "returned"])
        w.writerows(rows)


def evaluate(freeze=False):
    qs, labels, ids = validate()
    config = configuration()
    if not freeze:
        assert (
            json.loads(Path("configs/frozen.json").read_text())["configuration"]
            == config
        )
        hashes = {
            p: sha("data/" + p + ".tsv") for p in ["qrels", "annotation_metadata"]
        }
        assert json.loads(Path("configs/labels.json").read_text()) == hashes
    human = defaultdict(dict)
    for r in read("data/annotation_metadata.tsv"):
        if r["review_status"] == "human":
            q, d = r["query_id"], r["doc_id"]
            human[q][d] = labels[q][d]
    summary = []
    details = []
    diffs = {}
    for split in ["dev"] if freeze else ["dev", "test"]:
        meta = json.loads(Path(f"results/{split}_meta.json").read_text())
        assert meta["config"] == config
        assert meta["n"] == sum(q["split"] == split for q in qs.values())
        runs = defaultdict(list)
        for r in load("results/" + split + ".jsonl"):
            key = r["query_id"], r["method"]
            assert (
                qs[key[0]]["split"] == split
                and r["doc_id"] in ids
                and r["doc_id"] not in runs[key]
                and r["rank"] == len(runs[key]) + 1
            )
            runs[key].append(r["doc_id"])
        methods = (
            ["BM25", "E5", "RRF"]
            + (["ID0.25", "ID0.5", "ID1.0"] if split == "dev" else ["ID"])
            + ["CE"]
        )
        for method in methods:
            scores = {}
            for q, row in qs.items():
                if row["split"] != split:
                    continue
                scores[q] = metrics(runs[q, method], labels[q])
                details.append([split, method, q, *scores[q]])
            for typ in ["all", "natural", "api", "error"] + (
                ["pilot"] if split == "dev" else []
            ):
                sub = [
                    s
                    for q, s in scores.items()
                    if typ == "all"
                    or qs[q]["query_type"] == typ
                    or (typ == "pilot" and int(q[-2:]) <= 24)
                ]
                summary.append([split, method, typ, len(sub), *np.mean(sub, axis=0)])
                if typ in ("all", "pilot"):
                    print(split, method, typ, *np.round(summary[-1][4:8], 4))
            if split == "test":
                diffs[method] = scores
                subset = [q for q in scores if 2 in human.get(q, {}).values()]
                if subset:
                    for tag, truth in [
                        ("reviewed_mixed", labels),
                        ("human_only", human),
                    ]:
                        vals = [metrics(runs[q, method], truth[q]) for q in subset]
                        summary.append(
                            [split, method, tag, len(vals), *np.mean(vals, axis=0)]
                        )
    if freeze:
        best = max(
            (r for r in summary if r[2] == "all" and r[1] in methods[2:-1]),
            key=lambda r: r[4],
        )
        weight = 0 if best[1] == "RRF" else float(best[1][2:])
        cfg = {
            "weight": weight,
            "configuration": configuration(),
            "dev_labels": [
                r for r in read("data/qrels.tsv") if qs[r["query_id"]]["split"] == "dev"
            ],
        }
        path = Path("configs/frozen.json")
        if path.exists():
            assert cfg == json.loads(path.read_text())
        else:
            path.write_text(json.dumps(cfg, indent=2))
        save("dev_selection", "split method type n", summary)
        return
    save("summary", "split method type n", summary)
    save("per_query", "split method query_id", details)
    groups = defaultdict(list)
    for q, v in diffs["ID"].items():
        groups[qs[q]["group_id"]].append(v[0] - diffs["RRF"][q][0])
    x = np.array([[sum(g), len(g)] for g in groups.values()])
    samples = np.random.default_rng(42).choice(len(x), (10000, len(x)))
    a, b = x[samples].sum(1).T
    stats = {
        "delta": x[:, 0].sum() / x[:, 1].sum(),
        "ci": np.quantile(a / b, [0.025, 0.975]).tolist(),
        "better": int(sum(x[:, 0] > 0)),
        "worse": int(sum(x[:, 0] < 0)),
    }
    Path("results/bootstrap.json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    evaluate("--freeze" in sys.argv)
