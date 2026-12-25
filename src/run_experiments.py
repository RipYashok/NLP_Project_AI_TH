import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from retrieve import Index, Model, embeddings, load, ordered, sha


def configuration():
    return {
        "models": json.loads(Path("configs/models.json").read_text()),
        "corpus": sha("data/corpus.jsonl"),
        "queries": sha("data/queries.jsonl"),
        "bm25": [1.5, 0.75],
        "depth": 50,
        "k": 60,
        "rerank": 20,
        "max_tokens": 256,
        "batch": 8,
        "threads": 5,
        "device": "CPU",
    }


def run(split):
    for file, digest in json.loads(Path("configs/files.json").read_text()).items():
        assert sha(Path("cache") / file) == digest, file
    config = configuration()
    if split == "test":
        fixed = json.loads(Path("configs/frozen.json").read_text())
        assert fixed["configuration"] == config
        weights = [fixed["weight"]]
    else:
        weights = [0.25, 0.5, 1.0]
    qs = [q for q in load("data/queries.jsonl") if q["split"] == split]
    t = clock()
    idx = Index()
    times = {"bm25_build": clock() - t, "bm25": 0, "dense": 0, "rerank": 0}
    e5, ce = Model("e5"), Model("ce")
    mat = embeddings(idx, e5)
    temp = Path(f"results/{split}.partial")
    with temp.open("w", encoding="utf8") as f:
        for query in qs:
            q = query["text"]
            t = clock()
            a = idx.bm25(q)
            times["bm25"] += clock() - t
            t = clock()
            sims = mat @ e5.encode(["query: " + q])[0]
            b = {int(i): float(sims[i]) for i in np.argsort(-sims, kind="stable")[:50]}
            times["dense"] += clock() - t
            base = idx.fuse(q, a, b, 0)
            runs = {"BM25": a, "E5": b, "RRF": base}
            for w in weights:
                hybrid = idx.fuse(q, a, b, w)
                assert hybrid.keys() == base.keys()
                if not idx.identifiers(q) or not w:
                    assert list(hybrid.items()) == list(base.items())
                runs["ID" + str(w) if split == "dev" else "ID"] = hybrid
            t = clock()
            candidates = list(base)[:20]
            logits = ce.encode([(q, idx.texts[i]) for i in candidates]).flatten()
            runs["CE"] = ordered(dict(zip(candidates, map(float, logits))))
            times["rerank"] += clock() - t
            for method, ranking in runs.items():
                for rank, (i, score) in enumerate(ranking.items(), 1):
                    print(
                        json.dumps(
                            {
                                "query_id": query["query_id"],
                                "method": method,
                                "doc_id": idx.docs[i]["doc_id"],
                                "rank": rank,
                                "score": score,
                            }
                        ),
                        file=f,
                    )
    temp.replace(f"results/{split}.jsonl")
    meta = {
        "config": config,
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in ["numpy", "onnxruntime", "tokenizers", "beautifulsoup4", "lxml"]
        },
        "n": len(qs),
        "seconds": times,
        "truncated_pairs": ce.cut,
    }
    Path(f"results/{split}_meta.json").write_text(json.dumps(meta, indent=2))
    print(times)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    run(p.parse_args().split)
