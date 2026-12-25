import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(file):
    return [
        json.loads(l) for l in Path(file).read_text(encoding="utf-8-sig").splitlines()
    ]


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def tokens(text):
    for w in re.findall(r"\w+(?:\.\w+)*", text.lower()):
        yield w
        if "." in w or "_" in w:
            yield from filter(None, re.split("[._]", w))


class Index:
    def __init__(self):
        self.docs = sorted(load("data/corpus.jsonl"), key=lambda x: x["doc_id"])
        self.texts = [d["title"] + " " + d["text"] for d in self.docs]
        self.names = defaultdict(set)
        self.tf = []
        self.df = Counter()
        for d, t in zip(self.docs, self.texts):
            for name in d["defined_identifiers"]:
                parts = name.split(".")
                for i in range(len(parts)):
                    self.names[".".join(parts[i:])].add(name)
            counts = Counter(tokens(t))
            self.tf.append(counts)
            self.df.update(counts.keys())
        self.lengths = np.array([c.total() for c in self.tf])
        self.norm = 1.5 * (0.25 + 0.75 * self.lengths / self.lengths.mean())

    def identifiers(self, q):
        out = set()
        for m in re.finditer(
            r"(?<![\w.])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?!\w)", q, re.ASCII
        ):
            w = m.group()
            matches = self.names.get(w, set())
            if w in matches and "." in w:
                out.add(w)
            elif (
                len(matches) == 1
                or re.match(r"\s*[(=]", q[m.end() :])
                or f"\x60{w}\x60" in q
            ):
                out.update(matches)
        return out

    def bm25(self, q):
        scores = np.zeros(len(self.docs))
        for word in tokens(q):
            n = self.df[word]
            if n:
                f = np.array([c[word] for c in self.tf])
                scores += (
                    math.log(1 + (len(f) - n + 0.5) / (n + 0.5))
                    * 2.5
                    * f
                    / (f + self.norm)
                )
        return {
            int(i): float(scores[i])
            for i in np.argsort(-scores, kind="stable")[:50]
            if scores[i] > 0
        }

    def fuse(self, q, a, b, weight):
        names = self.identifiers(q)
        scores = Counter()
        for run in (a, b):
            for r, i in enumerate(run, 1):
                scores[i] += 1 / (60 + r)
        for i in scores:
            if names.intersection(self.docs[i]["defined_identifiers"]):
                scores[i] += weight / 61
        return ordered(scores)


def ordered(s):
    return dict(sorted(s.items(), key=lambda x: (-x[1], x[0])))


class Model:
    def __init__(self, key):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 5
        self.session = ort.InferenceSession(
            f"cache/{key}.onnx", opts, providers=["CPUExecutionProvider"]
        )
        self.tok = Tokenizer.from_file(f"cache/{key}.tokenizer")
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        self.key = key
        self.cut = 0

    def encode(self, items):
        outputs = []
        for start in range(0, len(items), 8):
            batch = self.tok.encode_batch(items[start : start + 8])
            self.cut += sum(bool(x.overflowing) for x in batch)
            mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
            feed = {
                "input_ids": np.array([x.ids for x in batch], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            }
            y = self.session.run(
                None, {x.name: feed[x.name] for x in self.session.get_inputs()}
            )[0]
            if self.key == "e5":
                y = (y * mask[:, :, None].astype("float32")).sum(1)
                y /= np.linalg.norm(y, axis=1, keepdims=True)
            outputs.append(y)
        return np.concatenate(outputs)


def embeddings(idx, e5):
    key = hashlib.sha256(
        (
            "passage: v1-256-title-space-text-sorted"
            + sha("data/corpus.jsonl")
            + sha("cache/e5.onnx")
            + sha("cache/e5.tokenizer")
            + sha("configs/models.json")
        ).encode()
    ).hexdigest()
    f = Path("cache") / (key + ".npy")
    if not f.exists():
        t = time.perf_counter()
        vectors = e5.encode(["passage: " + s for s in idx.texts])
        np.save(f, vectors)
        Path("results/index.json").write_text(
            json.dumps(
                {
                    "seconds": time.perf_counter() - t,
                    "truncated": e5.cut,
                    "bytes": f.stat().st_size,
                    "key": key,
                }
            )
        )
    return np.load(f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    idx = Index()
    run = idx.bm25(args.query)
    if args.hybrid:
        e5 = Model("e5")
        scores = embeddings(idx, e5) @ e5.encode(["query: " + args.query])[0]
        run = idx.fuse(
            args.query,
            run,
            dict.fromkeys(np.argsort(-scores, kind="stable")[:50]),
            json.loads(Path("configs/frozen.json").read_text())["weight"],
        )
    for i in list(run)[:5]:
        d = idx.docs[i]
        print(d["title"], d["url"], d["text"][:150], sep="\n")
