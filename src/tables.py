import csv
import json
from pathlib import Path

from evaluate import read
from retrieve import load

with open("results/summary.csv", encoding="utf8") as summary_file:
    rows = list(csv.DictReader(summary_file))


def row(split, method, typ="all"):
    return next(
        r for r in rows if (r["split"], r["method"], r["type"]) == (split, method, typ)
    )


def fmt(r, key="ndcg"):
    return f"{float(r[key]):.4f}"


def table(name, head, body):
    content = [r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + r"@{}}\toprule"]
    for i, items in enumerate([head] + body):
        content.append(" & ".join(items) + r" \\")
        if not i:
            content.append(r"\midrule")
    content.append(r"\bottomrule\end{tabular}")
    Path(f"report/{name}.tex").write_bytes("\n".join(content).encode())


names = {"BM25": "BM25", "E5": "E5", "RRF": "RRF", "ID": "RRF + ID", "CE": "RRF + CE"}
overall = []
groups = []
for m, label in names.items():
    d = "ID0.25" if m == "ID" else m
    test = row("test", m)
    overall.append(
        [
            label,
            fmt(row("dev", d, "pilot")),
            fmt(row("dev", d)),
            *[fmt(test, k) for k in ("ndcg", "mrr", "recall")],
            f"{100 * float(test['judged']):.1f}",
        ]
    )
    groups.append(
        [label, *[fmt(row("test", m, t)) for t in ("natural", "api", "error")]]
    )
table(
    "overall", ["Метод", "Пилот", "Dev", "Test", "MRR", "Recall", r"Метки, \%"], overall
)
table(
    "groups",
    [
        "Метод",
        *[
            name + " (" + row("test", "RRF", t)["n"] + ")"
            for t, name in zip(("natural", "api", "error"), ("Вопрос", "API", "Ошибка"))
        ],
    ],
    groups,
)
table(
    "review",
    ["Метод", "Смешанные", "Автор", "MRR", "Recall"],
    [
        [
            label,
            fmt(row("test", m, "reviewed_mixed")),
            *[fmt(row("test", m, "human_only"), k) for k in ("ndcg", "mrr", "recall")],
        ]
        for m, label in names.items()
    ],
)
stats = json.loads(Path("results/bootstrap.json").read_text())
timing = json.loads(Path("results/test_meta.json").read_text())
labels = read("data/qrels.tsv")
values = {
    "Base": fmt(row("test", "RRF")),
    "Hybrid": fmt(row("test", "ID")),
    "Best": fmt(row("test", "CE")),
    "ChangeValue": f"{stats['delta']:+.5f}",
    "Low": f"{stats['ci'][0]:.4f}",
    "High": f"{stats['ci'][1]:.4f}",
    "Seconds": f"{timing['seconds']['rerank'] / timing['n']:.2f}",
    "Pairs": str(len(labels)),
    "Pool": str(len(read("data/pool.tsv"))),
    "Grid": ", ".join(fmt(row("dev", m)) for m in ["RRF", "ID0.25", "ID0.5", "ID1.0"]),
}
Path("report/numbers.tex").write_bytes(
    "\n".join(
        "\\newcommand{\\" + k + "}{" + v + "}" for k, v in values.items()
    ).encode()
)

docs = {d["doc_id"]: d for d in load("data/corpus.jsonl")}
queries = {q["query_id"]: q["text"] for q in load("data/queries.jsonl")}
examples = [
    "# Выдача по пилотным запросам",
    "",
    "Черновая разметка ИИ. В каждой группе показаны первые три результата.",
]
for q in ["dev01", "dev02", "dev03", "dev05", "dev14"]:
    examples.append("\n## " + queries[q])
    for m, label in names.items():
        examples.append("\n**" + label + "**\n")
        if m == "BM25" and q in ("dev01", "dev05"):
            examples.append("Нет совпадений.")
        for r in load("results/dev.jsonl"):
            if (
                r["query_id"] == q
                and r["method"] == ("ID0.25" if m == "ID" else m)
                and r["rank"] <= 3
            ):
                d = docs[r["doc_id"]]
                examples.append(
                    f"{r['rank']}. [{d['title']}]({d['url']}), часть {d['doc_id'].split('::')[1]}. {d['text'][:145]}…"
                )
Path("results/examples.md").write_bytes("\n".join(examples).encode())
