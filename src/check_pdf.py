import csv
from pathlib import Path

import pymupdf

with open("results/summary.csv", encoding="utf8") as f:
    rows = {(r["split"], r["method"], r["type"]): r for r in csv.DictReader(f)}

with pymupdf.open("report/final_report.pdf") as doc:
    text = "\n".join(p.get_text() for p in doc)
    assert "Марченков Яков Дмитриевич" in text
    assert "�" not in text and "[?]" not in text
    assert any(
        "github.com/RipYashok/NLP_Project_AI_TH" in link.get("uri", "")
        for link in doc[0].get_links()
    )
    tokens = text.split()
    for method in ["BM25", "E5", "RRF", "ID", "CE"]:
        dev = "ID0.25" if method == "ID" else method
        test = rows["test", method, "all"]
        values = [rows["dev", dev, t]["ndcg"] for t in ["pilot", "all"]] + [
            test[k] for k in ["ndcg", "mrr", "recall"]
        ]
        overall = [f"{float(v):.4f}" for v in values] + [
            f"{100 * float(test['judged']):.1f}"
        ]
        groups = [
            format(float(rows["test", method, t]["ndcg"]), ".4f")
            for t in ["natural", "api", "error"]
        ]
        review = [
            format(float(rows["test", method, t][k]), ".4f")
            for t, k in [
                ("reviewed_mixed", "ndcg"),
                ("human_only", "ndcg"),
                ("human_only", "mrr"),
                ("human_only", "recall"),
            ]
        ]
        for table in (overall, groups, review):
            assert any(
                tokens[i : i + len(table)] == table for i in range(len(tokens))
            ), table
    print(len(doc), "pages, 15 rows verified")
log = Path("report/main.log")
if log.exists():
    for message in ["undefined", "Overfull", "Missing character"]:
        assert message not in log.read_text(encoding="utf8", errors="replace")
