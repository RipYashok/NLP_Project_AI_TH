import hashlib
import json
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

URL = "https://docs.python.org/3.12/archives/python-3.12-docs-html.zip"
PAGES = [
    "asyncio",
    "asyncio-task",
    "asyncio-eventloop",
    "asyncio-queue",
    "asyncio-exceptions",
    "asyncio-runner",
    "asyncio-stream",
    "asyncio-sync",
    "asyncio-subprocess",
    "asyncio-future",
    "pathlib",
    "subprocess",
    "logging",
    "logging.handlers",
    "logging.config",
    "argparse",
    "concurrent.futures",
    "contextlib",
]


def clean(s):
    return " ".join(s.get_text().replace("¶", "").split())


def parse(page, html):
    soup = BeautifulSoup(html, "lxml", from_encoding="utf-8")
    main = soup.select_one("div.body")
    for el in main.select(".headerlink,.toctree-wrapper,.related,.viewcode-link"):
        el.decompose()

    def owner(x):
        return x.find_parent(["section", "dd"])

    for node in main.select("section[id], dl.py > dt[id]"):
        api = node.name == "dt"
        body = node.find_next_sibling("dd") if api else node
        if not body:
            continue
        anchor = node["id"]
        sections = list(reversed(node.find_parents("section"))) + (
            [] if api else [node]
        )
        path = [clean(s.find(re.compile("^h[1-6]$"))) for s in sections]
        title = clean(node) if api else path[-1]
        params = (
            [clean(e).lstrip("*") for e in node.select(".sig-param .n")] if api else []
        )
        ids = [anchor] + [p for p in params if p.isidentifier()] if api else []
        blocks = []
        for el in body.select("p, pre, tr, dt, dd"):
            if el.find_parent("tr") or el.find_parent("pre"):
                continue
            parent = owner(el)
            while (
                parent
                and parent.name == "dd"
                and parent != body
                and "py" not in parent.parent.get("class", [])
            ):
                parent = owner(parent)
            if (
                parent is not body
                or el.name == "dd"
                or (el.name == "dt" and "py" in el.parent.get("class", []))
            ):
                continue
            t = clean(el)
            if t:
                blocks.append(t)
        if not blocks:
            continue
        chunks = [""]
        for b in blocks:
            words = b.split()
            for i in range(0, len(words), 155):
                part = " ".join(words[i : i + 155])
                if chunks[-1] and len((chunks[-1] + " " + part).split()) > 170:
                    chunks.append("")
                chunks[-1] = (chunks[-1] + " " + part).strip()
        key = "library/" + page + ".html#" + anchor
        for i, t in enumerate(chunks, 1):
            yield {
                "doc_id": f"{key}::{i}",
                "url": "https://docs.python.org/3.12/" + key,
                "title": title,
                "heading_path": path,
                "module": page.split("-")[0],
                "defined_identifiers": ids,
                "text": t,
            }


if __name__ == "__main__":
    f = Path(sys.argv[1] if len(sys.argv) > 1 else "cache/docs.zip")
    meta = Path("data/snapshot.json")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    if meta.exists() and sha != json.loads(meta.read_text())["sha256"]:
        sys.exit("Archive changed. Restore pinned copy.")
    with zipfile.ZipFile(f) as z:
        root = z.namelist()[0]
        version = re.search(
            rb"Python (3\.12\.\d+) documentation", z.read(root + "index.html")
        )[1].decode()
        docs = [
            d
            for page in PAGES
            for d in parse(page, z.read(root + "library/" + page + ".html"))
        ]
    assert len({d["doc_id"] for d in docs}) == len(docs)
    info = {
        "url": URL,
        "version": version,
        "sha256": sha,
        "downloaded": str(date.fromtimestamp(f.stat().st_mtime)),
        "pages": PAGES,
        "count": len(docs),
    }
    if not meta.exists():
        meta.write_text(json.dumps(info, indent=2))
    Path("data/corpus.jsonl").write_bytes(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs).encode()
    )
    print(info)
