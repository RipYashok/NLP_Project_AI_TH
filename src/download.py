import hashlib
import json
import subprocess
import sys
from pathlib import Path


def fetch(file, url, sha):
    path = Path("cache") / file
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(
            [
                "curl.exe" if sys.platform == "win32" else "curl",
                "-fL",
                "--retry",
                "3",
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        if hashlib.sha256(temp.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{url} changed, restore pinned copy")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(file)
    print(file, "OK")


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    if "--models" in sys.argv:
        hashes = json.loads(Path("configs/files.json").read_text())
        for key, m in json.loads(Path("configs/models.json").read_text()).items():
            for ext, name in [
                ("onnx", "onnx/model.onnx"),
                ("tokenizer", "tokenizer.json"),
            ]:
                file = key + "." + ext
                fetch(
                    file,
                    f"https://huggingface.co/{m['id']}/resolve/{m['sha']}/{name}",
                    hashes[file],
                )
    else:
        info = json.loads(Path("data/snapshot.json").read_text())
        fetch("docs.zip", info["url"], info["sha256"])
