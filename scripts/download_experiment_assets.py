"""Download public experiment inputs; does not execute downloaded code.

Adult: UCI, CC BY 4.0, doi:10.24432/C5XW20.
Qwen2.5-0.5B-Instruct: Qwen, Apache 2.0; pinned public revision.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"Using existing {path}", flush=True)
    else:
        partial = path.with_suffix(path.suffix + ".partial")
        print(f"Downloading {path}", flush=True)
        with urlopen(url, timeout=120) as source, partial.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        partial.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"url": url, "path": path.as_posix(), "bytes": path.stat().st_size, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Also download ~1GB of public model weights")
    args = parser.parse_args()
    records = []
    for name in ("adult.data", "adult.test", "adult.names"):
        records.append(download("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/" + name,
                                Path("data/raw") / name))
    if args.model:
        for name in ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
                     "tokenizer.json", "tokenizer_config.json", "vocab.json", "LICENSE"):
            records.append(download(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                                    Path("tmp/qwen-model") / name))
    out = Path("results/parts78_provenance.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "model_revision": REVISION,
                               "assets": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
