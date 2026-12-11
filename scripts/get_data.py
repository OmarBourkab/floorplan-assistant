"""Download ResPlan (CC BY 4.0, https://github.com/m-agour/ResPlan) into data/raw.

Pure Python (no git, bash or unzip needed), so it works on Windows, macOS and
Linux:  python scripts/get_data.py
"""
from __future__ import annotations

import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/m-agour/ResPlan/main/"


def download(url: str) -> bytes:
    print(f"downloading {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "floorplan-assistant"})
    with urllib.request.urlopen(req, timeout=300) as r:
        total = int(r.headers.get("Content-Length") or 0)
        buf, done = io.BytesIO(), 0
        while chunk := r.read(1 << 20):
            buf.write(chunk)
            done += len(chunk)
            msg = f"  {done / 1e6:.0f} MB" + (f" / {total / 1e6:.0f} MB" if total else "")
            print("\r" + msg, end="", flush=True)
    print()
    return buf.getvalue()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    pkl = RAW / "ResPlan.pkl"
    if not pkl.exists():
        for src, dst in (("split.json", "split.json"), ("LICENSE", "RESPLAN_LICENSE")):
            (RAW / dst).write_bytes(download(BASE + src))
        inner = zipfile.ZipFile(io.BytesIO(download(BASE + "ResPlan.zip")))
        member = next(n for n in inner.namelist() if n.endswith("ResPlan.pkl"))
        with inner.open(member) as f, open(pkl, "wb") as g:
            shutil.copyfileobj(f, g)
    h = hashlib.sha256(pkl.read_bytes()).hexdigest()
    print(f"{pkl}  sha256={h}")
    # The pickle is loaded with a whitelisting unpickler (fpa/preprocessing/resplan.py).


if __name__ == "__main__":
    sys.exit(main())
