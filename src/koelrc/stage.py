"""阶段文件：每轨每阶段一个不可变 JSON，文件头带 inputs_hash，命中缓存就跳过（参见 docs/ARCHITECTURE.md）。"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os


def file_fingerprint(path: str) -> str:
    """大文件只哈希大小 + 头尾各 1 MB，足够区分不同音频。"""
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read())
    return h.hexdigest()[:16]


def inputs_hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fresh(path: str, ih: str) -> dict | None:
    d = load(path)
    return d if d and d.get("inputs_hash") == ih else None


def write(path: str, stage: str, ih: str, body: dict, **header) -> dict:
    doc = {"schema": 1, "stage": stage, "inputs_hash": ih,
           "created_at": dt.datetime.now().isoformat(timespec="seconds"), **header, **body}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return doc
