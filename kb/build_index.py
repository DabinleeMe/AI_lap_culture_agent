"""Build the verified-norm vector index from kb/seed/*.md.

Run once before using the agent:  python -m kb.build_index
Parses simple YAML-ish front matter (source / culture / effective_date),
splits each doc into paragraph chunks, and upserts them into the store.
"""
from __future__ import annotations

import re

from config import KB_SEED_DIR
from kb.vectorstore import get_store


def _parse(path):
    text = path.read_text(encoding="utf-8")
    meta = {"source": path.stem, "culture": "", "effective_date": ""}
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    body = text
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = m.group(2)
    return meta, body


def _chunks(body):
    # split on blank lines; merge tiny fragments into the previous chunk
    parts, buf = [], ""
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        if len(buf) + len(para) < 500:
            buf = (buf + "\n\n" + para).strip()
        else:
            if buf:
                parts.append(buf)
            buf = para
    if buf:
        parts.append(buf)
    return parts


def main():
    store = get_store()
    ids, docs, metas = [], [], []
    for path in sorted(KB_SEED_DIR.glob("*.md")):
        meta, body = _parse(path)
        for i, chunk in enumerate(_chunks(body)):
            ids.append(f"{path.stem}-{i}")
            docs.append(chunk)
            metas.append(dict(meta))
    if ids:
        store.add(ids=ids, documents=docs, metadatas=metas)
    print(f"Indexed {len(ids)} chunks from {KB_SEED_DIR}. "
          f"Collection now holds {store.count()} docs.")


if __name__ == "__main__":
    main()
