"""Ingestion pipeline: load -> clean -> chunk -> embed -> persist (Chroma).

Usage:  python -m arag.ingestion.ingest [--rebuild]
"""
import argparse
import json
import re
import shutil

from langchain_core.documents import Document

from arag.config import settings
from arag.text import clean

_ARTICLE = re.compile(r"^## (Article (\d+) — .+)$", re.M)


def load_regulations(path) -> list[Document]:
    """One chunk per article: articles are short, self-contained legal units,
    so article boundaries beat fixed-size splitting (and give clean citation ids)."""
    text = clean(path.read_text(encoding="utf-8"))
    parts = _ARTICLE.split(text)
    docs = []
    # split() yields [preamble, title, number, body, title, number, body, ...]
    for title, number, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        docs.append(Document(
            page_content=f"{title}\n{body.strip()}",
            metadata={"doc_id": f"art-{number}", "title": title, "type": "regulation", "source": path.name},
        ))
    return docs


def load_courses(path) -> list[Document]:
    courses = json.loads(path.read_text(encoding="utf-8"))
    docs = []
    for c in courses:
        prereq = ", ".join(c["prerequisites"]) or "None / لا يوجد"
        extra = f"; at least {c['min_credit_hours']} completed credit hours" if c["min_credit_hours"] else ""
        programs = "all programs" if "ALL" in c["programs"] else ", ".join(c["programs"])
        body = (
            f"Course {c['code']} — {c['name_en']} ({c['name_ar']})\n"
            f"Credits: {c['credits'] or 'N/A'} | Level: {c['level']} | Category: {c['category']} | Programs: {programs}\n"
            f"Prerequisites / المتطلبات السابقة: {prereq}{extra}\n"
            f"{c['description_en']}\n{c['description_ar']}"
        )
        docs.append(Document(
            page_content=clean(body),
            metadata={"doc_id": f"course-{c['code']}", "title": f"{c['code']} {c['name_en']}", "type": "course", "source": path.name},
        ))
    return docs


def load_programs(path) -> list[Document]:
    docs = []
    for p in json.loads(path.read_text(encoding="utf-8")):
        lines = [f"Program {p['code']} — {p['name_en']} ({p['name_ar']})"]
        if p.get("college"):
            lines.append(p["college"])
        if p.get("total_credit_hours"):
            lines.append(f"Graduation: {p['total_credit_hours']} credit hours, minimum CGPA {p.get('min_cgpa')}.")
        if p.get("admission"):
            lines.append(f"Admission: {p['admission']}")
        body = "\n".join(lines + [p["focus_en"], p["focus_ar"]])
        docs.append(Document(
            page_content=clean(body),
            metadata={"doc_id": f"program-{p['code']}", "title": f"{p['name_en']} program", "type": "program", "source": path.name},
        ))
    return docs


def load_all() -> list[Document]:
    d = settings.data_dir
    return load_regulations(d / "regulations.md") + load_courses(d / "courses.json") + load_programs(d / "programs.json")


def build_index(rebuild: bool = False):
    from langchain_chroma import Chroma

    from arag.llm import get_embeddings

    if rebuild and settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)
    docs = load_all()
    store = Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    # ids = doc_id makes re-ingestion idempotent (upsert, no duplicates)
    store.add_documents(docs, ids=[x.metadata["doc_id"] for x in docs])
    return store, docs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true", help="delete the existing index first")
    args = ap.parse_args()
    _, docs = build_index(args.rebuild)
    kinds = {}
    for x in docs:
        kinds[x.metadata["type"]] = kinds.get(x.metadata["type"], 0) + 1
    print(f"Indexed {len(docs)} chunks {kinds} into {settings.chroma_dir}")


if __name__ == "__main__":
    main()
