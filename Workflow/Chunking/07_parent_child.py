"""
07_parent_child.py - Parent-child ("small-to-big") chunking.

The tension every chunker fights:
  * SMALL chunks match questions precisely (one idea per vector),
  * BIG chunks give the LLM enough context to answer correctly.
Parent-child stops choosing. Make both:
  * PARENTS = whole sections (from 04). Stored as plain text, never embedded.
  * CHILDREN = 2-3 sentence pieces inside each parent. These are embedded.
Search the children, then hand the LLM their PARENTS.

Run on your machine (Ollama + Qdrant on localhost:6333):
    python 07_parent_child.py
    python 07_parent_child.py --memory      # Qdrant in-memory, still real embeddings
    python 07_parent_child.py --offline     # fake embeddings + in-memory Qdrant (tests code only)

pip install qdrant-client ollama numpy
Uses a separate collection, "chunking_parent_child", so it never touches "rag101".
"""
import json
import sys
import uuid
from importlib import import_module

from chunk_common import (load_policy, LEAVE_POLICY, make_chunks, embed, offline_flag, QDRANT_URL)

md = import_module("04_markdown_headers")
sent = import_module("02_sentence")

COLLECTION = "chunking_parent_child"


def build_parent_child(doc, parent_max_words: int = 350, child_max_words: int = 60):
    texts, paths = md.chunk_markdown(doc.body, max_words=parent_max_words)
    parents = make_chunks(texts, doc, "parent", section_paths=paths)

    children = []
    for p in parents:
        # children: small sentence packs INSIDE one parent, no overlap needed
        pieces = sent.chunk_sentences(p.text, max_words=child_max_words, overlap_sentences=0)
        pieces = [x for x in pieces if not x.startswith("#") or len(x.split()) > 6]   # drop bare headings
        for c in make_chunks(pieces, doc, "child",
                             section_paths=[p.metadata["section_path"]] * len(pieces),
                             extra=[{"parent_id": p.chunk_id}] * len(pieces)):
            c.chunk_id = f"{p.chunk_id}::child{c.metadata['chunk_index']:02d}"
            # A 2-sentence child like "It must be uploaded within 3 days" means nothing alone.
            # Embed it with a short header naming its document and section (lesson 08).
            c.embed_text = f"{doc.title} > {p.metadata['section_path']}\n{c.text}"
            children.append(c)
    return parents, children


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))   # Qdrant ids must be int or UUID


def index_children(client, children, offline: bool):
    from qdrant_client.models import Distance, PointStruct, VectorParams
    vectors = embed([c.embed_text for c in children], offline=offline)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
    client.upsert(COLLECTION, points=[
        PointStruct(id=point_id(c.chunk_id), vector=v, payload={"text": c.text, "chunk_id": c.chunk_id, **c.metadata})
        for c, v in zip(children, vectors)
    ])


def search(client, parents_by_id: dict, question: str, offline: bool, k_children: int = 8, k_parents: int = 2):
    qv = embed([question], offline=offline)[0]
    hits = client.query_points(COLLECTION, query=qv, limit=k_children, with_payload=True).points
    seen, result = set(), []
    for h in hits:                                   # keep the best-ranked parents, no duplicates
        pid = h.payload["parent_id"]
        if pid not in seen:
            seen.add(pid)
            result.append((h, parents_by_id[pid]))
        if len(result) == k_parents:
            break
    return result


if __name__ == "__main__":
    from qdrant_client import QdrantClient

    offline = offline_flag()
    in_memory = offline or "--memory" in sys.argv
    client = QdrantClient(":memory:") if in_memory else QdrantClient(url=QDRANT_URL)

    doc = load_policy(LEAVE_POLICY)
    parents, children = build_parent_child(doc)
    parents_by_id = {p.chunk_id: p for p in parents}     # in production: a JSON file, SQLite, or Qdrant payload
    print(f"{len(parents)} parents (avg {sum(p.metadata['word_count'] for p in parents) / len(parents):.0f} words), "
          f"{len(children)} children (avg {sum(c.metadata['word_count'] for c in children) / len(children):.0f} words)")

    index_children(client, children, offline)
    question = "How many days of earned leave can I carry forward, and until when?"
    print(f"\nQ: {question}{'   [offline fake embeddings]' if offline else ''}\n")
    for hit, parent in search(client, parents_by_id, question, offline):
        print(f"child hit  (score {hit.score:.3f}): {hit.payload['text'][:110]!r}")
        print(f"parent sent to the LLM: [{parent.metadata['section_path']}] {parent.metadata['word_count']} words")
        print("   " + parent.text[:300].replace("\n", "\n   ") + " ...\n")

    # handy for inspection
    with open("parent_child_preview.json", "w") as f:
        json.dump({"parents": [p.to_dict() for p in parents[:2]], "children": [c.to_dict() for c in children[:4]]}, f, indent=2)
