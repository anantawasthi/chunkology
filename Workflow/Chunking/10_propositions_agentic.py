"""
10_propositions_agentic.py - Proposition chunking + agentic (LLM-driven) grouping.

Two ideas that are usually taught together:

A) PROPOSITIONS. Ask an LLM to rewrite a passage as a list of atomic, self-contained
   facts. "This is an increase from 10 days in version 3.2" becomes
   "In Kestrel Bay's Leave & Time-Off Policy v4.0, the Earned Leave carry-forward cap
    of 12 days is an increase from 10 days in version 3.2."
   Every fact stands on its own, so every vector means exactly one thing.

B) AGENTIC CHUNKING. An LLM then walks through the propositions one by one and
   decides: "does this fact belong in a chunk I already started, or is it a new topic?"
   Chunks become topics, not stretches of text.

Cost: very high. Step A = 1 LLM call per section. Step B = 1 call per proposition.
Use it for small, high-value corpora, or offline experiments. See the guide.

Runs on YOUR machine (NOT run in the lesson sandbox - no Ollama there):
    python 10_propositions_agentic.py                    # propositions only, helper model
    python 10_propositions_agentic.py --agentic          # + grouping (first 40 propositions)
    python 10_propositions_agentic.py --main --agentic   # use gemma4 12B instead
"""
import json
import sys
from importlib import import_module
from pathlib import Path

from chunk_common import load_policy, LEAVE_POLICY, HELPER_LLM, MAIN_LLM, make_chunks

md = import_module("04_markdown_headers")

OPTIONS = {"temperature": 0, "num_ctx": 8192}

PROPOSITION_SCHEMA = {
    "type": "object",
    "properties": {"propositions": {"type": "array", "items": {"type": "string"}}},
    "required": ["propositions"],
}

PROPOSITION_PROMPT = """Break the passage below into propositions: simple, atomic statements of fact.
Rules:
1. One fact per proposition. Split compound sentences.
2. Each proposition must make sense on its own. Replace pronouns and vague references
   ("this", "it", "the same rule", "Section 5.4") with what they actually refer to.
3. Name the policy ({title}, {doc_id} version {version}) where it helps.
4. Copy numbers, dates and conditions exactly. Add nothing that isn't in the passage.

Section: {section}
Passage:
{passage}"""

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_id": {"type": "integer", "description": "id of an existing chunk, or -1 for a new one"},
        "new_title": {"type": "string", "description": "short topic title, only if chunk_id is -1"},
    },
    "required": ["chunk_id", "new_title"],
}

ROUTE_PROMPT = """You are organising facts from an HR policy into topic chunks.
Existing chunks (id: title):
{chunks}

New fact:
{fact}

If the fact clearly belongs to one existing chunk's topic, return its id.
Otherwise return -1 and a short title (3-8 words) for a new chunk."""


def llm_json(model: str, prompt: str, schema: dict) -> dict:
    import ollama
    resp = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                       format=schema, options=OPTIONS,      # format=<JSON schema> -> structured output
                       think=False)     # thinking models can burn num_ctx and return empty content
    if not resp.message.content:
        raise RuntimeError(f"{model} returned empty content (done_reason={resp.done_reason})")
    return json.loads(resp.message.content)


def extract_propositions(doc, model: str) -> list[dict]:
    texts, paths = md.chunk_markdown(doc.body)
    props = []
    for t, p in zip(texts, paths):
        out = llm_json(model, PROPOSITION_PROMPT.format(
            title=doc.meta["title"], doc_id=doc.meta["doc_id"], version=doc.meta["version"],
            section=p, passage=t), PROPOSITION_SCHEMA)
        for s in out["propositions"]:
            props.append({"text": s.strip(), "section_path": p})
        print(f"  [{len(out['propositions']):>2} propositions] {p}")
    return props


def agentic_group(props: list[dict], model: str) -> list[dict]:
    groups: list[dict] = []          # {"id", "title", "props": [...]}
    for i, prop in enumerate(props, 1):
        listing = "\n".join(f"{g['id']}: {g['title']}" for g in groups) or "(none yet)"
        out = llm_json(model, ROUTE_PROMPT.format(chunks=listing, fact=prop["text"]), ROUTE_SCHEMA)
        target = next((g for g in groups if g["id"] == out["chunk_id"]), None)
        if target is None:           # -1, or the model invented an id that doesn't exist
            target = {"id": len(groups), "title": out["new_title"] or f"Topic {len(groups)}", "props": []}
            groups.append(target)
        target["props"].append(prop)
        print(f"  {i}/{len(props)} -> chunk {target['id']} ({target['title']})")
    return groups


if __name__ == "__main__":
    model = MAIN_LLM if "--main" in sys.argv else HELPER_LLM
    doc = load_policy(LEAVE_POLICY)

    print(f"A) Extracting propositions with {model} ...")
    props = extract_propositions(doc, model)
    prop_chunks = make_chunks([p["text"] for p in props], doc, "proposition",
                              section_paths=[p["section_path"] for p in props])
    print(f"\n{len(prop_chunks)} propositions. Examples:")
    for c in prop_chunks:
        if "carr" in c.text.lower():
            print("  *", c.text)
    Path("propositions.json").write_text(json.dumps([c.to_dict() for c in prop_chunks], indent=2))

    if "--agentic" in sys.argv:
        limit = 40                   # each proposition = one LLM call; start small
        print(f"\nB) Agentic grouping of the first {limit} propositions ...")
        groups = agentic_group(props[:limit], model)
        texts = [f"{g['title']}\n" + "\n".join(f"- {p['text']}" for p in g["props"]) for g in groups]
        paths = [" | ".join(sorted({p["section_path"] for p in g["props"]})) for g in groups]
        agentic_chunks = make_chunks(texts, doc, "agentic", section_paths=paths)
        for c in agentic_chunks:
            print("\n" + "-" * 70 + f"\n{c.text[:400]}")
        Path("agentic_chunks.json").write_text(json.dumps([c.to_dict() for c in agentic_chunks], indent=2))
