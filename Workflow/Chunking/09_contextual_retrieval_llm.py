"""
09_contextual_retrieval_llm.py - LLM-generated chunk context ("contextual retrieval").

Lesson 08 glued on a header built from metadata. That fixes "which document, which
section". It can't fix chunks whose meaning depends on text ELSEWHERE in the document:
    "The same rule applies to SL taken just before or after a public holiday..."
    -> which rule?

Here a small LLM reads the WHOLE document plus ONE chunk, and writes 1-2 sentences
that situate the chunk. We prepend that to the chunk before embedding (and before
BM25 indexing, later). Anthropic published this pattern as "Contextual Retrieval".

Cost: one LLM call per chunk, each one carrying the whole document. Do it ONCE at
ingestion time and cache the result; never at query time.

Runs on YOUR machine (NOT run in the lesson sandbox - no Ollama there):
    ollama pull nemotron-3.5-bolt:e4b
    python 09_contextual_retrieval_llm.py                 # helper model (fast)
    python 09_contextual_retrieval_llm.py --main          # gemma4 12B (slower, often better)
Results are cached in contextual_cache.json, so a re-run is instant.
"""
import hashlib
import json
import sys
import time
from importlib import import_module
from pathlib import Path

from chunk_common import load_policy, LEAVE_POLICY, HELPER_LLM, MAIN_LLM, make_chunks

md = import_module("04_markdown_headers")
hdr = import_module("08_contextual_headers")

CACHE = Path(__file__).with_name("contextual_cache.json")

# Document FIRST, chunk LAST. Requests that share the same opening text can reuse
# the model's work on that prefix, so keep the document part byte-identical.
PROMPT = """<document>
{document}
</document>

Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>

Write 1-2 short sentences that situate this chunk within the document, to improve search retrieval.
Name the policy and the topic, and resolve anything the chunk refers to but doesn't say
(for example what "this", "the same rule" or "Section 5.4" means).
Use only facts from the document. Answer with the context sentences only, nothing else."""


def _load_cache() -> dict:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def situate(document: str, chunk: str, model: str, cache: dict) -> str:
    import ollama
    key = hashlib.sha256(f"{model}\n{document}\n{chunk}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(document=document, chunk=chunk)}],
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 120},  # set num_ctx explicitly!
        keep_alive="10m",
    )
    text = resp.message.content.strip()
    # some models think out loud first; keep only what follows a closing think tag
    text = text.split("</think>")[-1].strip()
    cache[key] = text
    return text


def contextualize(doc, model: str = HELPER_LLM):
    texts, paths = md.chunk_markdown(doc.body)
    cache = _load_cache()
    contexts = []
    for i, t in enumerate(texts, 1):
        t0 = time.time()
        contexts.append(situate(doc.body, t, model, cache))
        print(f"  chunk {i}/{len(texts)} done in {time.time() - t0:.1f}s")
        CACHE.write_text(json.dumps(cache, indent=1))          # save as we go
    embed_texts = [f"{hdr.context_header(doc.meta, p)}\nContext: {c}\n\n{t}"
                   for t, p, c in zip(texts, paths, contexts)]
    return make_chunks(texts, doc, "contextual_llm", section_paths=paths, embed_texts=embed_texts,
                       extra=[{"llm_context": c, "context_model": model} for c in contexts])


if __name__ == "__main__":
    model = MAIN_LLM if "--main" in sys.argv else HELPER_LLM
    doc = load_policy(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else LEAVE_POLICY)
    print(f"Contextualizing {doc.meta['source_file']} with {model} ...")
    chunks = contextualize(doc, model)

    for c in chunks:
        if "6.1 Sick Leave" in c.metadata["section_path"] or "5.3" in c.metadata["section_path"]:
            print("\n" + "=" * 80)
            print(c.embed_text[:700])
    Path("contextual_chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], indent=2))
    print("\nSaved all chunks to contextual_chunks.json")
