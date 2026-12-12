"""
08_contextual_headers.py - Contextual chunk headers (no LLM needed).

The problem: a chunk like
    "Up to 12 days of unused EL may be carried into the next leave year..."
doesn't say WHICH company, WHICH policy, WHICH version. Two policies (v3.2 and v4.0)
have near-identical sentences with different numbers. Their vectors look alike.

The fix: before embedding, glue a short header onto every chunk, built from the
metadata you already have:

    Document: Leave & Time-Off Policy (HR-POL-004, v4.0, current, effective 1 April 2027)
    Section: 5. Earned Leave (EL / PL) > 5.3 Carry forward

    Up to 12 days of unused EL may be carried ...

Two fields on every chunk:
  * embed_text = header + text   -> goes to the embedding model
  * text       = the chunk alone -> goes to the LLM (the header can go in the citation)

Run:
    python 08_contextual_headers.py
"""
from importlib import import_module

from chunk_common import load_policy, make_chunks, show, quality_report

md = import_module("04_markdown_headers")


def context_header(meta: dict, section_path: str) -> str:
    status = meta["status"]
    if status == "superseded":
        status = "SUPERSEDED - not current"
    return (f"Document: {meta['title']} ({meta['doc_id']}, v{meta['version']}, {status}, "
            f"effective {meta['effective_date']})\n"
            f"Section: {section_path}")


def chunk_with_headers(doc, max_words: int = 350):
    texts, paths = md.chunk_markdown(doc.body, max_words=max_words)
    embed_texts = [f"{context_header(doc.meta, p)}\n\n{t}" for t, p in zip(texts, paths)]
    return make_chunks(texts, doc, "markdown+header", section_paths=paths, embed_texts=embed_texts)


if __name__ == "__main__":
    new = chunk_with_headers(load_policy("leave_time_off_policy.md"))
    old = chunk_with_headers(load_policy("leave_policy_v3.2_SUPERSEDED.md"))
    print(quality_report(new, load_policy("leave_time_off_policy.md")))

    print("\nSame topic, two versions. Without headers the bodies are easy to confuse;")
    print("with headers, the version and status sit right inside what gets embedded:\n")
    show(new, find="Up to 12 days of unused EL", width=420)
    show(old, find="carry forward up to 10 days", width=420)

    print("\nHeader overhead:",
          f"{sum(len(c.embed_text.split()) - len(c.text.split()) for c in new) / len(new):.0f} extra words per chunk")
