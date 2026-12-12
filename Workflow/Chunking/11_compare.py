"""
11_compare.py - Run every non-LLM strategy over ALL 32 policies and compare.

Prints one row per strategy with the failure counts from chunk_common.quality_report,
summed across the corpus. Use it after you change a parameter, to see what it did.

Run:
    python 11_compare.py
    python 11_compare.py --semantic      # also semantic chunking (needs Ollama; slow-ish)
"""
import sys
from importlib import import_module

from chunk_common import iter_policies, make_chunks, quality_report, offline_flag

fixed = import_module("01_fixed_size")
sentence = import_module("02_sentence")
recursive = import_module("03_recursive")
md = import_module("04_markdown_headers")
table = import_module("05_table_aware")
headers = import_module("08_contextual_headers")
semantic = import_module("06_semantic")

words = lambda s: len(s.split())


def recommended(doc):
    """The recommended recipe for this corpus: markdown sections + table rows + context headers."""
    texts, paths = md.chunk_markdown(doc.body)
    t_texts, t_paths, t_extra = table.chunk_with_tables(doc.body, doc.title)
    rows = [(t, p) for t, p, e in zip(t_texts, t_paths, t_extra) if e["chunk_type"] == "table_row"]
    all_texts = texts + [t for t, _ in rows]
    all_paths = paths + [p for _, p in rows]
    embed_texts = [f"{headers.context_header(doc.meta, p)}\n\n{t}" for t, p in zip(all_texts, all_paths)]
    return make_chunks(all_texts, doc, "recommended", section_paths=all_paths, embed_texts=embed_texts)


def _md_chunks(d):
    t, p = md.chunk_markdown(d.body)
    return make_chunks(t, d, "x", section_paths=p)


STRATEGIES = {
    "01 fixed chars 1200/200": lambda d: make_chunks(fixed.chunk_chars(d.body), d, "x"),
    "01 fixed words 200/40": lambda d: make_chunks(fixed.chunk_words(d.body), d, "x"),
    "02 sentence 180w": lambda d: make_chunks(sentence.chunk_sentences(d.body), d, "x"),
    "03 recursive 1000c/150": lambda d: make_chunks(recursive.recursive_split(d.body, 1000, 150), d, "x"),
    "04 markdown sections": lambda d: _md_chunks(d),
    "08 markdown + headers": lambda d: headers.chunk_with_headers(d),
    "** recommended recipe": recommended,
}



if "--semantic" in sys.argv:
    STRATEGIES["06 semantic p90"] = lambda d: make_chunks(
        semantic.semantic_chunks(d.body, offline=offline_flag())[0], d, "x")


if __name__ == "__main__":
    docs = list(iter_policies())
    print(f"{len(docs)} policies, {sum(words(d.body) for d in docs):,} words total\n")
    head = f"{'strategy':26s} {'chunks':>6s} {'avg w':>6s} {'max w':>6s} {'mid-sent':>8s} {'orphan':>6s} {'tables broken':>13s} {'no section':>10s}"
    print(head); print("-" * len(head))
    for name, fn in STRATEGIES.items():
        n = mid = orphan = tb = tt = nosec = 0
        sizes = []
        for d in docs:
            chunks = fn(d)
            q = quality_report(chunks, d)
            n += q["chunks"]; mid += q["mid_sentence_starts"]; orphan += q["orphan_starts"]
            nosec += q["no_section_context"]
            b, t = map(int, q["tables_broken"].split("/")); tb += b; tt += t
            sizes += [c.metadata["word_count"] for c in chunks]
        print(f"{name:26s} {n:6d} {sum(sizes) / len(sizes):6.0f} {max(sizes):6d} {mid:8d} {orphan:6d} "
              f"{f'{tb}/{tt}':>13s} {nosec:10d}")
    print("\nmid-sent = chunk starts mid-sentence | orphan = starts with This/It/They...")
    print("no section = chunk doesn't know its heading | recommended = 04 + 05 rows + 08 headers")
