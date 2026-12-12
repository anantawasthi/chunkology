"""
01_fixed_size.py - Fixed-size chunking with overlap (characters, words, tokens).

The idea: cut the text every N units, and let neighbouring chunks share a few
units (the overlap) so a sentence cut at the edge still appears whole somewhere.

Run:
    python 01_fixed_size.py                     # leave policy
    python 01_fixed_size.py posh_policy.md      # any other policy
"""
from chunk_common import policy_arg, make_chunks, stats, approx_tokens, quality_report


def chunk_chars(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Cut every `size` characters. Fast and dumb: happily cuts words in half."""
    assert 0 <= overlap < size
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Cut every `size` words. Never cuts a word, still cuts sentences and tables."""
    assert 0 <= overlap < size
    words = text.split()                 # note: this throws away line breaks (tables suffer)
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def chunk_tokens(text: str, size: int = 256, overlap: int = 50, tokenizer=None) -> list[str]:
    """Cut every `size` TOKENS - the unit models actually count.

    `tokenizer` must have .encode(str) -> list[int] and .decode(list[int]) -> str.
    Options on your machine:
      * tiktoken:      enc = tiktoken.get_encoding("cl100k_base")   (an OpenAI tokenizer, a proxy for Gemma)
      * transformers:  AutoTokenizer.from_pretrained(<the HF repo of your embedding model>)  (exact)
    With no tokenizer we fall back to ~4 characters per token, which is a guess.
    """
    if tokenizer is None:
        return chunk_chars(text, size * 4, overlap * 4)
    ids = tokenizer.encode(text)
    step = size - overlap
    return [tokenizer.decode(ids[i:i + size]) for i in range(0, max(len(ids) - overlap, 1), step)]


def get_tokenizer():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


if __name__ == "__main__":
    doc = policy_arg()
    print(f"Document: {doc.title} ({doc.meta['doc_id']} v{doc.meta['version']}), "
          f"{len(doc.body.split())} words, ~{approx_tokens(doc.body)} tokens\n")

    by_chars = make_chunks(chunk_chars(doc.body), doc, "fixed_chars")
    by_words = make_chunks(chunk_words(doc.body), doc, "fixed_words")
    tok = get_tokenizer()
    by_tokens = make_chunks(chunk_tokens(doc.body, tokenizer=tok), doc, "fixed_tokens")

    print("chars  (1200, overlap 200):", stats(by_chars))
    print("words  (200, overlap 40):  ", stats(by_words))
    print(f"tokens (256, overlap 50):   {stats(by_tokens)}"
          f"  [{'tiktoken' if tok else 'approx 4 chars/token - pip install tiktoken for real counts'}]")

    print("\n--- Problem 1: character chunks start and end mid-word ---")
    for c in by_chars[1:3]:
        print(f"  starts: {c.text[:50]!r}")
        print(f"  ends:   {c.text[-50:]!r}")

    print("\n--- Problem 2: where does the Section 4 table end up? ---")
    for c in by_words:
        if "Earned Leave (EL/PL) |" in c.text or "| Public holidays |" in c.text:
            print(f"  {c.chunk_id}: has header row? {'| Leave type |' in c.text} | "
                  f"has EL row? {'Earned Leave (EL/PL) |' in c.text} | "
                  f"has holidays row? {'| Public holidays |' in c.text}")
    print("  (word chunking also joins the rows onto one line, so the grid is gone)")

    print("\n--- Problem 3: the measured damage, per strategy ---")
    for name, chunks in [("chars", by_chars), ("words", by_words), ("tokens", by_tokens)]:
        print(f"  {name:7s}", quality_report(chunks, doc))
    print("\nSection metadata on a fixed-size chunk:", repr(by_words[0].metadata["section_path"]),
          "(empty - fixed-size knows nothing about structure)")
