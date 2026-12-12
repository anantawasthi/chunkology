"""
02_sentence.py - Sentence-based chunking.

The idea: never cut inside a sentence. Split the text into sentences, then pack
whole sentences into a chunk until it reaches a size limit. Overlap is counted in
SENTENCES, so the last sentence(s) of one chunk start the next one.

Run:
    python 02_sentence.py
    python 02_sentence.py posh_policy.md
"""
from chunk_common import policy_arg, make_chunks, show, stats, split_sentences, quality_report


def chunk_sentences(text: str, max_words: int = 180, overlap_sentences: int = 1) -> list[str]:
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for s in sentences:
        n = len(s.split())
        if current and current_words + n > max_words:
            chunks.append(_join(current))
            # start the next chunk with the last few sentences (the overlap)
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(x.split()) for x in current)
        current.append(s)
        current_words += n
        # one giant "sentence" (a long table row, say) still becomes its own chunk
    if current:
        chunks.append(_join(current))
    return chunks


def _join(sentences: list[str]) -> str:
    # keep structural lines (headings, table rows, bullets) on their own lines
    out = []
    for s in sentences:
        if s.startswith(("#", "|", "- ", "* ", ">")):
            out.append("\n" + s + "\n")
        else:
            out.append(s + " ")
    return "".join(out).replace("\n\n", "\n").strip()


if __name__ == "__main__":
    doc = policy_arg()
    chunks = make_chunks(chunk_sentences(doc.body), doc, "sentence")
    print(stats(chunks))
    print(quality_report(chunks, doc))

    print("\nThe 'This is an increase from 10 days' sentence now travels with the sentence it depends on:")
    show(chunks, find="This is an increase from 10 days", width=700)

    print("\nWhat the splitter produced around Section 5.3 (one line = one sentence):")
    sents = split_sentences(doc.body)
    i = next(k for k, s in enumerate(sents) if s.startswith("### 5.3"))
    for s in sents[i:i + 5]:
        print("  >", s)
