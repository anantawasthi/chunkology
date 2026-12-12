"""
03_recursive.py - Recursive character splitting (the most common default in RAG).

The idea: try to split on the BIGGEST natural boundary first. If a piece is still
too big, split that piece on the next-smaller boundary, and so on:

    section heading  ->  paragraph  ->  line  ->  sentence  ->  word  ->  character

Small pieces are then packed back together up to `chunk_size`, with overlap.
This is what LangChain's RecursiveCharacterTextSplitter does; here it is in ~60 lines.

Run:
    python 03_recursive.py
    python 03_recursive.py code_of_business_conduct.md
"""
import re
from chunk_common import policy_arg, make_chunks, show, stats, quality_report

# Biggest boundary first. Headings are listed so a chunk prefers to START at a heading.
MARKDOWN_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]


def _split_keep(text: str, sep: str) -> list[str]:
    """Split on `sep` but keep it: headings stay at the START of the next piece,
    everything else (paragraph breaks, full stops, spaces) stays at the END of the previous one."""
    if sep == "":
        return list(text)
    if sep.lstrip("\n").startswith("#"):
        return [p for p in re.split(f"(?={re.escape(sep)})", text) if p]
    parts = text.split(sep)
    return [p + sep for p in parts[:-1]] + [parts[-1]]


def _merge(pieces: list[str], chunk_size: int, overlap: int, length) -> list[str]:
    """Pack small pieces into chunks <= chunk_size, carrying ~`overlap` worth of pieces forward."""
    chunks, window, total = [], [], 0
    for p in pieces:
        n = length(p)
        if window and total + n > chunk_size:
            chunks.append("".join(window).strip())
            # drop pieces from the front until what's left is small enough to be the overlap
            while window and (total > overlap or total + n > chunk_size):
                total -= length(window.pop(0))
        window.append(p)
        total += n
    if window:
        chunks.append("".join(window).strip())
    return [c for c in chunks if c]


def recursive_split(text: str, chunk_size: int = 1000, overlap: int = 150,
                    separators: list[str] = MARKDOWN_SEPARATORS, length=len) -> list[str]:
    # 1. pick the first separator that actually occurs in this text
    sep, finer = separators[-1], []
    for i, s in enumerate(separators):
        if s == "" or s in text:
            sep, finer = s, separators[i + 1:]
            break

    # 2. split; anything still too big gets split again with the finer separators
    result, small = [], []
    for piece in _split_keep(text, sep):
        if length(piece) <= chunk_size:
            small.append(piece)
            continue
        if small:
            result.extend(_merge(small, chunk_size, overlap, length))
            small = []
        result.extend(recursive_split(piece, chunk_size, overlap, finer, length) if finer else [piece])
    if small:
        result.extend(_merge(small, chunk_size, overlap, length))
    return result


def words(s: str) -> int:
    return len(s.split())


if __name__ == "__main__":
    doc = policy_arg()

    by_chars = make_chunks(recursive_split(doc.body, 1000, 150), doc, "recursive_chars")
    by_words = make_chunks(recursive_split(doc.body, 220, 30, length=words), doc, "recursive_words")

    print("recursive, 1000 chars / 150 overlap:", stats(by_chars))
    print("   ", quality_report(by_chars, doc))
    print("recursive, 220 words / 30 overlap:  ", stats(by_words))
    print("   ", quality_report(by_words, doc))

    print("\nHow chunks START (most begin at a heading now):")
    for c in by_chars:
        print("  ", repr(c.text[:60]))

    print("\nThe Section 4 table:")
    show(by_chars, find="| Earned Leave (EL/PL)", width=600)
