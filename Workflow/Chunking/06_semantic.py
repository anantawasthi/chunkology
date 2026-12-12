"""
06_semantic.py - Semantic chunking with embeddings.

The idea: let MEANING decide where to cut. Embed every sentence (with a little
context window around it), measure how different each sentence is from the next
one, and cut where the topic visibly shifts - the big jumps in distance.

    sentence:   s1   s2   s3   s4   s5   s6   s7
    distance:     .1   .1   .5   .1   .2   .6        <- cut after s3 and after s6

Needs Ollama with the embedding model (runs on YOUR machine):
    ollama pull embeddinggemma-2:270m
    python 06_semantic.py                 # real embeddings
    python 06_semantic.py --offline       # word-overlap stand-in, only to test the code path

NOT run in the lesson sandbox with real embeddings (no Ollama there). The --offline mode was.
"""
import numpy as np

from chunk_common import (policy_arg, make_chunks, show, stats, quality_report,
                          split_sentences, embed, offline_flag)


def semantic_chunks(text: str, buffer: int = 1, percentile: float = 90,
                    min_words: int = 40, max_words: int = 300, offline: bool = False) -> list[str]:
    sentences = split_sentences(text)

    # 1. embed each sentence WITH its neighbours: one sentence alone is too noisy
    windows = [" ".join(sentences[max(0, i - buffer): i + buffer + 1]) for i in range(len(sentences))]
    vecs = np.array(embed(windows, offline=offline))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

    # 2. cosine DISTANCE between each sentence and the next
    distances = 1 - np.sum(vecs[:-1] * vecs[1:], axis=1)

    # 3. a "big jump" = above the Nth percentile of this document's own distances
    threshold = np.percentile(distances, percentile)

    # 4. walk the sentences and cut at big jumps, respecting min/max size
    chunks, current = [], [sentences[0]]
    for i, d in enumerate(distances):
        nxt = sentences[i + 1]
        size = len(" ".join(current).split())
        if (d > threshold and size >= min_words) or size + len(nxt.split()) > max_words:
            chunks.append("\n".join(current))
            current = []
        current.append(nxt)
    chunks.append("\n".join(current))
    return chunks, distances, threshold


if __name__ == "__main__":
    doc = policy_arg()
    offline = offline_flag()
    if offline:
        print("[offline mode: fake word-overlap embeddings - boundaries will be poor, this only tests the code]\n")

    texts, distances, threshold = semantic_chunks(doc.body, offline=offline)
    chunks = make_chunks(texts, doc, "semantic")
    print(stats(chunks))
    print(quality_report(chunks, doc))
    print(f"distance threshold (90th percentile): {threshold:.3f}")

    print("\nWhere it decided to cut (first line of every chunk):")
    for c in chunks:
        print("  ", c.text.splitlines()[0][:90])

    show(chunks, find="This is an increase from 10 days", width=600)
