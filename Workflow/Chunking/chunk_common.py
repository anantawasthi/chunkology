"""
chunk_common.py - shared helpers for the chunking lessons.

Every script in this folder imports from here, so the metadata on every chunk
looks the same no matter which chunking strategy produced it. Later lessons
(Qdrant filtering, access control, version filtering) rely on that.

Nothing in here needs Ollama or Qdrant. Pure Python + the standard library.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Where the policies live. Change this (or set POLICY_DIR) on your machine.
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DEFAULT_POLICY_DIR = HERE.parent.parent / "PolicyDocuments"   # lessons/chunking/ -> ../../policies
POLICY_DIR = Path(os.environ.get("POLICY_DIR", DEFAULT_POLICY_DIR))

LEAVE_POLICY = "leave_time_off_policy.md"


# ---------------------------------------------------------------------------
# 1. Loading a policy file and pulling out its header metadata
# ---------------------------------------------------------------------------
# Each policy starts like this:
#   # Kestrel Bay Technologies Pvt. Ltd.
#   # Leave & Time-Off Policy
#   **Document ID:** HR-POL-004
#   **Classification:** Internal (all employees)
#   ...
#   ---
# We read those "**Key:** value" lines into a dict, and return the rest as the body.

HEADER_FIELD = re.compile(r"^\*\*(?P<key>[A-Za-z ]+):\*\*\s*(?P<value>.+)$")


@dataclass
class PolicyDoc:
    path: Path
    title: str
    meta: dict          # normalised document-level metadata (goes on every chunk)
    body: str           # the markdown after the header block


def load_policy(path: str | Path) -> PolicyDoc:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = POLICY_DIR / path
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    title = ""
    fields: dict[str, str] = {}
    body_start = 0
    for i, line in enumerate(lines):
        if line.startswith("# ") and "Kestrel Bay Technologies" not in line:
            title = line[2:].strip()
        m = HEADER_FIELD.match(line.strip())
        if m:
            fields[m["key"].strip().lower()] = m["value"].strip()
        if line.strip() == "---" and fields:      # first rule after the header = end of header
            body_start = i + 1
            break

    body = "\n".join(lines[body_start:]).strip()
    # Horizontal rules ("---") between sections are visual noise for retrieval.
    body = re.sub(r"^\s*---\s*$\n?", "", body, flags=re.M)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    status_raw = fields.get("status", "Current")
    meta = {
        "source_file": path.name,
        "doc_id": fields.get("document id", "UNKNOWN"),
        "title": title,
        "version": fields.get("version", ""),
        "effective_date": fields.get("effective date", ""),
        "classification": fields.get("classification", "Internal (all employees)"),
        "status": "superseded" if "SUPERSEDED" in status_raw.upper() else "current",
        # Who may see this chunk. Default = everyone; the restricted file names its group.
        "access_group": fields.get("access group", "all-employees"),
    }
    return PolicyDoc(path=path, title=title, meta=meta, body=body)


def iter_policies(folder: str | Path = POLICY_DIR):
    """Yield every policy in the folder (skips README.md)."""
    for p in sorted(Path(folder).glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        yield load_policy(p)


# ---------------------------------------------------------------------------
# 2. The Chunk record - same shape for every strategy
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    text: str                 # what you SHOW the LLM / the user
    embed_text: str           # what you EMBED (may include an extra context header)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def make_chunks(texts: list[str], doc: PolicyDoc, strategy: str,
                section_paths: list[str] | None = None,
                embed_texts: list[str] | None = None,
                extra: list[dict] | None = None) -> list[Chunk]:
    """Wrap plain strings into Chunk objects with full metadata."""
    out = []
    for i, t in enumerate(texts):
        md = dict(doc.meta)
        md.update({
            "strategy": strategy,
            "chunk_index": i,
            "section_path": (section_paths[i] if section_paths else ""),
            "word_count": len(t.split()),
            "char_count": len(t),
        })
        if extra:
            md.update(extra[i])
        out.append(Chunk(
            chunk_id=f"{doc.meta['doc_id']}::v{doc.meta['version']}::{strategy}::{i:04d}",
            text=t,
            embed_text=(embed_texts[i] if embed_texts else t),
            metadata=md,
        ))
    return out


# ---------------------------------------------------------------------------
# 3. Small text utilities used by several strategies
# ---------------------------------------------------------------------------
# Abbreviations that end in a dot but do NOT end a sentence.
_ABBREV = ["Pvt.", "Ltd.", "e.g.", "i.e.", "etc.", "No.", "Mr.", "Ms.", "Dr.", "vs.", "Rs.", "approx.", "Inc.", "Co."]


def split_sentences(text: str) -> list[str]:
    """A simple, dependency-free sentence splitter.

    Good enough for clean policy prose. For messy text use a real library
    (pysbd, spaCy, or nltk's punkt) - see the guide.
    Markdown table rows, list items and headings are kept as their own "sentences".
    """
    protected = text
    for i, a in enumerate(_ABBREV):
        protected = protected.replace(a, a.replace(".", f"<DOT{i}>"))
    # protect decimals like 1.67 and section numbers like 5.4
    protected = re.sub(r"(\d)\.(\d)", r"\1<DEC>\2", protected)

    sentences: list[str] = []
    for block in re.split(r"\n\s*\n", protected):         # paragraphs first
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        # Structural lines (tables, bullets, headings) stay one-per-line.
        if any(l.lstrip().startswith(("|", "- ", "* ", "#", ">")) for l in lines):
            sentences.extend(l.strip() for l in lines if l.strip())
            continue
        para = " ".join(l.strip() for l in lines)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(*])", para)
        sentences.extend(p.strip() for p in parts if p.strip())

    def restore(s: str) -> str:
        s = s.replace("<DEC>", ".")
        for i, a in enumerate(_ABBREV):
            s = s.replace(a.replace(".", f"<DOT{i}>"), a)
        return s

    return [restore(s) for s in sentences]


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English).

    Real tokenizers differ by model. Use this only for sizing, not billing.
    If `tiktoken` is installed, count_tokens() below uses it as a closer proxy.
    """
    return max(1, len(text) // 4)


def count_tokens(text: str) -> int:
    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return approx_tokens(text)


# ---------------------------------------------------------------------------
# 4. Pretty printing so you can SEE what each strategy did
# ---------------------------------------------------------------------------
def show(chunks: list[Chunk], limit: int = 3, width: int = 400, find: str | None = None) -> None:
    """Print a few chunks. If `find` is given, print the chunk(s) containing that text instead."""
    picked = [c for c in chunks if find and find in c.text] if find else chunks[:limit]
    for c in picked:
        m = c.metadata
        print("=" * 80)
        print(f"{c.chunk_id}  | {m['word_count']} words | section: {m['section_path'] or '-'}")
        print("-" * 80)
        body = c.embed_text if c.embed_text != c.text else c.text
        print(body[:width] + (" ..." if len(body) > width else ""))
    print("=" * 80)


def stats(chunks: list[Chunk]) -> str:
    if not chunks:
        return "0 chunks"
    wc = [c.metadata["word_count"] for c in chunks]
    return (f"{len(chunks)} chunks | words per chunk: min {min(wc)}, "
            f"avg {sum(wc) / len(wc):.0f}, max {max(wc)}")


def policy_arg(default: str = LEAVE_POLICY) -> PolicyDoc:
    """Let every script take an optional file name: python 01_fixed_size.py posh_policy.md"""
    name = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else default
    return load_policy(name)


# ---------------------------------------------------------------------------
# 5. Quick quality checks - the three problems from naive chunking, measured
# ---------------------------------------------------------------------------
_PRONOUN_START = re.compile(r"^(This|That|These|Those|It|They|In this case|Previously|Otherwise)\b")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_tables(markdown: str) -> list[str]:
    """Return every markdown table (consecutive lines starting with '|')."""
    tables, cur = [], []
    for line in markdown.splitlines():
        if line.lstrip().startswith("|"):
            cur.append(line)
        elif cur:
            tables.append("\n".join(cur)); cur = []
    if cur:
        tables.append("\n".join(cur))
    return tables


def quality_report(chunks: list[Chunk], doc: PolicyDoc) -> dict:
    """Count the classic chunking failures.

    mid_sentence_starts : chunk begins in the middle of a word/sentence
    orphan_starts       : chunk begins with 'This/It/They...' - meaning lives in the previous chunk
    tables_broken       : tables not found whole inside at least one chunk
    no_section_context  : chunk does not start with its heading, and has no section_path
                          metadata or context header - it doesn't know where it lives
    """
    mid = orphan = nosec = 0
    for c in chunks:
        body = c.text.lstrip("# >*-|").lstrip()
        if body[:1].islower() or body[:1] in ",.;:)":
            mid += 1
        if _PRONOUN_START.match(body):
            orphan += 1
        if (not c.metadata.get("section_path") and not c.text.lstrip().startswith("#")
                and "Section:" not in c.embed_text):
            nosec += 1
    tables = find_tables(doc.body)
    joined = [_norm(c.text) for c in chunks]
    broken = sum(1 for t in tables if not any(_norm(t) in j for j in joined))
    return {"chunks": len(chunks), "mid_sentence_starts": mid, "orphan_starts": orphan,
            "tables_broken": f"{broken}/{len(tables)}", "no_section_context": nosec}


# ---------------------------------------------------------------------------
# 6. Models + an embedding helper (used by the semantic / parent-child / LLM scripts)
# ---------------------------------------------------------------------------
EMBED_MODEL = "embeddinggemma-2:270m"      # 768-dim
MAIN_LLM = "gemma4:12b-it-q4_K_M"          # careful, slower
HELPER_LLM = "nemotron-3.5-bolt:e4b"       # fast helper: rewrite / grade / context
QDRANT_URL = "http://localhost:6333"       # local, no API key


def _fake_embed(text: str, dim: int = 768):
    """OFFLINE STAND-IN for a real embedding model: hashed bag of words.

    It only knows word overlap, not meaning. It exists so the scripts can run
    (and be tested) without Ollama. Never use it for real retrieval.
    """
    import hashlib
    import numpy as np
    v = np.zeros(dim, dtype="float32")
    words = re.findall(r"[a-z0-9]+", text.lower())
    for w in words + [a + "_" + b for a, b in zip(words, words[1:])]:
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


def embed(texts: list[str], model: str = EMBED_MODEL, offline: bool = False, batch: int = 32) -> list[list[float]]:
    """Embed a list of strings with Ollama (or the offline stand-in)."""
    if offline:
        return [_fake_embed(t) for t in texts]
    import ollama  # pip install ollama ; needs `ollama serve` running
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch):
        resp = ollama.embed(model=model, input=texts[i:i + batch])
        vectors.extend(resp.embeddings)
    return vectors


def cosine(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def offline_flag() -> bool:
    return "--offline" in sys.argv
