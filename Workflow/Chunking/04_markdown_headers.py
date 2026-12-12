"""
04_markdown_headers.py - Document-structure-aware chunking (Markdown headings).

The idea: the author already split the document into meaningful pieces when they
wrote the headings. Use them. One chunk per section, and every chunk remembers its
full heading path ("5. Earned Leave (EL / PL) > 5.3 Carry forward") as metadata.

Two safety rails:
  * a section that is too BIG is split further with the recursive splitter (03),
    and each part keeps the section heading on top;
  * sections that are too SMALL are merged with their siblings under the same parent.

Run:
    python 04_markdown_headers.py
    python 04_markdown_headers.py code_of_business_conduct.md
"""
import re
from dataclasses import dataclass
from importlib import import_module

from chunk_common import policy_arg, make_chunks, show, stats, quality_report

recursive = import_module("03_recursive")   # file names starting with a digit need import_module

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Section:
    path: list[str]        # ["5. Earned Leave (EL / PL)", "5.3 Carry forward"]
    level: int             # 2 for "##", 3 for "###"
    heading_line: str      # "### 5.3 Carry forward"
    content: str           # text under the heading, up to the next heading

    @property
    def path_str(self) -> str:
        return " > ".join(self.path)

    @property
    def text(self) -> str:
        return f"{self.heading_line}\n\n{self.content}".strip()


def markdown_sections(body: str) -> list[Section]:
    """Walk the lines, keep a stack of open headings, cut at every heading."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []          # (level, heading text)
    heading_line, buf = "", []
    in_code = False

    def flush():
        content = "\n".join(buf).strip()
        if content:                            # a heading with nothing under it lives on in the path
            sections.append(Section([h for _, h in stack], stack[-1][0] if stack else 0,
                                    heading_line, content))

    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code              # never treat '# comment' in a code block as a heading
        m = None if in_code else HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            heading_line, buf = line.strip(), []
        else:
            buf.append(line)
    flush()
    return sections


def chunk_markdown(body: str, max_words: int = 350, min_words: int = 60):
    """Return (texts, section_paths)."""
    words = lambda s: len(s.split())
    sections = markdown_sections(body)

    # 1. merge tiny neighbouring sections that share the same parent
    merged: list[Section] = []
    for s in sections:
        prev = merged[-1] if merged else None
        if (prev and prev.path[:-1] == s.path[:-1] and s.level == prev.level
                and (words(prev.text) < min_words or words(s.text) < min_words)
                and words(prev.text) + words(s.text) <= max_words):
            prev.content = f"{prev.content}\n\n{s.text}"
            prev.path = prev.path[:-1] + [f"{prev.path[-1]} + {s.path[-1]}"]
        else:
            merged.append(Section(list(s.path), s.level, s.heading_line, s.content))

    # 2. split big sections, repeating the heading on every part
    texts, paths = [], []
    for s in merged:
        if words(s.text) <= max_words:
            texts.append(s.text); paths.append(s.path_str)
            continue
        parts = recursive.recursive_split(s.content, max_words - 15, 30, length=words)
        for k, part in enumerate(parts, 1):
            texts.append(f"{s.heading_line} (part {k}/{len(parts)})\n\n{part}")
            paths.append(s.path_str)
    return texts, paths


if __name__ == "__main__":
    doc = policy_arg()
    texts, paths = chunk_markdown(doc.body)
    chunks = make_chunks(texts, doc, "markdown", section_paths=paths)

    print(stats(chunks))
    print(quality_report(chunks, doc))
    print("\nOne chunk per section, each with its heading path:")
    for c in chunks:
        print(f"  [{c.metadata['word_count']:>3} words] {c.metadata['section_path']}")

    print("\nThe full metadata on one chunk (this is what goes into Qdrant as payload):")
    c = next((c for c in chunks if "5.3" in c.metadata["section_path"]), chunks[len(chunks) // 2])
    for k, v in c.metadata.items():
        print(f"  {k:15s} {v}")
    show([c], width=500)
