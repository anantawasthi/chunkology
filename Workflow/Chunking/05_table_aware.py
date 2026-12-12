"""
05_table_aware.py - Table-aware chunking.

The problem: a Markdown table is a grid. Word or character chunking flattens it
and cuts it between rows, so a chunk might hold "| 10 working days | No | No |"
with no idea which leave type or which column those values belong to.

The fix, in three layers (use what you need):
  1. Never split a small table. Keep it whole, with its caption (the heading and
     the sentence just above it), as ONE chunk.
  2. ALSO make one chunk per ROW, written as a self-contained sentence:
       "Leave Entitlement Summary - Leave type: Sick Leave (SL); Days per leave year:
        10 working days; Minimum notice: Same day, before shift start; ..."
     Row chunks are what a question like "how much notice for sick leave?" matches best.
  3. If a table is too big for one chunk, split it into row GROUPS and repeat
     the header row at the top of every group.

Run:
    python 05_table_aware.py
    python 05_table_aware.py travel_expense_policy.md
"""
import re
from importlib import import_module

from chunk_common import policy_arg, make_chunks, show, stats, quality_report

md = import_module("04_markdown_headers")


def parse_table(table_md: str) -> tuple[list[str], list[list[str]]]:
    """'| a | b |' lines -> (header, rows). Skips the |---|---| separator line."""
    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]
    lines = [l for l in table_md.strip().splitlines() if l.strip()]
    header = cells(lines[0])
    rows = [cells(l) for l in lines[1:] if not re.fullmatch(r"\|?[\s:\-|]+\|?", l.strip())]
    return header, rows


def row_to_sentence(header: list[str], row: list[str], caption: str) -> str:
    pairs = "; ".join(f"{h}: {v}" for h, v in zip(header, row) if v)
    return f"{caption} - {pairs}."


def split_section_around_tables(text: str) -> list[tuple[str, str]]:
    """Return [('prose', ...), ('table', ...), ('prose', ...)] in reading order."""
    parts, buf, kind = [], [], "prose"
    for line in text.splitlines():
        k = "table" if line.lstrip().startswith("|") else "prose"
        if k != kind and buf:
            parts.append((kind, "\n".join(buf).strip())); buf = []
        kind = k
        buf.append(line)
    if buf:
        parts.append((kind, "\n".join(buf).strip()))
    return [(k, t) for k, t in parts if t]


def chunk_with_tables(body: str, doc_title: str = "", max_table_words: int = 400, rows_per_group: int = 8):
    """Table chunks + row chunks for every table in the document.

    Prose-only sections are NOT returned here: 04_markdown_headers already handles them.
    In the recommended recipe you keep 04's chunks and ADD the row chunks from here.
    """
    texts, paths, extra = [], [], []
    for sec in md.markdown_sections(body):
        pieces = split_section_around_tables(sec.content)
        if not any(k == "table" for k, _ in pieces):
            continue
        caption = f"{doc_title}, {sec.path_str}" if doc_title else sec.path_str
        for idx, (kind, piece) in enumerate(pieces):
            if kind != "table":
                continue
            prose_before = pieces[idx - 1][1] if idx > 0 and pieces[idx - 1][0] == "prose" else ""
            prose_after = pieces[idx + 1][1] if idx + 1 < len(pieces) else ""
            header, rows = parse_table(piece)
            table_id = f"{sec.path_str} / table {idx}"
            intro = f"{sec.heading_line}\n\n{prose_before}\n\n" if prose_before else f"{sec.heading_line}\n\n"

            # layer 1 (or 3 if big): the table itself, header repeated on every group
            if len(piece.split()) <= max_table_words:
                groups = [rows]
            else:
                groups = [rows[i:i + rows_per_group] for i in range(0, len(rows), rows_per_group)]
            head = "| " + " | ".join(header) + " |\n|" + "---|" * len(header)
            for g_i, g in enumerate(groups, 1):
                body_rows = "\n".join("| " + " | ".join(r) + " |" for r in g)
                label = f" (rows {g_i}/{len(groups)})" if len(groups) > 1 else ""
                outro = f"\n\n{prose_after}" if prose_after else ""   # notes under a table often qualify it
                texts.append(f"{intro}{head}\n{body_rows}{label}{outro}".strip())
                paths.append(sec.path_str)
                extra.append({"chunk_type": "table", "table_id": table_id})

            # layer 2: one sentence-like chunk per row
            for r in rows:
                texts.append(row_to_sentence(header, r, caption))
                paths.append(sec.path_str)
                extra.append({"chunk_type": "table_row", "table_id": table_id})
    return texts, paths, extra


if __name__ == "__main__":
    doc = policy_arg()
    texts, paths, extra = chunk_with_tables(doc.body, doc.title)
    chunks = make_chunks(texts, doc, "table_aware", section_paths=paths, extra=extra)

    tables = [c for c in chunks if c.metadata["chunk_type"] == "table"]
    rows = [c for c in chunks if c.metadata["chunk_type"] == "table_row"]
    print(f"{len(tables)} whole-table chunks, {len(rows)} row chunks")
    print(quality_report(tables, doc), "(whole-table chunks only)")

    print("\nWhole table, with its caption:")
    show(tables[:1], width=900)

    print("\nRow chunks - each one makes sense on its own:")
    for c in rows[:4]:
        print("  *", c.text)
