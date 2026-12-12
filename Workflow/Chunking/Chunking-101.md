# Chunking in depth: types, trade-offs and Python

Dec 11, 2026 · @Anant Prakash Awasthi

For our Kestrel Bay policies, the best default is **Markdown-heading chunks + one chunk per table row + a short context header on every chunk**. It scored zero broken tables and zero orphaned chunks across all 32 policies. This guide walks through nine chunking strategies, from dumbest to fanciest, so you can see *why* that recipe wins and when you'd pick something else.

## How to use this guide

Every strategy has a runnable script in `lessons/chunking/` (12 scripts plus a shared helper). Read a section, run its script, look at the output, then change one number and run it again. That's the lesson format.

Setup on your machine:

```bash
pip install numpy ollama qdrant-client   # tiktoken is optional
cd lessons/chunking
python 01_fixed_size.py                  # defaults to leave_time_off_policy.md
python 04_markdown_headers.py posh_policy.md   # any policy works
```

The scripts expect the `policies/` folder two levels up (same layout as the project files). If yours lives elsewhere, set the `POLICY_DIR` environment variable.

What was tested where:

| Scripts | Needs | Tested here? |
| --- | --- | --- |
| 01-05, 08, 11 | plain Python | Yes, against all 32 policies |
| 06 semantic, 07 parent-child | Ollama embeddings (+ Qdrant for 07) | Only the code path, with `--offline` fake embeddings. Run them for real on your machine. |
| 09 contextual retrieval, 10 propositions | Ollama LLMs | Only the code path, with a mocked Ollama. Not run against real models. |

### Quick recap: why naive chunking hurt

You've already seen fixed-size word chunks with overlap, and the three problems they cause in `leave_time_off_policy.md`:

1. **Orphan sentences.** "This is an increase from 10 days in version 3.2" means nothing if the sentence before it ("Up to 12 days of unused EL may be carried...") lands in a different chunk.
2. **Broken tables.** The Section 4 table gets cut between rows and flattened onto one line. A row like "10 working days | No | No" loses its column names.
3. **Lost headings.** A chunk from the middle of Section 6.1 doesn't know it's about Sick Leave, or which policy, or which version.

Every strategy below attacks one or more of these. The `quality_report()` function in `chunk_common.py` counts all three, so we can compare strategies with numbers instead of vibes.

## Why chunking matters, and the metadata every chunk carries

Chunking decides what your retriever can *find* and what your LLM can *see*. If the answer is split across two chunks, or a chunk is too vague to match the question, no embedding model or prompt will save you. Most "the RAG bot gave a wrong answer" bugs are retrieval bugs, and many retrieval bugs are chunking bugs.

### The three dials

- **Size.** Small chunks (50-150 words) match questions sharply but carry little context. Big chunks (400+ words) carry context but their vector becomes a blurry average of several topics. For policy Q&A, 100-350 words is a sensible range.
- **Boundaries.** Where you cut matters more than how big the pieces are. Cutting at a heading is almost always better than cutting at word 200.
- **Context.** A chunk should carry enough to make sense alone: at minimum, which document and which section it came from.

### Two texts per chunk, not one

Every chunk in our scripts has two text fields:

- `text` is what you show the LLM and cite to the user.
- `embed_text` is what you send to the embedding model. It can include extra context (a header, an LLM-written summary) that helps matching but you don't want repeated in the prompt.

Keeping them separate is a cheap habit that pays off later (lessons 8 and 9 below).

### The metadata schema

`chunk_common.make_chunks()` attaches the same metadata to every chunk, whatever strategy made it. Later lessons use these fields as Qdrant payload filters:

| Field | Example | Used later for |
| --- | --- | --- |
| `source_file` | leave\_time\_off\_policy.md | citations |
| `doc_id` | HR-POL-004 | citations, dedup |
| `title` | Leave & Time-Off Policy | citations, context headers |
| `version` | 4.0 | version filtering |
| `effective_date` | 1 April 2027 | "which rule applied on date X" |
| `classification` | Internal (all employees) | access control |
| `status` | current / superseded | filter out old versions by default |
| `access_group` | all-employees / hr-restricted | access control (the salary bands file is hr-restricted) |
| `section_path` | 5. Earned Leave (EL / PL) > 5.3 Carry forward | citations, context headers |
| `strategy`, `chunk_index`, `word_count`, `char_count` | markdown, 6, 73, 392 | debugging and evaluation |

The chunk ID looks like `HR-POL-004::v4.0::markdown::0006`. It's stable across runs, so re-ingesting the same file overwrites the same points instead of creating duplicates.

Do set metadata at chunking time, while you still know where the text came from. Don't plan to "add it later": once text is a loose string in a vector DB, that information is gone.

## 1. Fixed-size chunking (characters, words, tokens)

**Script:** `01_fixed_size.py`

**The idea.** Cut the text every N units, and let neighbours share a few units (the overlap) so a sentence cut at the edge still appears whole in one of them. The unit can be characters, words, or tokens.

```python
def chunk_words(text, size=200, overlap=40):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]
```

**Characters vs words vs tokens.** Characters cut words in half. Words never cut words but `split()` throws away line breaks, so tables become one long line. Tokens are what models actually count, so token sizing is the only way to *guarantee* you stay under a model's input limit. Each model has its own tokenizer; the script uses `tiktoken` as a stand-in if installed, otherwise \~4 characters per token. For exact counts, load your embedding model's own tokenizer with Hugging Face `transformers`.

**What the script shows on the leave policy (2,079 words):**

| Variant | Chunks | Mid-sentence starts | Tables broken | Chunks that don't know their section |
| --- | --- | --- | --- | --- |
| chars 1200 / overlap 200 | 12 | 8 | 2 of 3 | 11 |
| words 200 / overlap 40 | 13 | 5 | 1 of 3 | 12 |
| tokens 256 / overlap 50 (approx.) | 15 | 14 | 2 of 3 | 14 |

The Section 4 table is split between chunks 3 and 4: the header row and the Earned Leave row are in one, the Public holidays row is in the next with no header.

**When to use it.** Unstructured text with no headings or paragraphs (transcripts, OCR dumps), quick baselines, or when you need a hard cap on token count. It's also fine as the *last-resort* fallback inside a smarter splitter.

**Trade-offs.** Fastest and simplest, fully predictable sizes, zero cost. Worst quality on structured documents.

**Do**

- Use overlap of 10-20% of chunk size.
- Measure size in tokens when you're close to a model limit.
- Keep it as your baseline so you can prove fancier methods actually help.

**Don't**

- Don't use it on documents with headings and tables when anything better is available.
- Don't crank overlap to 50% to "fix" boundary problems. You double your storage and embedding cost and get near-duplicate results crowding your top-k.

**LangChain equivalent:** `CharacterTextSplitter`, `TokenTextSplitter`.

## 2. Sentence-based chunking

**Script:** `02_sentence.py`

**The idea.** Never cut inside a sentence. Split the text into sentences, then pack whole sentences into a chunk until the next one would push it over the size limit. Overlap is counted in sentences: the last sentence of one chunk starts the next.

```python
def chunk_sentences(text, max_words=180, overlap_sentences=1):
    chunks, current, n_words = [], [], 0
    for s in split_sentences(text):
        n = len(s.split())
        if current and n_words + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:]          # carry the overlap forward
            n_words = sum(len(x.split()) for x in current)
        current.append(s)
        n_words += n
    if current:
        chunks.append(" ".join(current))
    return chunks
```

**The tricky part is the splitter, not the packing.** A naive split on ". " breaks "Kestrel Bay Technologies Pvt. Ltd." into three sentences and "1.67 days" into two. `split_sentences()` in the helper protects common abbreviations and decimals, and keeps table rows, bullets and headings as their own lines. For messy real-world text, use a proper library: `pysbd`, spaCy's sentencizer, or NLTK's punkt.

**Result on the leave policy:** 13 chunks, 0 mid-sentence starts, and "This is an increase from 10 days" now sits right after the sentence it depends on. But it still broke 1 of 3 tables, and 7 chunks don't start at a heading. Across all 32 policies it actually broke *more* tables than word chunking (33 vs 18), because every table row looks like a "sentence" and the packer happily cuts between rows.

**When to use it.** Prose without useful structure: emails, support tickets, articles, chat logs. Also as the inner splitter for children in parent-child chunking (section 7).

**Trade-offs.** Cheap and fast, readable chunks. Sizes vary more. Knows nothing about headings or tables. Overlap by sentence still can't rescue a pronoun whose antecedent is two sentences back.

**Do**

- Test your sentence splitter on your own text first. Print 30 sentences and eyeball them.
- Cap chunk size anyway, because one 400-word legal sentence is still one "sentence".

**Don't**

- Don't use one sentence per chunk for retrieval. A single sentence is too thin to embed well and loses its context. (Propositions, section 9, are the fixed-up version of that idea.)

**LangChain equivalent:** `NLTKTextSplitter`, `SpacyTextSplitter`.

## 3. Recursive character splitting

**Script:** `03_recursive.py`

**The idea.** Try to split on the *biggest* natural boundary first. Only if a piece is still too big, split that piece on the next-smaller boundary. Then pack the small pieces back together up to the size limit, with overlap.

```
separators = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]
               section   subsection  paragraph  line  sentence  word  character
```

This is the most common default in RAG tutorials, and it's a good one. The script implements it from scratch in about 60 lines so there's no magic: `_split_keep()` splits while keeping the separator, `_merge()` packs pieces with overlap, and `recursive_split()` calls itself with finer separators on any piece that's still too big.

One detail worth copying: heading separators stay at the *start* of the next piece, so chunks tend to begin with their heading. Everything else (paragraph breaks, full stops) stays at the *end* of the previous piece.

**Result on the leave policy (1,000 characters, 150 overlap):** 19 chunks, 0 mid-sentence starts, 0 broken tables, and 18 of 19 chunks start at a heading. The one that doesn't is "For parental leave, see HR-POL-020...", the paragraph after the Section 4 table, which got separated from its heading. Across all 32 policies: 3 broken tables, 19 chunks without section context.

**When to use it.** The safe general-purpose default for any text with paragraphs, and for Markdown when you don't want to write a structure-aware parser. Swap the separator list for other formats (code: class, function, blank line; HTML: tags).

**Trade-offs.** Still fast and free. Much better boundaries than fixed-size. But it only *prefers* headings; it doesn't record them, so `section_path` stays empty and a mid-section chunk still doesn't know where it lives. Chunk sizes vary a lot (24 to 197 words here).

**Do**

- Order separators from biggest to smallest, and include headings for Markdown.
- Measure `chunk_size` in the same unit you care about (pass `length=words` or a token counter).

**Don't**

- Don't assume the default separator list fits your format. LangChain's default is `["\n\n", "\n", " ", ""]`, which knows nothing about headings.
- Don't forget overlap only kicks in when pieces are smaller than the chunk. If whole sections fit, you get no overlap, which is usually what you want.

**LangChain equivalent:** `RecursiveCharacterTextSplitter` (and `.from_language()` for code).

## 4. Markdown structure-aware chunking

**Script:** `04_markdown_headers.py`

**The idea.** The policy author already split the document into meaningful pieces when they wrote the headings. Use them. One chunk per section, and every chunk records its full heading path as metadata.

The parser walks the lines and keeps a stack of open headings. When it sees `### 5.3 Carry forward`, it pops anything at level 3 or deeper and pushes the new heading, so the path becomes `5. Earned Leave (EL / PL) > 5.3 Carry forward`.

```python
for line in body.splitlines():
    m = HEADING.match(line)                    # ^(#{1,6})\s+(.*)$
    if m:
        flush()                                # save the previous section
        level, title = len(m.group(1)), m.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    else:
        buf.append(line)
```

Two safety rails turn raw sections into good chunks:

1. **Merge tiny siblings.** Sections under 60 words (like 1.3 "Relationship to law", 2 sentences) are merged with their neighbours under the same parent, up to the size cap. The path shows both: `3. General Rules > 3.3 Leave during probation + 3.4 Requesting leave + ...`.
2. **Split big sections.** Anything over 350 words goes through the recursive splitter from section 3, and *every part gets the section heading repeated on top* with "(part 2/3)". The Code of Conduct FAQ (830 words) becomes 3 parts this way.

It also skips lines inside code fences, so a `# comment` in a code block isn't mistaken for a heading.

**Result on the leave policy:** 18 chunks, 67 to 221 words each, zero failures on every check. Each one knows its section:

```
[ 73 words] 5. Earned Leave (EL / PL) > 5.3 Carry forward
[144 words] 5. Earned Leave (EL / PL) > 5.4 Encashment
[105 words] 6. Sick Leave and Casual Leave > 6.1 Sick Leave
```

Across all 32 policies: 382 chunks, 0 broken tables, 1 chunk without section context.

**When to use it.** Any document with real structure: Markdown, HTML (`h1`-`h6`), Word docs with heading styles, wikis, manuals, policies, API docs. For PDFs you first need a parser that recovers headings (Docling, Unstructured, or PyMuPDF with font-size rules); that's a later lesson.

**Trade-offs.** Best quality for structured docs at zero model cost. Depends entirely on the author using headings well. A section that mixes three topics stays one chunk. Sizes vary with the author's style.

**Do**

- Store `section_path` as metadata. It's free, it makes citations precise ("Leave & Time-Off Policy, 5.3"), and section 8 reuses it.
- Keep both rails. Without merging you get 2-sentence chunks; without splitting, a 3,000-word section blows past your context budget.

**Don't**

- Don't trust headings blindly in converted documents. A PDF-to-Markdown tool may turn bold text into headings, or drop them entirely. Look at the section list your parser produces.
- Don't drop empty parent headings. "## 5. Earned Leave" has no text of its own, but it belongs in the path of every 5.x chunk.

**LangChain equivalent:** `MarkdownHeaderTextSplitter` (usually followed by `RecursiveCharacterTextSplitter`), `HTMLHeaderTextSplitter`.

## 5. Table-aware chunking

**Script:** `05_table_aware.py`

**The idea.** A table is a grid, and its meaning lives in the pairing of row and column. Chunkers that treat it as text lose that pairing. So handle tables on purpose, in up to three layers:

1. **Never split a small table.** Keep it whole as one chunk, together with its heading, the sentence above it, and the note below it. In the leave policy the note under the Section 4 table says "Where this table and the sections below differ, the sections take priority", which an LLM really needs to see.
2. **Also make one chunk per row**, written as a self-contained sentence:

```
Leave & Time-Off Policy, 4. Leave Entitlement Summary - Leave type: Sick Leave (SL);
Days per leave year: 10 working days; Minimum notice: Same day, before shift start;
Carry forward: No; Encashment: No; Eligibility: From day one.
```

3. **Split big tables into row groups** (8 rows by default) and repeat the header row on every group.

Row chunks are what a question like "how much notice do I need for sick leave?" matches best: one row, every column named, the policy named. On the leave policy you get 3 whole-table chunks and 16 row chunks.

```python
def row_to_sentence(header, row, caption):
    pairs = "; ".join(f"{h}: {v}" for h, v in zip(header, row) if v)
    return f"{caption} - {pairs}."
```

**How it fits with section 4.** The Markdown chunker already keeps small tables whole, because a section is one chunk. So in the recommended recipe we keep section 4's chunks and *add* the row chunks from here, tagged `chunk_type: table_row` and a `table_id`. If you later want to return the whole table when a row matches, that's the parent-child pattern (next sections).

**When to use it.** Any corpus with tables that carry facts: entitlement tables, price lists, grade bands, spec sheets, rate cards. Our corpus has 95 tables across 32 files, so this matters here.

**Trade-offs.** No model cost, small code. More chunks to store and embed (rows roughly double the chunk count for our corpus). Very wide tables make long row sentences. Tables inside PDFs first need a parser that can extract them as tables.

**Do**

- Repeat column names in every row chunk. That's the whole point.
- Keep the table caption and the notes just above and below it.
- Prefix rows with the document and section, because "Sick Leave: 10 days" appears in two versions of the leave policy.

**Don't**

- Don't embed a giant table as one vector. 40 rows averaged into one embedding matches nothing well.
- Don't flatten a table with `" ".join(text.split())`. That's exactly what broke it in section 1.
- Don't forget numbers in tables are where hallucinations hide. Check table answers specifically when you evaluate (lesson 7).

**LangChain equivalent:** no single splitter. Usually done with a document parser (Unstructured, Docling) that emits tables as separate elements, plus custom row handling like this.

## 6. Semantic chunking with embeddings

**Script:** `06_semantic.py` (needs Ollama with `embeddinggemma-2:270m`; not run here with real embeddings)

**The idea.** Let meaning decide where to cut. Embed every sentence, measure how different each one is from the next, and cut where the topic visibly jumps.

```
sentence:   s1    s2    s3    s4    s5    s6    s7
distance:      .10   .12   .55   .09   .21   .61      <- cut after s3 and after s6
```

Four steps in the script:

1. Split into sentences.
2. Embed each sentence **with one neighbour on each side** (`buffer=1`). A single sentence like "No." is too noisy to embed alone.
3. Compute cosine distance between each window and the next.
4. Cut wherever the distance is above this document's 90th percentile, but only if the current chunk already has 40+ words, and always cut before 300 words.

```python
vecs = np.array(embed(windows))
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
distances = 1 - np.sum(vecs[:-1] * vecs[1:], axis=1)
threshold = np.percentile(distances, 90)
```

On your machine run `python 06_semantic.py` and look at the "where it decided to cut" list. Then try `percentile` at 80 and 95 and watch chunk count change. Here I could only test it with `--offline` fake embeddings (word overlap), which proves the code runs but not that the cuts are good.

**The catch for our corpus.** Semantic chunking ignores structure. In the offline test it split the Section 4 table across chunks and broke 46 of 95 tables corpus-wide, because table rows and separators look like "topic shifts". Real embeddings will cut in better places, but nothing in the algorithm protects tables or records headings. On well-structured policies, headings already mark the topic shifts, for free.

**When to use it.** Long unstructured text where topics drift: meeting transcripts, interview notes, long emails, scraped articles without headings. It's also handy *inside* a very long section to find sub-topic breaks.

**Trade-offs.** Needs an embedding call for every sentence at ingestion (about one embedding per sentence, so 2-3x the embedding work of the final chunks). Results depend on the embedding model and the threshold, and are harder to debug ("why did it cut there?"). Chunk sizes are unpredictable without min/max rails. Research results are mixed: several 2024-25 benchmarks found it doesn't reliably beat a well-tuned recursive splitter.

**Do**

- Use a sentence window (`buffer`), and min/max size rails.
- Use a percentile threshold per document rather than a fixed number; distance scales differ between models.
- Embed with the same model you'll use for retrieval.

**Don't**

- Don't use it on documents that already have good headings, like ours. You pay more for worse boundaries.
- Don't feed it tables or bullet lists raw. Pull tables out first (section 5).

**LangChain equivalent:** `SemanticChunker` in `langchain_experimental`.

## 7. Parent-child (small-to-big) chunking

**Script:** `07_parent_child.py` (needs Ollama + Qdrant on localhost:6333; tested here only with fake embeddings and in-memory Qdrant)

**The idea.** Every chunker fights the same tension: small chunks *match* precisely, big chunks *answer* well. Parent-child stops choosing and makes both:

- **Parents** are whole sections (from section 4). Stored as plain text, not embedded.
- **Children** are 2-3 sentence pieces inside each parent, about 40 words. These get embedded.
- At query time you search the children, then hand the LLM their **parents**.

```
question -> embed -> search children -> top 8 child hits
         -> look up each hit's parent_id -> dedupe -> top 2 parents -> LLM
```

On the leave policy: 18 parents (avg 114 words) and 49 children (avg 42 words). Each child carries `parent_id` in its Qdrant payload.

```python
hits = client.query_points(COLLECTION, query=qv, limit=8, with_payload=True).points
seen, parents = set(), []
for h in hits:
    pid = h.payload["parent_id"]
    if pid not in seen:
        seen.add(pid)
        parents.append(parents_by_id[pid])
```

The script uses its own collection, `chunking_parent_child`, so it never touches `rag101`. Parents live in a Python dict here; in a real system, put them in a JSON file, SQLite, or a second Qdrant collection keyed by ID. Run `--memory` to use an in-memory Qdrant with real embeddings.

One tweak already applied: a child like "It must be uploaded within 3 working days of returning" means nothing alone, so children are embedded with a one-line header naming the policy and section. That's section 8's idea, and the two combine well.

**Variants worth knowing.**

- **Sentence window retrieval:** child = one sentence, parent = that sentence plus k neighbours on each side.
- **Table rows as children:** the row chunks from section 5 are natural children of their whole-table parent.
- **Auto-merging:** if several children of the same parent are retrieved, swap them for the parent automatically.

**When to use it.** Whenever answers need surrounding context but questions are narrow. That's most policy Q&A: "how many days can I carry forward?" matches one sentence, but the right answer also needs the 30 June deadline and the encashment rule next to it.

**Trade-offs.** More moving parts: two stores, an ID link, a dedupe step. More vectors (children outnumber parents roughly 3:1). More tokens per answer, since parents are bigger. In exchange, retrieval precision and answer completeness both go up, with no LLM cost at ingestion.

**Do**

- Keep parents under your token budget. With top-2 parents at 350 words max, you're under 1,000 tokens of context.
- Dedupe parents. Three children from the same section should send that section once.
- Store the parent ID on every child, plus all the normal metadata, so filters still work on children.

**Don't**

- Don't make parents whole documents. You'll blow the context window and bury the answer ("lost in the middle").
- Don't make children so tiny they lose meaning. Two or three sentences plus a header is the sweet spot.

**LangChain equivalent:** `ParentDocumentRetriever`. (LlamaIndex calls the sentence version `SentenceWindowNodeParser` and the merging version `AutoMergingRetriever`.)

## 8. Contextual chunk headers and LLM contextual retrieval

Both ideas add context to the chunk *before embedding*, without changing where you cut. One uses metadata you already have; the other asks an LLM.

### 8a. Contextual chunk headers (no LLM)

**Script:** `08_contextual_headers.py`

**The problem.** The two leave policies have near-identical carry-forward sections. v4.0 says 12 days until 30 June; the superseded v3.2 says 10 days until 31 March. As bare text, their vectors are very close, and nothing in the chunk says which version it is.

**The fix.** Glue a short header onto `embed_text`, built from metadata:

```
Document: Leave & Time-Off Policy (HR-POL-004, v4.0, current, effective 1 April 2027)
Section: 5. Earned Leave (EL / PL) > 5.3 Carry forward

### 5.3 Carry forward
Up to 12 days of unused EL may be carried into the next leave year. ...
```

```
Document: Leave Policy (SUPERSEDED) (HR-POL-004, v3.2, SUPERSEDED - not current, effective 1 January 2027)
Section: 5. Annual Leave > 5.3 Carry forward

### 5.3 Carry forward
Employees may carry forward up to 10 days of unused annual leave ...
```

Cost: about 22 extra words per chunk, and zero model calls. Keep `text` without the header for the LLM prompt, and use the metadata for the citation instead.

**Important:** the header helps the *embedding* tell versions apart, but it is not your version control. The real fix for superseded documents is a metadata filter (`status = current`) at query time, which we'll do in Qdrant in lesson 5. Headers and filters work together.

### 8b. LLM contextual retrieval

**Script:** `09_contextual_retrieval_llm.py` (needs Ollama; not run here, only dry-run with a mocked client)

**The problem headers can't fix.** Some chunks depend on text elsewhere in the document. In Section 6.1: "The same rule applies to SL taken just before or after a public holiday..." Which rule? The header says "6.1 Sick Leave", but not that the rule is "medical certificate required".

**The fix.** For each chunk, a small LLM reads the *whole document* plus *that chunk*, and writes 1-2 sentences that situate it. You prepend that context before embedding (and before keyword/BM25 indexing, later). Anthropic published this as "Contextual Retrieval" in 2024 and reported 35% fewer retrieval failures from contextual embeddings alone, and 49% when combined with contextual BM25.

```python
PROMPT = """<document>
{document}
</document>
Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>
Write 1-2 short sentences that situate this chunk within the document, to improve search retrieval.
Name the policy and the topic, and resolve anything the chunk refers to but doesn't say.
Use only facts from the document. Answer with the context sentences only."""

resp = ollama.chat(model="nemotron-3.5-bolt:e4b",
                   messages=[{"role": "user", "content": PROMPT.format(document=doc, chunk=chunk)}],
                   options={"temperature": 0, "num_ctx": 8192, "num_predict": 120})
```

Things the script does that you should copy:

- **Set `num_ctx` explicitly.** The whole leave policy is about 3,000 tokens. Ollama's default context window can be smaller than that on some setups, and it silently cuts the start of your prompt, which here is the document.
- **Document first, chunk last.** Every call for the same document then starts with identical text, so the server can reuse work on that shared prefix.
- **Cache by hash.** Results go to `contextual_cache.json`, keyed by model + document + chunk. Re-runs are instant and you only pay again when the text changes.
- **Use the helper model.** Nemotron Bolt by default; `--main` switches to Gemma 4 12B so you can compare quality.

**When to use it.** When chunks are full of references ("this", "the above", "as in Section 5.4") and retrieval evaluation shows you're missing relevant chunks. Run 8a first; it's free and fixes the most common case.

**Trade-offs.** One LLM call per chunk, each carrying the whole document. For our corpus that's \~380 calls at ingestion; locally that's minutes, not dollars, but it's slow on a large corpus. The LLM can also write wrong context, so spot-check it.

**Do**

- Do it once at ingestion, cache it, and store the context in metadata (`llm_context`) so you can inspect it.
- Tell the model to use only document facts and keep it short.

**Don't**

- Don't let the context replace the chunk. It goes *in front of* it.
- Don't run this at query time.
- Don't send a 50-page document per call on a small context window. Use the section or chapter as the "document" instead.

**LangChain equivalent:** no built-in splitter; you'd write a small transform over documents, the same as this script. For 8a, add the header in a custom step or with `MarkdownHeaderTextSplitter` metadata.

## 9. Proposition and agentic chunking

**Script:** `10_propositions_agentic.py` (needs Ollama; not run here, only dry-run with a mocked client)

### 9a. Propositions

**The idea.** Ask an LLM to rewrite each passage as a list of atomic, self-contained facts. Each fact becomes its own chunk. From Section 5.3, you'd hope to get something like:

- "Under the Leave & Time-Off Policy (HR-POL-004 v4.0), employees may carry forward up to 12 days of unused Earned Leave into the next leave year."
- "The 12-day Earned Leave carry-forward cap in HR-POL-004 v4.0 is an increase from 10 days in version 3.2."
- "Carried-forward Earned Leave must be used by 30 June of the new year, or it lapses."

Notice the second one: "This is an increase" has been resolved into a sentence that stands alone. That's the real value. The idea comes from the 2023 "Dense X Retrieval" paper.

The script uses Ollama's structured outputs: pass a JSON schema as `format`, and the model must return valid JSON in that shape.

```python
SCHEMA = {"type": "object",
          "properties": {"propositions": {"type": "array", "items": {"type": "string"}}},
          "required": ["propositions"]}

resp = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                   format=SCHEMA, options={"temperature": 0, "num_ctx": 8192})
props = json.loads(resp.message.content)["propositions"]
```

### 9b. Agentic chunking

**The idea.** An LLM walks through the propositions one at a time and decides: "does this fact belong in a chunk I've already started, or is it a new topic?" Chunks become *topics* rather than stretches of text, and facts from different sections can end up together (say, every rule about notice periods).

The script keeps a list of chunk titles, shows it to the model with each new fact, and gets back `{"chunk_id": 3}` or `{"chunk_id": -1, "new_title": "Carry forward rules"}`. It's limited to the first 40 propositions by default because each one is an LLM call.

**When to use them.** Small, high-value corpora where precision matters more than ingestion cost: a FAQ bot over 20 critical policies, or a fact store for an agent. Also useful offline, to generate evaluation questions (every proposition is a potential Q&A pair).

**Trade-offs.** By far the most expensive and slowest option: 1 call per section for propositions, plus 1 call per proposition for grouping. A model can drop conditions, merge facts wrongly, or invent a "fact" that isn't in the text, and that error is then baked into your index. Non-deterministic between runs. Many tiny chunks mean many vectors and a bigger top-k needed per question.

**Do**

- Keep the original section as a parent (section 7). Retrieve by proposition, answer from the original text, so a bad rewrite can't reach the user unchecked.
- Spot-check propositions against the source, especially numbers, dates and "unless" conditions.
- Use `temperature: 0` and a JSON schema.

**Don't**

- Don't answer from propositions alone in a compliance setting. A policy answer must quote the policy, not an LLM's paraphrase of it.
- Don't start here. Earn your way to it by showing in evaluation that cheaper strategies miss.

**LangChain equivalent:** a proposition-extraction prompt template exists in LangChain Hub; agentic chunking has no standard component and is usually custom code like this.

## Comparison and the recommended default

### Measured on all 32 policies (43,256 words)

From `python 11_compare.py`. Lower is better in the last four columns.

| Strategy | Chunks | Avg words | Mid-sentence starts | Orphan starts ("This/It...") | Tables broken (of 95) | Chunks without section context |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Fixed, 1200 chars / 200 overlap | 268 | 191 | 201 | 1 | 20 | 233 |
| 1. Fixed, 200 words / 40 overlap | 277 | 192 | 168 | 1 | 18 | 242 |
| 2. Sentence, 180 words | 282 | 163 | 0 | 11 | 33 | 168 |
| 3. Recursive, 1000 chars / 150 | 401 | 108 | 0 | 0 | 3 | 19 |
| 6. Semantic, p90 (fake embeddings, code test only) | 325 | 133 | 0 | 5 | 46 | 167 |
| 4. Markdown sections | 382 | 112 | 0 | 0 | 0 | 1 |
| 4 + 8a. Markdown + context headers | 382 | 112 | 0 | 0 | 0 | 0 |
| **Recommended: 4 + 5 rows + 8a** | 771 | 70 | 0 | 0 | 0 | 0 |

These checks catch structural damage, not retrieval quality. The real test is "does the right chunk come back for real questions?", which is lesson 7 (evaluation). Treat this table as a sanity check, not a verdict.

### At a glance

| Strategy | Quality on our policies | Ingestion cost | Speed | Complexity | Best for |
| --- | --- | --- | --- | --- | --- |
| 1. Fixed-size | Low | None | Fastest | Trivial | Baselines, unstructured dumps, hard token caps |
| 2. Sentence | Low-medium | None | Fast | Low | Prose without headings |
| 3. Recursive | Medium-high | None | Fast | Low | Safe general default |
| 4. Markdown structure | High | None | Fast | Medium | Any doc with real headings |
| 5. Table-aware | High for tables | None | Fast | Medium | Docs with fact tables |
| 6. Semantic | Medium | 1 embedding per sentence | Medium | Medium | Long unstructured text with topic drift |
| 7. Parent-child | High | Extra vectors | Fast | Medium-high | Narrow questions needing surrounding context |
| 8a. Context headers | Raises any strategy | None | Fast | Low | Always, with structured docs |
| 8b. LLM context | Raises any strategy | 1 LLM call per chunk | Slow | Medium | Reference-heavy text, after 8a isn't enough |
| 9. Propositions / agentic | High precision, risky fidelity | 1+ LLM calls per chunk | Slowest | High | Small, high-value corpora; eval data |

### Recommended default for the Kestrel Bay corpus

1. **Markdown-heading chunks** (section 4): max 350 words, merge siblings under 60 words, split big sections with the heading repeated.
2. **Plus one chunk per table row** (section 5), tagged `chunk_type: table_row`.
3. **Plus a context header** in `embed_text` (section 8a): title, doc ID, version, status, effective date, section path.
4. **Full metadata on every chunk**, so lesson 5 can filter `status = current` and lesson 6 can filter by `access_group`.

It's implemented as `recommended()` in `11_compare.py`. It costs nothing in model calls and makes every chunk traceable to a policy, version and section.

**When to upgrade it.** Add parent-child (7) if evaluation shows answers missing nearby conditions. Add LLM context (8b) if it shows relevant chunks not being retrieved because of references like "the same rule". Leave semantic and agentic chunking for other kinds of documents.

### Rules that apply to every strategy

- **Look at your chunks.** Print 20 of them before you embed anything. Every bug in this guide was visible by eye.
- **Chunk on structure first, size second.** Size limits are rails, not the strategy.
- **Two texts per chunk:** `text` for the LLM, `embed_text` for the vector.
- **Metadata at chunking time,** never later.
- **Stable chunk IDs** (`doc_id::version::strategy::index`) so re-ingestion overwrites instead of duplicating.
- **Stay well under the embedding model's input limit.** EmbeddingGemma takes 8K tokens, but long inputs make blurry vectors; our chunks top out around 450 tokens.
- **Same chunking for every document in a collection,** or mixed sizes will skew similarity scores.
- **Re-chunk means re-embed.** Changing the strategy invalidates every vector, so version your chunker settings in metadata.
- **Measure, don't guess.** Compare strategies on real questions (lesson 7) before adopting a fancy one.

### Try this next

1. Run `01` to `05` and `08` on the leave policy and read the output.
2. Run `python 11_compare.py`, then change `max_words` in `04_markdown_headers.py` from 350 to 150 and run it again. What happens to chunk count and section paths?
3. Run `python 06_semantic.py` with real embeddings and compare its cut points to the section headings.
4. Run `python 09_contextual_retrieval_llm.py` with Nemotron and then `--main` with Gemma 4, and compare the context sentences for Section 6.1.
5. Then we're ready for lesson 2: putting the recommended chunks into Qdrant and searching them.

### Sources

- Anthropic, "Introducing Contextual Retrieval" (September 2024): the contextual retrieval method and the 35% / 49% retrieval-failure reductions quoted in section 8b.
- Chen et al., "Dense X Retrieval: What Retrieval Granularity Should We Use?" (2023): propositions as retrieval units.
- Qu et al., "Is Semantic Chunking Worth the Computational Cost?" (2024): semantic chunking not consistently beating simpler splitting.

These are cited from memory, not re-checked while writing this guide.
