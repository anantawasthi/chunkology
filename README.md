# chunkology

**Nine ways to chunk documents for RAG, written in plain Python, measured side by side, running fully local.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Ollama](https://img.shields.io/badge/Ollama-local%20models-000000?logo=ollama&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-DC244C)

No LangChain, no LlamaIndex, no API keys. Every strategy is one readable script, and they all run over the same corpus of 32 HR policies so you can compare them honestly.

---

## Why chunking matters

A RAG system never shows the model your whole document. It shows a handful of chunks it found by search. If a chunk is cut mid-sentence, splits a table in half, or has no idea which policy it came from, the search finds the wrong piece or the model answers from half the facts. Most "the RAG bot hallucinated" bugs start here, long before the LLM sees anything.

Chunking is also the cheapest place to fix quality. It runs once, at ingestion, and every query after that benefits.

## How the pieces fit

```mermaid
flowchart LR
    A[Policy files<br/>Markdown] --> B[Chunker<br/>01-10]
    B --> C[Chunks + metadata<br/>text, embed_text,<br/>doc_id, version, status,<br/>access_group, section_path]
    C --> D[Embeddings<br/>embeddinggemma-2:270m<br/>via Ollama]
    D --> E[(Qdrant<br/>localhost:6333)]
```

Every strategy produces the same `Chunk` record (from `chunk_common.py`), with two text fields:

- `text` is what the LLM and the user see.
- `embed_text` is what gets embedded. It can carry an extra context header that the user never sees.

The metadata (document ID, version, effective date, current/superseded status, access group, heading path) rides along on every chunk. Later stages need it for version filtering, access control and citations.

## The strategies

| Script | What it does | Best for | Cost | Main weakness |
|---|---|---|---|---|
| `01_fixed_size.py` | Cuts every N characters (1200/200 overlap), words (200/40) or tokens (256/50) | Baselines, logs, quick prototypes | None | Cuts sentences and tables anywhere |
| `02_sentence.py` | Packs whole sentences up to 180 words, 1-sentence overlap | Clean prose without headings | None | Still splits tables; chunks start with "This/It..." |
| `03_recursive.py` | Splits on the biggest boundary first (heading, paragraph, line, sentence, word) | A sensible general default for mixed text | None | Knows boundaries, not sections |
| `04_markdown_headers.py` | One chunk per heading section, max 350 words, merges siblings under 60 words, keeps the heading path | Any doc with real headings | None | Depends on the author's headings being good |
| `05_table_aware.py` | Keeps small tables whole, plus one self-contained chunk per table row; big tables split with the header repeated | Docs full of tables (leave, travel, grades) | None | More chunks to store and search |
| `06_semantic.py` | Embeds every sentence (with neighbours) and cuts where meaning jumps (90th percentile distance) | Unstructured text: transcripts, emails, notes | Embedder (one call per sentence) | Not cheap, and thresholds are fiddly |
| `07_parent_child.py` | Searches small children (~60 words), returns their parent section (~350 words) to the LLM | When precise matching and full context both matter | Embedder + Qdrant | Two stores to keep in sync |
| `08_contextual_headers.py` | Glues a metadata header (document, ID, version, status, section) onto `embed_text` | Corpora with near-duplicate docs or versions | None | Can't explain meaning that lives elsewhere in the doc |
| `09_contextual_retrieval_llm.py` | An LLM reads the whole doc plus one chunk and writes 1-2 situating sentences, cached | Chunks that depend on text elsewhere ("the same rule applies...") | LLM (one call per chunk, whole doc each time) | Slow and costly at ingestion |
| `10_propositions_agentic.py` | An LLM rewrites sections into standalone facts, then optionally groups them by topic (`--agentic`) | High-value, dense docs; research | LLM (many calls) | Slowest; the LLM can drop or bend facts |
| `11_compare.py` | Runs every non-LLM strategy over all 32 policies and prints a damage report | Checking what a parameter change did | None | - |

Models used by the scripts (set in `chunk_common.py`):

- `embeddinggemma-2:270m` for embeddings (768 dimensions)
- `nemotron-3.5-bolt:e4b` as the fast helper LLM (default for 09 and 10)
- `gemma4:12b-it-q4_K_M` as the bigger, slower LLM (`--main` flag on 09 and 10)

## The damage report

`11_compare.py` counts the classic chunking failures, using `quality_report()` in `chunk_common.py`:

- **mid_sentence_starts**: the chunk starts in the middle of a word or sentence. The first thing the model reads is a fragment.
- **orphan_starts**: the chunk starts with "This", "It", "They"... The thing being referred to lives in the previous chunk.
- **tables_broken**: tables that don't appear whole in at least one chunk. A row like `| 10 working days | No |` without its header is useless.
- **no_section_context**: the chunk doesn't start with its heading, has no `section_path` metadata, and has no context header. It doesn't know where it lives.

Real output of `python 11_compare.py --offline` over the 32 policies (43,256 words):

```
strategy                   chunks  avg w  max w mid-sent orphan tables broken no section
----------------------------------------------------------------------------------------
01 fixed chars 1200/200       268    191    251      201      1         20/95        233
01 fixed words 200/40         277    192    200      168      1         18/95        242
02 sentence 180w              282    163    180        0     11         33/95        168
03 recursive 1000c/150        401    108    206        0      0          3/95         19
04 markdown sections          382    112    346        0      0          0/95          1
08 markdown + headers         382    112    346        0      0          0/95          0
** recommended recipe         771     70    346        0      0          0/95          0
```

None of these strategies use embeddings, so `--offline` doesn't change the numbers. Semantic chunking joins the table with `--semantic`, which needs Ollama for meaningful results.

## The verdict

For structured documents like these policies, the winner is the **recommended recipe** (`recommended()` in `11_compare.py`):

1. Markdown-heading chunks (max 350 words, merge sections under 60 words)
2. plus one chunk per table row
3. plus a metadata context header in `embed_text`

That gives 0 broken tables, 0 mid-sentence starts, 0 orphans and 0 chunks without section context across all 32 policies, and it needs **zero model calls**.

Rule of thumb:

- **Docs have structure?** Use it. Heading-based chunking is the cheap, safe default.
- **Unstructured text?** Use semantic chunking. It isn't the low-cost option, since it embeds every sentence.
- **Chunks still lose meaning?** Add contextual retrieval (09) as an optional layer. You pay for it once at ingestion, never at query time.

## Quickstart

You need Python 3.10+, [Ollama](https://ollama.com) and Docker (Docker only for `07_parent_child.py`).

```bash
git clone https://github.com/anantawasthi/chunkology
cd chunkology

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy ollama qdrant-client
pip install tiktoken               # optional, closer token counts in 01

# models (only needed for 06, 07, 09, 10)
ollama pull embeddinggemma-2:270m
ollama pull nemotron-3.5-bolt:e4b
ollama pull gemma4:12b-it-q4_K_M   # optional, for --main

# Qdrant, bound to localhost only, no API key (only needed for 07)
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Run scripts as files, from inside the `chunking/` folder. Don't paste them into a Python REPL: they import each other by file name, and `chunk_common.py` locates the policies relative to its own path.

```bash
cd chunking
python 01_fixed_size.py                      # defaults to the leave policy
python 04_markdown_headers.py posh_policy.md # any policy by file name
python 05_table_aware.py travel_expense_policy.md
python 11_compare.py                         # the damage report

python 06_semantic.py                        # real embeddings via Ollama
python 07_parent_child.py                    # Ollama + Qdrant on localhost:6333
python 07_parent_child.py --memory           # in-memory Qdrant, real embeddings
python 09_contextual_retrieval_llm.py        # helper LLM, cached in contextual_cache.json
python 09_contextual_retrieval_llm.py --main # gemma4 12B
python 10_propositions_agentic.py --agentic  # propositions + topic grouping (first 40 facts)
```

`--offline` on 06, 07 and 11 swaps real embeddings for a word-overlap stand-in (and in-memory Qdrant for 07). It only proves the code runs. Its retrieval results mean nothing.

`07_parent_child.py` writes to its own Qdrant collection, `chunking_parent_child`, so it won't touch anything else you have in Qdrant.

## Folder layout

```
chunkology/
├── README.md
├── LICENSE
├── .gitignore
├── policies/                      # 32 fictional Kestrel Bay policies + README.md index
│   ├── README.md
│   ├── leave_time_off_policy.md
│   ├── leave_policy_v3.2_SUPERSEDED.md
│   ├── salary_bands_executive_comp_RESTRICTED.md
│   └── ...
└── chunking/
    ├── chunk_common.py            # loader, Chunk record, metadata, quality checks, embed()
    ├── 01_fixed_size.py
    ├── 02_sentence.py
    ├── 03_recursive.py
    ├── 04_markdown_headers.py
    ├── 05_table_aware.py
    ├── 06_semantic.py
    ├── 07_parent_child.py
    ├── 08_contextual_headers.py
    ├── 09_contextual_retrieval_llm.py
    ├── 10_propositions_agentic.py
    └── 11_compare.py
```

## How the scripts find the policies

`chunk_common.py` decides the folder like this:

```python
HERE = Path(__file__).resolve().parent
DEFAULT_POLICY_DIR = HERE.parent / "policies"     # chunking/ -> ../policies
POLICY_DIR = Path(os.environ.get("POLICY_DIR", DEFAULT_POLICY_DIR))
```

So with the layout above it just works. If your policies live somewhere else, set an environment variable instead of editing code:

```bash
export POLICY_DIR=/path/to/policies       # macOS / Linux
set POLICY_DIR=C:\path\to\policies        # Windows cmd
$env:POLICY_DIR="C:\path\to\policies"     # Windows PowerShell
```

`iter_policies()` reads every `*.md` in that folder and skips `README.md`.

## What I learned

I assumed semantic chunking was the clever, lightweight choice. It's the opposite: it embeds every sentence, and on well-structured documents it didn't beat simply following the headings. The author already did the hard work of splitting the document into topics. Using their headings costs nothing.

Tables were the silent killer. Fixed-size and sentence chunking broke up to a third of the 95 tables, and a table row without its header is noise. Giving every row its own self-contained chunk fixed that completely.

Metadata matters as much as the text. Two versions of the leave policy say almost the same thing with different numbers. Without a header saying "v4.0, current" on each chunk, their vectors look identical and search can't tell them apart.

LLM-based chunking (09, 10) is powerful but it's an add-on, not a starting point. Get the cheap structural version right, measure it, and only then pay for model calls.

## Suggested next steps

- Index the recommended chunks into Qdrant and test retrieval against real questions.
- Try the same pipeline on a PDF of the leave policy and see what breaks.

## Contributing

Contributions are welcome, especially from other people learning RAG.

- **Found a bug or a wrong number?** Open an [issue](https://github.com/anantawasthi/chunkology/issues) with the script name, the command you ran and the output.
- **Want to add or improve something?** Fork the repo, make your change on a branch, and open a [pull request](https://github.com/anantawasthi/chunkology/pulls). Good candidates: a new chunking strategy as `12_<name>.py`, a better sentence splitter, extra quality checks, or results from your own hardware.
- **Have a question or an idea?** Start a thread in [Discussions](https://github.com/anantawasthi/chunkology/discussions). No question is too basic.

A few house rules for pull requests:

- One strategy per script, plain Python, no frameworks. Reuse `chunk_common.py` so every chunk carries the same metadata.
- Run `python 11_compare.py` before and after your change, and paste both tables in the PR description.
- Say which scripts you ran with real models and which only with `--offline`.
- Keep the policies fictional. Don't add real company documents or personal data.

## About the data

Kestrel Bay Technologies Pvt. Ltd. is a **fictional company**. All 32 policies were written as practice data for learning RAG. Any resemblance to a real organisation's policies is coincidental. Don't use them as HR or legal guidance.

## License

[MIT](LICENSE)
