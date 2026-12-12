# Chunking lesson scripts

One script per chunking strategy. All of them read the Kestrel Bay policies and
attach the same metadata to every chunk (source file, policy ID, title, version,
effective date, classification, status, access group, section path).

## Setup (your machine)

    pip install numpy ollama qdrant-client      # tiktoken optional, for token counts
    # put this folder next to the policies, or point to them:
    #   export POLICY_DIR=/path/to/policies     (Windows: set POLICY_DIR=...)

Expected layout (same as the project files):

    policies/*.md
    lessons/chunking/*.py

## Scripts

| Script | Strategy | Needs Ollama? | Tested in sandbox |
|---|---|---|---|
| chunk_common.py | shared loader, Chunk record, metadata, quality checks, embed helper | embed() only | yes |
| 01_fixed_size.py | fixed size: characters, words, tokens + overlap | no | yes |
| 02_sentence.py | sentence packing | no | yes |
| 03_recursive.py | recursive character splitting | no | yes |
| 04_markdown_headers.py | Markdown heading sections + section path | no | yes |
| 05_table_aware.py | whole tables + one chunk per row | no | yes |
| 06_semantic.py | semantic breakpoints from embeddings | yes (embeddinggemma) | only with --offline fake embeddings |
| 07_parent_child.py | small children searched, big parents returned (Qdrant) | yes + Qdrant | only with --offline + in-memory Qdrant |
| 08_contextual_headers.py | metadata header glued on before embedding | no | yes |
| 09_contextual_retrieval_llm.py | LLM writes context per chunk, cached | yes (nemotron / gemma4) | code path with a mocked ollama only |
| 10_propositions_agentic.py | LLM propositions + agentic grouping | yes (nemotron / gemma4) | code path with a mocked ollama only |
| 11_compare.py | all non-LLM strategies over all 32 policies | no (--semantic needs it) | yes |

Every script takes an optional policy file name, e.g. `python 04_markdown_headers.py posh_policy.md`.
`--offline` swaps real embeddings for a word-overlap stand-in. It only proves the code runs;
its retrieval results are meaningless.

The 07 script writes to a separate Qdrant collection, `chunking_parent_child`, never `rag101`.
