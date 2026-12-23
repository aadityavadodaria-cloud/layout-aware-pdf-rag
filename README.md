# Layout-Aware PDF RAG

Ask questions about local PDFs and check the source pages behind each answer. The app combines keyword and vector retrieval with structured table lookups, OCR and local models through Ollama.

## How a question is answered

```mermaid
flowchart TD
    A[PDF upload] --> B[Layout parsing and optional OCR]
    B --> C[Indexed passages and structured rows]
    Q[Question] --> D{Clear field and row match?}
    C --> D
    D -->|Yes| E[Look up values or compute a result]
    D -->|No| F[BM25 and vector search with BGE reranking]
    F --> G[Extract text or generate an answer with Qwen]
    E --> H[Answer with page references]
    G --> I{Evidence checks pass?}
    I -->|Yes| H
    I -->|No| J[Retry with broader context or decline]
```

## Setup

Run from the project root in PowerShell. The development environment uses Python 3.14.2. Install Ollama and start its local service. The first model downloads require internet access.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull qwen3-vl:2b
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Choose **Upload PDF documents**, then **Add PDFs**. The library lists the indexed pages, detected tables, chunk counts and any extraction warnings. If a scan is unreadable, configure OCR and use **Rebuild document index**. Web search is off by default. Enabling it sends an unanswered question to an external search service.

For command-line use, place PDFs in `data/documents/uploads/` and run the following commands. The first synchronizes changed files and the second opens the question prompt.

```powershell
.\.venv\Scripts\python.exe app/rag_v2.py --index
.\.venv\Scripts\python.exe app/rag_v2.py
```

Use `--question "your question"` for a single query. Use `--rebuild` to force extraction and embedding, including a retry of any failed OCR or image descriptions. V2 has its own index at `data/chroma_v2/`.

## How V2 works

- **Layout and OCR.** PyMuPDF reads text blocks, fonts, coordinates, columns and ruled tables. Repeated margins are suppressed. Aligned word positions provide a second approach to borderless tables. Image-heavy or unreadable pages can use Tesseract OCR. Selected images and diagrams go to the local vision model for a searchable description.
- **Indexing.** Paragraphs, headings, lists, question and answer blocks, table rows and figures are stored separately. A child chunk links to its larger parent, file version, section, page, extraction method, bounding box and, when applicable, table and row. Chunk numbering spans the file. A change to the PDF or parser generates a new version. Unchanged embedding texts can reuse vectors. Old IDs are retired after publishing the new snapshot.
- **Search.** BM25 and vector candidates are combined by reciprocal rank fusion, then reranked. Context expands into parent blocks and nearby records from the same document version. The first two keyword hits have reserved candidate slots.
- **Tables.** V2 reconstructs split headers in memory. Explicit field requests are matched against table headings, row labels and column names across the library. Unambiguous lookups and page-scoped numeric operations use the original rows as evidence. For other questions the model can propose a structured operation over headers and sample rows. Python validates fields and filters before computing the answer. No model-generated code is run.
- **Extractive answers.** V2 can return short supporting passages directly. It joins broken lines, preserves quantities with their units and groups related fields from the same table. Generated answers that repeat the question are rejected.
- **Answers.** Generated answers must cite an excerpt and quote matching text. V2 checks numeric values against cited records. If these checks fail, V2 rewrites the query, expands the context and searches the original PDF text across the library. If evidence is still insufficient, V2 declines. The app shows the source pages used.
- **Limits.** Merged headers, sparse borderless tables, irregular continuation pages, poor scans and diagrams can be misinterpreted. A valid quotation or calculation does not guarantee the model chose the correct section, table or operation. Vision descriptions are generated text. Check the cited page for consequential decisions.

## Optional configuration

Set environment variables before starting the process. Defaults are in `app/v2/__init__.py`.

| Variable | Purpose |
|---|---|
| `RAG_DOCUMENTS`, `RAG_STORAGE` | PDF folder and separate V2 index folder |
| `RAG_MODEL`, `RAG_VISION_MODEL` | Ollama text and vision model tags |
| `RAG_EMBED_MODEL`, `RAG_RERANK_MODEL` | Embedding and cross-encoder model names |
| `TESSDATA_PREFIX` | Directory containing language files such as `eng.traineddata`. V2 also checks `data/tessdata/` and local installations. |
| `RAG_OCR_LANGUAGE` | Tesseract language code, default `eng`. Supply the matching language data. |
| `RAG_CHUNK_WORDS` | Child chunk target, default 165 words |
| `RAG_RERANK_LIMIT` | Candidates for reranking, default 12 |
| `RAG_CONTEXT_CHARS` | Text budget before prompt formatting, default 14500 |

For a machine with cached Hugging Face models, set `$env:HF_HUB_OFFLINE='1'` to avoid online model checks.

## Evaluation

The included question file uses a fictional example. To try the benchmark, create a one-page PDF called `example.pdf` containing the sentence “The workshop starts at 10 AM.” Upload it in Streamlit, then run the following command.

```powershell
.\.venv\Scripts\python.exe app/benchmark.py
```

Replace the example with your own questions for meaningful results. Use `--questions private_eval/questions.json` and keep source material outside version control. Reports go to `benchmark_output/v2/`. The grader uses regular expressions and reports latency, answer pass rates, and retrieval metrics. Review results manually for completeness.

Direct field matches bypass vector ranking. Their evidence appears in the context and citations. Candidate hit rates in the report count empty candidate lists as misses, so interpret these separately from answer accuracy.

### Previously unseen layouts

Put new PDFs in an independent folder. Prepare a JSON list of questions following the structure in `app/benchmark_questions.json`. Set each `source` to the exact filename and add a `layout` label such as `two_column`, `scanned`, `merged_headers` or `multi_page_table`. Use PDF page numbers starting at 1. Include answerable questions with references, evidence and required regular expression groups, and unanswerable questions. Keep these PDFs out of the development library. The example below assumes those inputs exist.

```powershell
.\.venv\Scripts\python.exe app/benchmark.py --corpus private_eval/pdfs --questions private_eval/questions.json --out benchmark_output/unseen
```

This creates an isolated index under the report directory, rejects exact copies of development PDFs by content hash and reports accuracy and latency by layout. Check the TXT report and JSON evidence manually because the grader uses pattern matching. Candidate recall depends on how many results were returned. Table operations can use additional rows beyond the initial shortlist.

## Project files

- `app/rag_v2.py` handles retrieval, context expansion, model calls, evidence checks and fallback.
- `app/v2/layout.py` handles parsing, OCR, vision and chunking.
- `app/v2/index.py` manages document versions and the Chroma snapshot.
- `app/v2/tables.py` plans and executes constrained table operations.
- `app/v2/structured.py` resolves explicit fields and page-scoped calculations.
- `app/v2/passages.py` assembles related passages and table cells.
- `app/streamlit_app.py` provides the upload and chat interface.
- `app/benchmark.py` produces TXT, Markdown, JSON and CSV reports.

## Privacy

Keep PDFs, indexes, caches, benchmark reports and credentials private. Reports include questions and generated answers. Source excerpts are withheld unless `RAG_REPORT_EXCERPTS=1`.
