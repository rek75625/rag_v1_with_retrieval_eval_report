# rag_v1_with_retrieval_eval_report

# Simple Citation-Backed RAG with Gemini

A beginner-friendly Retrieval-Augmented Generation (RAG) system built with Python and the Google GenAI SDK (`google-genai`). It answers questions strictly from your local `.txt` and `.md` documents, cites exact source chunks, refuses unanswerable questions, and includes an evaluation script to compare chunking strategies.

## Project Structure

```text
.
├── ask.py                          # Main CLI script to index docs and ask questions
├── eval.py                         # Evaluation script comparing v0 vs v1 retrieval setups
├── golden.json                     # Test questions, expected sources, and ground-truth answers
├── vector_store.json               # Auto-generated local embeddings cache
├── eval_report.txt                 # Auto-generated evaluation summary
├── examples.md                     # Sample CLI runs (grounded answers + refusals)
└── docs/
    ├── citation_rag_res_schema.py  # Pydantic schema for structured answers & citations
    └── *.txt / *.md                # Your knowledge base documents
```

## Setup

1. **Install dependencies:**
   ```bash
   uv add google-genai pydantic numpy python-dotenv
   ```
   *(Or with pip: `pip install google-genai pydantic numpy python-dotenv`)*

2. **Add your Gemini API key:**
   Create a `.env` file in the root folder:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Add documents:**
   Place your `.txt` or `.md` files inside the `docs/` folder.

## Usage

### Ask a Question
Run `ask.py` with any question in quotes. On the first run, it automatically chunks and embeds your documents into `vector_store.json`.

```bash
uv run ask.py "What is the refund policy?"
```

*(Note: If you add or edit files in `docs/`, delete `vector_store.json` so it rebuilds on the next run.)*

### Run Evaluation (v0 vs v1)
Compare baseline chunking (`800` chars) against smaller title-prefixed chunks (`400` chars + filename) using `golden.json`:

```bash
uv run eval.py
```

Results print live in the terminal and save to `eval_report.txt`.

## Models Used
* **Embeddings:** `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` & `RETRIEVAL_QUERY`)
* **Generation & Grading:** `gemini-2.5-flash-lite` (`temperature=0.0` with structured JSON output)

