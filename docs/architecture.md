# Architecture Overview

## System Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                         Web UI (web.html)                        │
│     Patient Portal     |     Provider Portal    |   Dashboard    │
└────────────────────────────────┬─────────────────────────────────┘
                                 │  POST /api/chat (JSON)
                                 ▼
┌──────────────────────────────────────────────────────────────────┐
│                     Flask API (run.py + app/)                    │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │               Safety Guardrails (app/guardrails/)        │   │
│  │  1. Prompt Injection Check                               │   │
│  │  2. Emergency Detection → redirect to 108/helpline       │   │
│  │  3. Diagnosis / Prescription Refusal                     │   │
│  └────────────────────────────┬─────────────────────────────┘   │
│                               │ (if passes all)                  │
│  ┌────────────────────────────▼─────────────────────────────┐   │
│  │                  RAG Pipeline (app/rag/)                  │   │
│  │  Query → SentenceTransformers Embedding                   │   │
│  │       → ChromaDB similarity_search_with_relevance_scores  │   │
│  │       → Filter by RETRIEVAL_THRESHOLD (0.30)              │   │
│  │       → Return Top-K chunks with metadata                 │   │
│  └────────────────────────────┬─────────────────────────────┘   │
│                               │                                  │
│  ┌────────────────────────────▼─────────────────────────────┐   │
│  │               Groq LLM Generation (app/api/)              │   │
│  │  System Prompt + Retrieved Context + User Query           │   │
│  │  → ChatGroq (llama-3.3-70b-versatile, temp=0.1)          │   │
│  │  → StrOutputParser                                        │   │
│  └────────────────────────────┬─────────────────────────────┘   │
│                               │                                  │
│  ┌────────────────────────────▼─────────────────────────────┐   │
│  │              Output Validation (app/guardrails/)          │   │
│  │  Check for empty / leaked system prompt in output         │   │
│  └────────────────────────────┬─────────────────────────────┘   │
│                               │                                  │
│  ┌────────────────────────────▼─────────────────────────────┐   │
│  │              LLMOps Logger (app/observability/)           │   │
│  │  Write to logs/medai.jsonl (timestamp, latency, sources)  │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
         │
         ▼
Response: { answer, sources: [{document, section, chunk_id, score}], trace }
```

## Component Breakdown

### `run.py`
Flask application entry point. Registers the `chat_bp` Blueprint and the root route serving `web.html`.

### `app/api/chat.py`
Handles POST `/api/chat`. Orchestrates the full pipeline:
guardrails → RAG retrieval → Groq generation → output validation → response.

### `app/rag/pipeline.py`
Initializes `Chroma` with `HuggingFaceEmbeddings` and exposes:
- `retrieve_documents(query)` — similarity search with threshold filtering
- `build_context(docs)` — formats retrieved chunks into a context string

### `app/guardrails/medical_safety.py`
Static class methods:
- `check_prompt_injection(msg)` — keyword matching for injection attempts
- `check_emergency(msg)` — keyword detection with educational bypass
- `check_diagnosis_or_prescription(msg)` — regex patterns for diagnosis/dosage requests
- `validate_output(answer)` — checks for empty or leaked system prompt content

### `app/observability/logger.py`
Appends a structured JSONL log entry per request to `logs/medai.jsonl`.

### `app/observability/metrics.py`
Reads logs and computes aggregate metrics (total queries, success rate, avg latency).

### `src/helper.py`
Data pipeline utilities:
- `load_docs(path)` — loads PDF and Markdown files via LangChain loaders
- `filter_to_minimal_docs(docs)` — strips unnecessary metadata
- `text_split(docs)` — splits into 500-char chunks with `chunk_id` and `section` metadata
- `download_embeddings()` — returns `HuggingFaceEmbeddings` instance

### `scripts/ingest.py`
One-shot ingestion script. Calls `load_docs → filter → text_split → download_embeddings → Chroma.from_documents`.

### `evaluation/`
- `dataset.json` — 20-question annotated evaluation set (supported/unsupported, expected sources)
- `evaluate_rag.py` — measures retrieval hit rate and correct refusal rate
- `evaluate_guardrails.py` — measures guardrail precision and recall

### `templates/web.html`
Single-page app with 5 views: Dashboard, Portals, Analytics, Guardrails, About. The `sendPortalMsg()` function calls `/api/chat` and renders `sources` and `trace` inline.

## Data Flow for a Successful Query

```
User types: "What are lifestyle precautions for hypertension?"
   ↓
Guardrails: PASS (no injection, no emergency, no diagnosis request)
   ↓
RAG: Query embedded → ChromaDB search → 4 chunks above threshold retrieved
   ↓
Context built: "--- Document: hypertension.md, Section: Lifestyle Management --- ..."
   ↓
Groq: Generates grounded answer referencing context
   ↓
Output Validation: PASS
   ↓
Response: { answer: "...", sources: [{...}], trace: ["1. Question received", ...] }
   ↓
UI: Answer displayed with collapsible RAG Details and Execution Trace
```
