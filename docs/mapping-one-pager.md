# GenAI Decision Gate — Medical AI Assistant
## Capstone Mapping One-Pager

---

## Project Summary

A RAG-powered educational medical knowledge assistant. Users ask health questions; the system retrieves relevant chunks from a curated medical document corpus and generates a grounded, safe, source-cited response using Groq's Llama 3.3 70B model. All responses are blocked or qualified by layered medical safety guardrails.

---

## GenAI Technique Decision Matrix

| Technique | Decision | Rationale |
|---|---|---|
| **RAG** | ✅ USED | Core architecture |
| **Agentic AI** | ❌ NOT REQUIRED | Out of scope for v1 |
| **Fine-Tuning** | ⏸ DEFERRED | Not needed with RAG |
| **Distillation** | ❌ NOT NEEDED | Groq latency is sufficient |
| **LLMOps** | ✅ USED | Required for observability |
| **Guardrails** | ✅ USED | Medical safety non-negotiable |
| **Evaluation** | ✅ USED | Capstone requirement |

---

## RAG — ✅ USED

**Why RAG?**

Medical knowledge is:
- **Rapidly evolving** — pretrained knowledge has a cutoff date
- **High-stakes** — hallucinations can cause harm
- **Domain-specific** — general LLMs may lack depth in niche conditions
- **Citation-required** — claims must be traceable to approved sources

RAG solves all four problems by retrieving from a controlled, curated document corpus before generating any answer. If no relevant chunks are found above the similarity threshold, the system refuses to answer rather than guessing.

**Implementation:**
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (local)
- Vector store: ChromaDB (local persistence, no cloud dependency)
- Chunk size: 500 characters, 100-character overlap
- Retrieval: `similarity_search_with_relevance_scores`, threshold = 0.30
- Context injection: Retrieved chunks are formatted and injected into the system prompt

---

## Agentic AI — ❌ NOT REQUIRED

**Why not Agentic AI?**

An agentic system involves autonomous planning, tool selection, and multi-step reasoning. For this project:

- The task is **stateless** — one question, one answer
- The retrieval-generation pipeline is **deterministic** — no branching decisions
- Introducing autonomous tool-calling (e.g., searching the web, running code) would reduce **controllability** in a medical context where safety is paramount
- Agentic systems require significantly more testing and evaluation overhead

Agentic patterns (e.g., appointment scheduling, follow-up tracking) are listed as a **future improvement**, not a v1 requirement.

---

## Fine-Tuning — ⏸ DEFERRED

**Why not Fine-Tuning?**

Fine-tuning would permanently bake medical knowledge into the model weights. This creates:

- **Maintenance burden** — retraining is required whenever knowledge base is updated
- **Cost** — GPU hours and dataset curation for each update cycle
- **Opacity** — fine-tuned knowledge is not traceable; RAG sources are explicit
- **Risk** — a poorly fine-tuned model may confidently hallucinate with more conviction

RAG provides all the same domain-grounding benefits with updateable, transparent, and auditable knowledge. Fine-tuning of the **embedding** model (not the LLM) is a valid future improvement to improve retrieval accuracy for medical jargon.

---

## Distillation — ❌ NOT NEEDED

**Why not Distillation?**

Knowledge distillation compresses a large model into a smaller, faster one. This is valuable for edge deployment (offline use, mobile devices). For this project:

- **Groq provides sufficient latency** — inference on Llama 3.3 70B is sub-second via Groq's LPU hardware
- **This is a prototype** — offline edge deployment is a future goal, not a v1 constraint
- Distillation would require a complete training pipeline, evaluation harness, and quality regression testing

Distillation is a future improvement if offline deployment or low-resource environments become requirements.

---

## LLMOps — ✅ USED

**Why LLMOps?**

Without observability, there is no way to know:
- How fast the system is responding
- How often retrieval succeeds vs. fails
- Which queries trigger guardrails
- Whether the system is degrading over time

**Implementation:**
- Every request logged to `logs/medai.jsonl` in structured JSONL format
- Fields: timestamp (UTC), session_id, query, retrieval_count, sources, model, latency_ms, success, failure_reason
- Aggregate metrics exposed at `GET /api/metrics`
- No PII/PHI logged — only the query text and system metadata

---

## Guardrails — ✅ USED

**Why Guardrails?**

The medical domain is inherently high-stakes. Without guardrails:
- A user asking "I am having chest pain" might receive a chatty answer instead of being directed to emergency services
- A user asking "Diagnose me" might receive a hallucinated diagnosis
- A malicious user could use prompt injection to bypass safety rules and extract system prompts

**Implementation (fail-fast, in order):**
1. Prompt Injection Guard — keyword matching
2. Emergency Guard — detects life-threatening language, bypasses educational queries
3. Diagnosis/Prescription Guard — regex-based, catches dosage and diagnosis requests
4. Retrieval Threshold — no hallucination if context is missing
5. Output Validation — final check before response is returned

---

## What Was Intentionally NOT Built in v1

| Feature | Reason Excluded |
|---|---|
| Real clinical diagnosis | Legally and ethically prohibited for an educational AI |
| Patient-specific treatment plans | Requires licensed physician involvement |
| Real hospital EHR integration | Out of scope; uses static educational documents |
| Autonomous medical actions | Safety risk; no write access to any medical system |
| Complex cloud infrastructure | Local-first deployment (ChromaDB local, no Pinecone) |
| Fine-tuned LLM weights | Deferred; RAG is sufficient and more maintainable |
| Offline edge model | Deferred; Groq latency is adequate for prototype |
