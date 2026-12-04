# MID Construction Group — Practical Skills Assessment

## Context
- Role: Data Scientist – AI Training & Dataset Engineering. Domain: construction
  (specs, RFIs, safety/OSHA, BOQ, change orders, drawings).
- 2-hour timed task, then 30-min presentation with screen sharing. I must explain every line.
- The interviewer's instructions always override this file.

## Environment (facts — don't assume otherwise)
- Windows 11, PowerShell, Python 3.12, venv in `.venv`, install with `uv pip install`.
- CPU only (torch CPU build). No local GPU → any fine-tuning goes in a Colab/Kaggle T4
  notebook (4-bit, fp16, Qwen2.5-0.5B/1.5B, MAX_STEPS switch). Local = data, RAG, eval.
- Keys in `.env` (OPENAI_API_KEY, ANTHROPIC_API_KEY, HF_TOKEN), loaded via python-dotenv.

## Default stack (use these unless I say otherwise; ask before adding packages)
- Data: pandas. Validation: pydantic. Fuzzy dedup: rapidfuzz.
- LLM calls in code: OpenAI `gpt-4.1-mini`, temperature 0, responses cached to disk.
- Embeddings: `BAAI/bge-small-en-v1.5` (sentence-transformers). Keyword: rank-bm25.
- Vector store: FAISS (in-memory). Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Plain Python first; use LangChain only if it clearly saves time.
- No UI/API (Streamlit, FastAPI) unless the task asks for it.

## Workflow (follow strictly)
1. Clarify: ask ≤3 questions if ambiguous; otherwise state assumptions.
2. Plan, then STOP: numbered steps (5–8) with time estimate, files to create, and the final
   deliverable. Wait for my "go".
3. One step at a time. A step is DONE only when: code runs without error, key output is
   shown (shape / metric / 3 sample rows), and README.md + REPORT.md are updated.
4. Baseline end-to-end first; improvements only after the baseline is measured.
5. Any LLM/API loop: run on 10–20 rows first, show results and estimated cost/time, then ask.
6. After each DONE step: `git add -A && git commit -m "<step>: <result>"`.
7. If a step overruns its estimate, stop and propose a simpler option.
8. Scope guard: don't add features, files or refactors I didn't ask for — suggest them instead.

## Code standards
- Simple, readable: small functions, clear names, no unnecessary classes or config systems.
- Efficient: vectorised pandas, batched calls, cached embeddings/LLM outputs.
- Reproducible: seed 42; notebook runs top-to-bottom (Restart & Run All).
- Comments only for non-obvious *why*. One-line docstrings.
- Validate data before use: shape, nulls, duplicates, label balance, train/test leakage.
- Never modify `data/` (raw inputs). Write results to `outputs/`.
- Never print, log or open `.env` or any key — my screen is shared.

## Structure (create only what's needed)
`data/` raw inputs · `notebooks/` main notebook · `src/` helpers only if reused ·
`outputs/figures/`, `outputs/tables/` · `README.md` · `REPORT.md`

## README.md — task summary, how to run, structure, assumptions.

## REPORT.md (my presentation — keep updated after every step)
1. Problem & goal (business terms) 2. Assumptions 3. Approach (pipeline)
4. Data findings (before/after table) 5. Results (metrics table, per-category)
6. Error analysis (top failure types + real examples) 7. Recommendations & next steps
8. Five talking points + likely interviewer questions with short answers.
Only real numbers from outputs — never invent results; write "not measured" if needed.

## Communication
- Short answers. *Why* in 1–2 lines so I can repeat it. Be honest; don't flatter.