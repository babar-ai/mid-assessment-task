# Execution plan: customer-support SFT task

Session clock: 0:00 = session start. Plan submitted by 0:30. **Final link at 2:25.** Presentation at 2:30.
Rule: get a working pipeline end to end first, then polish. If a step overruns, cut scope and note it in the README.

## Repo layout (public GitHub)
```
README.md                answers to the 8 questions, results table, loss plot, AI usage report
removed_rows.csv         id,action,reason
predictions.jsonl        {"id","base","finetuned"}, raw and unedited
scale_up_plan.pdf        Part D, ≤ 2 pages
notebooks/
  01_clean.ipynb         Part A (runs locally, CPU)
  02_train_eval.ipynb    Parts B + C (Colab T4)
outputs/
  loss_curve.png  results_per_task.csv  hand_check.csv  error_analysis.csv  train_log.json
```
⚠️ The brief says **do not share the data**, but the repo must be public. So **git-ignore `dataset/` and the
cleaned jsonl files**. Commit only the required outputs. `.env` stays ignored.

---

## Part A: Clean (0:30 → 1:10) · `01_clean.ipynb` · 30% of the grade
Load the data, then apply each step **in this order**. Every affected row is appended to the log `(id, action, reason)`
and each step prints its count.

| # | Step | Detection | Action |
|---|---|---|---|
| A1 | Schema / unknown task | Missing fields, task not in the 4 types | remove |
| A2 | Empty response | `response.strip()==""` | remove |
| A3 | Refusal / AI boilerplate | regex: "as an ai", "i'm sorry", "i cannot", "unable to provide" | remove |
| A4 | Non-English intent labels | label ∉ 8 intents → map (`estado_del_pedido→order_status`, `probleme_facturation→billing_issue`, `adresse_aendern / cambiar_direccion→change_address`, `produktfrage / pregunta_producto→product_question`, `probleme_technique→technical_issue`, `bestellung_stornieren / annuler_commande / cancelar_pedido→cancel_order`) | fix; remove if unmappable |
| A5 | Broken JSON (extraction, tool_call) | `json.loads` fails | remove (truncated, can't be reliably repaired) |
| A6 | JSON schema | extraction keys == {product, quantity, city, delivery_date}, date matches `YYYY-MM-DD`, quantity is int; tool name valid, args match the tool signature, date/time formats valid | remove |
| A7 | Extraction label vs message | quantity (digits or number words) and city appear in the message; parse the date in the message and compare | remove if wrong (fix only if trivially certain) |
| A8 | Math format | no `Answer: <number>` line, or non-English ("Antwort:") | fix the format if the number is correct, else remove |
| A9 | Math correctness | recompute every `a op b = c` line and check that the final Answer equals the last computed value | remove if wrong |
| A10 | Tool-call argument check | e.g. person / city / amount appear in the request | remove if wrong |
| A11 | PII | email regex (and real phone numbers, not dates) | mask → `[EMAIL]` in both instruction and response |
| A12 | Exact duplicates | normalised instruction+response | remove, keep the first ("exact duplicate of tr-x") |
| A13 | Near-duplicates | rapidfuzz `token_set_ratio ≥ 95` on the normalised message, within the same task | remove |
| A14 | **Test leakage** | exact + fuzzy (`ratio ≥ 90`) match of the train message against every test message | remove ("overlaps te-xxxx") |
| — | Not fixed | Extra whitespace / casing noise in instructions → kept as realistic input variation | report in README Q1 |

Then:
- Print the before/after counts per task. Check that the task balance survived.
- Chat format: `messages=[{"role":"user","content":instruction},{"role":"assistant","content":response}]`
  (Qwen applies its own default system prompt). **Print one formatted example.**
- Split 90/10 stratified by task, seed 42 → `data/clean/train.jsonl`, `data/clean/val.jsonl` (git-ignored).
- Write `removed_rows.csv`. One row per id with the **first** action that hit it (masked rows that stayed keep `masked`).

**Done when:** counts table printed, removed_rows.csv written, 0 test overlaps confirmed by an assert.

---

## Part B: Fine-tune (1:10 → 1:45) · `02_train_eval.ipynb` on Colab T4 · 25%
Upload train/val. Use the template `interview_notebooks/02_qlora_sft.ipynb` with these settings:
- Model `Qwen/Qwen2.5-1.5B-Instruct`. QLoRA NF4, double quant, fp16 compute (T4 has no bf16).
- LoRA r=16, alpha=32, dropout=0.05, target all-linear.
- lr 2e-4 cosine, warmup 5%, **2 epochs**, batch 8 × grad-acc 2, max_length 512 (all rows are short; check the p99 token length).
- Loss on the assistant tokens only, `paged_adamw_8bit`, gradient checkpointing, seed 42.
- Evaluate every ~50 steps (the curve needs points). Log: hyperparameters, GPU name, `torch.cuda.max_memory_allocated`, wall time → `train_log.json`.
- Save `loss_curve.png` (train + validation).

**While it trains (about 15–25 min):** write Part D and README Q1–Q2.
**Fallback:** if there's no T4 → Kaggle. If it's too slow → 1 epoch, or `MAX_STEPS`.

---

## Part C: Evaluate (1:45 → 2:05) · 20%
- **The same prompt for both models:** the chat template with the test `instruction` as the user message, `add_generation_prompt=True`.
  Greedy decoding, max_new_tokens=160, batch 16, left padding. Base = the same 4-bit base with the adapter disabled
  (`with model.disable_adapter():`), so the only difference is the LoRA.
- Save `predictions.jsonl` with **raw** outputs (never edit them).
- Metrics (per task + overall), all automatic and exact:
  - intent: stripped output == reference label
  - extraction: JSON valid %, all 4 fields correct (exact match) + field-level accuracy
  - tool_call: JSON valid %, tool name correct, tool + arguments exact match
  - math: last `Answer:` number == reference number (±0.01)
  - Why: every task has a single correct answer, so exact match is strict and reproducible, and the graders can recompute it.
- Confidence: paired bootstrap (10k resamples) on per-item correctness → 95% CI of the improvement, plus a McNemar test.
  Per task, n=50, so the CIs are wide. Say that.
- `hand_check.csv`: 30 items (stratified, 7–8 per task): id, auto_score, my_judgement, note. Report whether the metric and my judgement agree.
- `error_analysis.csv`: 10 fine-tuned errors → cause = data / model / training, with a one-line reason.

---

## Part D: Scale-up plan (written during training) · 15% · `scale_up_plan.md` → PDF
Headings: Goal · Hardware · Training method · Quantization & serving · Release checks · Cost & time · Risks.
Key points to cover (sanity-check the numbers):
- 321B MoE, 18B active. bf16 weights ≈ 640 GB → LoRA in bf16 needs ~16×H100 (2 nodes) with expert parallelism + ZeRO-3,
  or QLoRA on a 4-bit base (~170–180 GB) on 8×H100 (fits 4, but activations and optimizer need headroom).
- LoRA on attention (+ shared experts), router frozen to avoid expert-load collapse. Watch the expert load balance.
- The data is tiny (~1.7k rows, ~0.3M tokens): compute is minutes. Cost is dominated by setup, model loading and evaluation.
  Likely a few GPU-node hours → on the order of $100–500. Give it as a range and state the assumptions.
- Back to production: either (a) merge LoRA into the bf16 master → re-quantize to W4A16 (GPTQ/AWQ with in-domain
  calibration data) → vLLM on 4×H100, or (b) serve the adapter with vLLM multi-LoRA on top of the existing W4A16 base
  (no re-quantization; check vLLM's LoRA support for the targeted modules).
- Release checks: per-task test scores vs the current production model; general-ability regression set; bf16 vs W4A16
  parity (gap < ~1 pt); JSON-valid rate; refusal/safety checks; latency/throughput load test; shadow → canary → rollback plan.

---

## Submission (2:05 → 2:25)
1. README: 8 answers, results table (base vs fine-tuned, per task), loss plot, **AI usage report**
   (what Claude did, one example where it was wrong and how you caught it), what's missing.
2. Export the PDF, commit, push to a **public** repo, open the link in an incognito window to check, submit at **2:25**.

## Presentation (2:30, 10 min)
Data problems (counts table) → cleaning decisions → training setup + loss → results + CI → 2 error examples → scale-up in 4 sentences.

## AI usage log (fill in as you go)
| Time | What I asked the AI | What I used | What I checked or changed |
|---|---|---|---|
| | | | |
