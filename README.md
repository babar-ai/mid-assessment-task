# Fine-tuning Qwen2.5-1.5B for a customer-support assistant: dataset cleaning, LoRA training and evaluation

## Task summary
`raw_train.jsonl` has 2,000 uncleaned training rows for a customer-support assistant. Each row is one of four tasks:

| task | the model must output |
|---|---|
| `intent` | one of 8 intent labels |
| `extraction` | JSON with `product`, `quantity`, `city`, `delivery_date` |
| `tool_call` | JSON `{"tool": ..., "arguments": {...}}` for one of 4 tools |
| `math` | short working, then `Answer: <number>` |

The work had four parts:

- **A.** Clean the data and log every change in `removed_rows.csv`.
- **B.** Fine-tune Qwen2.5-1.5B-Instruct with LoRA on a free Colab T4.
- **C.** Compare the base and fine-tuned models on the 200 items in `test.jsonl`.
- **D.** Plan how to do the same on GLM-5.3-Flash, a 321B mixture-of-experts model.

**Status:** Part A done · Part B notebook ready, Colab run *pending* · Part C scoring notebook ready, results *pending* · Part D done.

## Results (base vs fine-tuned, 200 test items)
*Pending: filled in from `notebooks/03_evaluate.ipynb` once the Colab run finishes.*

## How to run
Use Python 3.12. `dataset/` must contain `raw_train.jsonl` and `test.jsonl`; it is not in the repo because the task data must not be shared.

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

| Step | Where | Notebook | Produces |
|---|---|---|---|
| 1. Clean | local CPU | `notebooks/01_clean.ipynb` (Restart & Run All) | `removed_rows.csv`, `outputs/tables/cleaning_steps.csv`, `outputs/data/{train,val}.jsonl` |
| 2. Fine-tune + generate | Colab T4 | `notebooks/02_finetune_colab.ipynb`: upload `train.jsonl`, `val.jsonl`, `test.jsonl` | `results.zip`: predictions, loss log/plot, training config |
| 3. Evaluate | local CPU | `notebooks/03_evaluate.ipynb` (after unzipping into `outputs/results/`) | results tables, hand-check sheet, error sheet, `predictions.jsonl` |

Every random step uses seed 42: the train/validation split, LoRA initialisation, data order and bootstrap.

## Repository structure
```
notebooks/01_clean.ipynb           Part A: cleaning, chat template, train/val split
notebooks/02_finetune_colab.ipynb  Parts B+C: base generation, LoRA training, fine-tuned generation (GPU)
notebooks/03_evaluate.ipynb        Part C: scoring, confidence intervals, hand check, error list
removed_rows.csv                   every removed / fixed / masked row: id,action,reason
predictions.jsonl                  raw outputs of both models on the 200 test items (pending)
scale_up_plan.pdf (+ .md source)   Part D, 2 pages
outputs/tables/                    cleaning_steps.csv, results tables, hand_check.csv, finetuned_errors.csv
outputs/figures/                   loss.png (pending)
```

## Assumptions
- **Fix only when certain.** A label is fixed only when the correct value can be recomputed from the instruction itself (dates, quantities, times, currency codes, tool names). Otherwise the row is removed.
- **Slash dates are day-first.** In 120 of 122 rows the labels read `14/07/2026` as 14 July, so that convention is taken as correct.
- **The test set is used for only two things:** removing overlapping training rows (by comparing messages) and the final scoring. No training, validation or model selection uses it.
- **The raw data and cleaned data are not in the public repo**, because the brief says not to share the data.

---

# Answers to the 8 questions

## 1. Problems found, how they were found, rows affected
**How they were found:**
1. Profiling: field types, nulls, task counts, response lengths.
2. Reading the fixed instruction template of each task.
3. Writing a validator per task that **recomputes the correct answer from the instruction** and compares it with the label. For example, the math answer is recomputed from the numbers in the problem, and the extraction date is parsed from the message.
4. Reading samples of every flagged group by hand before deciding fix or remove.

**Result:** 2,000 → **1,640 rows** (360 removed, 73 fixed, 60 masked). Re-running all validators on the cleaned data finds **0 remaining problems**.

| Step | Problem | How detected | Action | Rows |
|---|---|---|---|---|
| 3.1 | Leading/trailing whitespace in responses | `response != response.strip()` | fixed (strip) | 8 |
| 3.2 | Empty responses | empty string | removed | 15 |
| 3.3 | Refusals ("As an AI language model, I can't help…") | regex | removed: they teach the model to refuse valid requests | 15 |
| 3.4 | Truncated JSON (`{"product":"mechanical keyboard","quantity":46,`) | `json.loads` fails | removed: the full answer can't be recovered | 40 |
| 3.5 | Intent labels in French, German or Spanish (`adresse_aendern`, `cancelar_pedido`) | label not in the 8 allowed | fixed: 1-to-1 translation | 17 |
| 3.6 | JSON keys in French, German or Spanish (`produit`, `menge`, `cantidad`) | key set ≠ the 4 required keys | fixed: keys renamed, values unchanged | 17 |
| 3.7 | Math answers in German or French (`Die Antwort ist 652.`), mojibake (`La r�ponse`), or cut-off working | no `Answer:` line | removed | 36 |
| 3.8 | Math with a wrong final answer or arithmetic error (140 × 1.12 / 8 labelled 14.60 instead of 19.60) | answer recomputed from the problem's numbers | removed: the working text can't be trusted | 20 |
| 3.9 | Extraction quantity or date disagrees with the message ("four office chairs" → `quantity: 5`; date off by one day or day/month swapped) | parse the quantity and date from the message | fixed | 20 |
| 3.10 | Tool calls: tool name swapped but the other tool's arguments kept (9); 12/24-hour time wrong (`8:30 am` → `20:30`) (5); currency direction reversed (6) | expected tool from keywords; time, date, currency and order ID parsed from the request | fixed | 20 |
| 3.11 | Intent label contradicts a single clear keyword cue (a refund request labelled `technical_issue`) | keyword cues, only when exactly one intent's cue appears | removed: the true label isn't certain enough to relabel | 10 |
| 3.12 | Personal data in messages: 43 emails, 43 phone numbers, 28 contact names | regex | masked as `[EMAIL]`, `[PHONE]`, `[NAME]` | 60 |
| 3.13 | Training rows that also appear in `test.jsonl` | see Q2 | removed | 25 |
| 3.14 | Duplicates: 143 exact, 56 near | see Q2 | removed, keeping the first copy | 199 |

The 9 rows with two actions (e.g. fixed, then removed as a duplicate) appear once in `removed_rows.csv`, with the stronger action and both reasons.

**Rows per task**

| | raw | clean | train | val |
|---|---|---|---|---|
| extraction | 520 | 448 | 403 | 45 |
| intent | 502 | 410 | 369 | 41 |
| math | 506 | 380 | 342 | 38 |
| tool_call | 472 | 402 | 362 | 40 |

The split is 90/10, stratified by task, with seed 42.

**What I chose not to fix, and why**
- **Noise in the inputs:** 18 messages with double spaces, plus lowercase or no-punctuation variants. I kept them on purpose: real customers type like that, and the model should stay robust to it. Only the *labels* were cleaned.
- **Wrong math answers were removed, not regenerated.** I could recompute the final number but not trust a rewritten working text. 20 rows out of 506 is a small loss.
- **Suspected intent mislabels were removed, not relabelled.** The keyword cue shows the label is doubtful, not what the right label is.
- **Known limit:** the intent check only catches mislabels that have a clear keyword. More subtle wrong intents can remain.

## 2. Duplicates and train/test overlap
- **Matching key:** the message part of the instruction (the template is identical for all rows of a task), lowercased with spaces collapsed, compared **within the same task**.
- **Exact:** identical normalised message. This found 143 duplicates.
- **Near:** `rapidfuzz.fuzz.ratio ≥ 95` **and the same numbers in both messages.** The extra number check is needed because the data is templated: "Convert 400 SAR to PHP" and "Convert 500 SAR to PHP" are about 95% similar but are different examples. This found 56 more, e.g. the same message with or without "Hello," or a final period.
- **Test overlap:** the same matching against all 200 test messages, after masking personal data the same way. This removed 25 training rows (16 exact, 9 near).

**What it might miss**
- Paraphrases with different wording ("Where is my order?" vs "Has my package shipped?").
- Numbers written as words vs digits ("ten" vs "10").
- Duplicates across different templates.

**What it may over-match:** messages with no numbers that differ only in the city. For example, `tr-00991` "…talk to someone in **Manila**" was matched to `te-0021` "…in **Dhaka**". I kept these removals on purpose: for intent classification they are effectively the same example, so removing them is the safer choice for an honest test score.

## 3. Model and hyperparameter choices
| Setting | Value | Why |
|---|---|---|
| Base model | Qwen2.5-1.5B-Instruct | Recommended in the brief, strong at following instructions and producing JSON for its size, and fits LoRA in fp16 on a free T4 (16 GB) without 4-bit loading |
| Method | LoRA (not QLoRA) | The 1.5B model fits in fp16, so 4-bit loading would only cost quality and speed |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | 4 fixed-format tasks need little capacity. Alpha = 2 × rank is the usual scaling |
| LoRA layers | all linear layers | Learns output formats better than attention-only, at little extra cost |
| Learning rate | 2e-4, cosine decay, 5% warmup | The standard LoRA rate. Warmup avoids unstable early steps |
| Epochs | 3, keep the checkpoint with the best validation loss | The format is learned in 1–2 epochs. Keeping the best checkpoint guards against overfitting |
| Batch | 8 per device × 2 accumulation steps = 16 | About 92 steps per epoch, giving a readable loss curve |
| Context length | 512 | The longest cleaned example is 194 tokens, so nothing is cut off |
| Loss | reply tokens only (prompt masked with -100) | The prompt templates are identical, so training on them wastes capacity |
| Precision | fp16 base weights, fp32 LoRA weights, fp16 autocast | The T4 has no bf16. fp32 trainable weights avoid fp16 gradient errors |

**With twice the GPU memory:**
- Batch 16 without gradient accumulation.
- Try Qwen2.5-3B, or a full fine-tune of the 1.5B model, and compare each with this LoRA run on the same test set.

*Pending from the Colab run: GPU type, peak memory and training time (`train_config.json`).*

## 4. Loss curves
*Pending: `outputs/figures/loss.png` and the analysis of the training vs validation loss gap.*

## 5. Did fine-tuning help?
**Metric: exact match per task**, because every task has exactly one correct answer:

| Task | Correct when |
|---|---|
| intent | the output is the correct label |
| extraction / tool_call | the parsed JSON equals the reference JSON |
| math | the `Answer:` number equals the reference within ±0.01 |

- Text-overlap scores like BLEU or ROUGE were not used: they would reward near-misses like a wrong date.
- **Strict** scoring requires the exact requested format. **Lenient** scoring first extracts the answer, e.g. JSON inside a code block. Comparing the two separates *format* learning from *content* accuracy.
- Confidence comes from 95% bootstrap intervals and an exact McNemar test on the paired items.
- With 50 items per task, each per-task score has a margin of about ±13 points.

*Pending: scores.*

## 6. Ten fine-tuned errors: data, model or training?
*Pending: `outputs/tables/finetuned_errors.csv`, each error marked as data, model or training.*

## 7. Scale-up plan for GLM-5.3-Flash (summary of `scale_up_plan.pdf`)
1. First, measure the current 4-bit production model on the cleaned held-out set: a 321B model may need only a better prompt.
2. If fine-tuning is needed, train bf16 LoRA (rank 16–32) on the attention and shared layers, with the router and experts frozen. The weights alone are about 640 GB in bf16, so this needs one 8×H200 node; QLoRA on 4×H100 is the cheaper option.
3. Serve the adapter on the existing W4A16 build in vLLM. If quality drops more than 1 point, merge it into the bf16 weights and re-quantise with GPTQ/AWQ, using task-plus-general calibration data.
4. Release only after these checks pass, then roll out through shadow traffic and a 5% canary with rollback:
   - per-task exact match beats production, with confidence intervals
   - the 4-bit build stays within 1 point of the bf16 fine-tuned model
   - no regressions on general abilities
   - latency and throughput match today's build on 4×H100
5. Cost: about 120 GPU-hours (~$400–800) and 3–5 engineer-days.

## 8. AI usage report
**Tool:** Claude Code (Claude Opus 5.5) in VS Code.

**What it was used for:**
- Setting up the environment.
- The first audit of the raw data.
- Drafting the three notebooks and the scale-up plan.

Every cleaning rule, fix and number in this README was checked by me against the notebook output and samples of real rows.

**Where AI changed the result most:** the audit. Writing a validator per task that recomputes the correct answer surfaced label errors that profiling alone does not show: swapped tools, 12/24-hour time conversion errors, day/month swaps and wrong math. This changed the plan from "drop bad-looking rows" to "fix what can be recomputed, remove the rest".

**Where the AI output was wrong or not good enough, and what I changed:**
- **Its first audit over-counted errors.** It flagged 95 wrong dates; there were really 10. The cause was that it parsed ISO dates (`2026-02-09`) as day-first. I noticed because the flagged examples looked correct when I read them. Fixed by parsing ISO dates as-is.
- **Its first cleaning run removed 6 valid rows.** They had Spanish JSON keys (`producto`, `cantidad`) that the AI's key-renaming map didn't cover. I found them by reading the rows removed in step 3.6b. Added the Spanish keys, so they are now fixed instead of removed (fixed count 67 → 73).
- **Its fuzzy duplicate matching over-matched.** Templated messages with different numbers scored ~95% similar. I added the "same numbers" rule and checked sample pairs by hand.
- **Its notebook crashed when cells ran out of order** in VS Code: a fix step assumed invalid JSON had already been removed. Fixed by making every step skip invalid JSON safely. Results unchanged.
