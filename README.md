# Fine-tuning Qwen2.5-1.5B for a customer-support assistant: dataset cleaning, LoRA training and evaluation

## Accuracy at a glance
Exact-match accuracy on all 200 test items: the answer must be correct and in the required format.

| Task | Fine-tuned | Base model |
|---|---|---|
| extraction | **100%** (50/50) | 0% |
| intent | **100%** (50/50) | 82% |
| math | **94%** (47/50) | 20% |
| tool_call | **100%** (50/50) | 86% |
| **Overall** | **98.5%** (197/200), 95% CI 96–100% | **47%** (94/200) |

- With lenient scoring, which forgives the format, the fine-tuned model stays at 98.5% and the base model rises to 76%.
- All 3 fine-tuned errors are math answers with one wrong multiplication, e.g. 12 × 191 = 2,304 instead of 2,292.
- Full breakdown: [Results](#results-base-vs-fine-tuned-200-test-items) and [Q5](#5-did-fine-tuning-help).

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

**Status:** all four parts are done.

## Key findings in plain words
1. **The raw data was 18% broken.** 360 of the 2,000 rows were removed; 73 more had a wrong label we could recompute and fix, and 60 had personal data that we masked. Problems ranged from obvious (empty answers, refusals, half-written JSON) to hidden (a wrong date, a swapped tool, a wrong sum).
2. **Fine-tuning works very well here:** 47% → **98.5%** correct on the 200 test items. The fine-tuned model got 197 of 200 right.
3. **Most of the base model's failures were about format, not knowledge.** It wrapped JSON in code blocks, wrote long explanations instead of `Answer: <number>`, and wrote "headsets" where the data expects "headset". Fine-tuning taught the house style.
4. **Fine-tuning also fixed real content errors.** Even when we forgive the format (lenient scoring), the base model is at 76% against 98.5% for the fine-tuned one. Examples: it confused "charged twice" (billing) with refund, and wrote "SAUDI RYALS" instead of the code `SAR`.
5. **The model learned fast.** The best checkpoint was at step 80, before the end of epoch 1. Epochs 2 and 3 added nothing.
6. **The 3 remaining mistakes are all arithmetic slips**, e.g. 12 × 191 = 2,304 instead of 2,292. A 1.5B model sometimes miscalculates one multiplication; the format and the method were right.
7. **Caveat:** the test set uses the same templates as the training data, so 98.5% shows the model learned *these* tasks. It does not prove it will handle messy real customer messages equally well.

## Results (base vs fine-tuned, 200 test items)
| Task | n | Base (strict) | Fine-tuned (strict) | Base (lenient) | Fine-tuned (lenient) | McNemar p |
|---|---|---|---|---|---|---|
| extraction | 50 | 0% [0.00, 0.00] | **100%** [1.00, 1.00] | 42% | 100% | 1.8e-15 |
| intent | 50 | 82% [0.70, 0.92] | **100%** [1.00, 1.00] | 82% | 100% | 0.0039 |
| math | 50 | 20% [0.10, 0.32] | **94%** [0.86, 1.00] | 84% | 94% | 1.5e-11 |
| tool_call | 50 | 86% [0.76, 0.94] | **100%** [1.00, 1.00] | 94% | 100% | 0.016 |
| **ALL** | 200 | **47%** [0.40, 0.54] | **98.5%** [0.96, 1.00] | 76% | 98.5% | 2.0e-31 |

How to read the table:
- **Strict** means the answer must be in the exact format the instruction asked for.
- **Lenient** first pulls the answer out of extra text or a code block, then checks it.
- The brackets are 95% confidence intervals.
- The McNemar p-value tests whether the improvement could be chance. Every task has p < 0.05.

There are no items the base model got right and the fine-tuned model got wrong. The fine-tuned model alone was right on 103 items. Source files: `outputs/tables/results.csv` and `predictions.jsonl`.

![Training and validation loss](outputs/figures/loss.png)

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
predictions.jsonl                  raw outputs of both models on the 200 test items (unedited)
scale_up_plan.pdf (+ .md source)   Part D, 2 pages
outputs/tables/                    cleaning_steps.csv, results tables, hand_check.csv, finetuned_errors.csv
outputs/figures/                   loss.png
outputs/results/                   train_config.json, loss_log.csv (from Colab)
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

**Measured on the run** (`outputs/results/train_config.json`):

| | |
|---|---|
| GPU | Tesla T4, 16 GB |
| Peak GPU memory | 12.0 GB |
| Training time | 10.0 min |
| Steps | 279 (3 epochs × 93), 14 warmup steps |
| Trainable parameters | 18.5M of 1.56B (1.2%) |
| Best checkpoint | step 80, validation loss 0.0042 |
| Library versions | torch 2.14.1, transformers 5.24.0, peft 0.22.0 |

## 4. Loss curves
The plot is at the top of this README; the numbers are in `outputs/results/loss_log.csv`.

- **Very fast learning.** Training loss fell from 0.33 to about 0.01 within 40 steps, less than half an epoch. The tasks follow fixed templates, so once the model learns the output format there is little left to learn.
- **Validation loss was lowest at step 80 (0.0042).** After that it stayed flat between 0.0045 and 0.0057, while training loss kept falling to about 0.001.
- **Overfitting:** there is a small sign of it. Training loss keeps improving but validation loss doesn't, and rises slightly. The gap is tiny, and because the best checkpoint (step 80) was kept automatically, the final model is not the overfitted one.
- **What I'd change:** train 1 epoch, or use early stopping. Epochs 2 and 3 cost about 6 of the 10 minutes and added nothing.
- **Caution:** a validation loss this low partly reflects how similar the validation rows are to the training rows. The real proof is the separate test set (Q5).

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

**Yes, fine-tuning helped: 47% → 98.5% overall (strict), and 76% → 98.5% even with lenient scoring.**

**How confident am I that the difference is real?** Very confident:
- The 95% intervals don't overlap: base [40%, 54%], fine-tuned [96%, 100%].
- McNemar's test: p = 2 × 10⁻³¹ overall, and p < 0.05 for every task.
- The base model was never right where the fine-tuned model was wrong.

**Where the gain came from:**
| Task | Base model's main problem | After fine-tuning |
|---|---|---|
| extraction | 0% strict. All 50 answers wrapped in ```` ```json ````; 29 of 50 had a different product name, 27 of them just the plural ("headsets" instead of "headset") | 100% |
| math | 20% strict. Long free-text explanations with no `Answer:` line, though the numbers were often right (84% lenient) | 94% |
| intent | 82%. 9 label confusions, e.g. "charged twice" labelled `refund_request` instead of `billing_issue` | 100% |
| tool_call | 86%. Code fences (4), and currency names instead of ISO codes (3), e.g. `"SAUDI RYALS"` or `"SRD"` instead of `SAR` | 100% |

**Hand check (30 answers, `outputs/tables/hand_check.csv`):**
- A stratified sample: 7–8 per task, half base and half fine-tuned, seed 42.
- I read each one against the reference. The automatic score agreed on **30/30**.
- One nuance: 4 base extraction answers were "right in meaning" but wrong as exact matches, because of the plural product and the code block. Exact match is strict on purpose, because a downstream system needs the exact format.
- This check was done with AI assistance; see Q8.

**Limits of this result:**
- The test items share templates with the training data, so this measures in-distribution performance.
- 50 items per task is small.
- Greedy decoding was used, so the scores reflect one deterministic run.

## 6. Fine-tuned errors: data, model or training?
**The fine-tuned model made only 3 errors in 200 items, so I can't show 10.** All 3 are listed in `outputs/tables/finetuned_errors.csv`:

| id | Question | Model's working | Correct | Cause |
|---|---|---|---|---|
| te-0045 | dinner 359 + 10% tip, split 3 | 359 × 1.10 = **404.90** → 134.97 | 394.90 → 131.63 | **model** |
| te-0047 | 12 headsets × 191, 15% off | 12 × 191 = **2304** → 1958.40 | 2292 → 1948.20 | **model** |
| te-0080 | dinner 112 + 12% tip, split 2 | 112 × 1.12 = **126.08** → 63.04 | 125.44 → 62.72 | **model** |

**Why "model":**
- In all 3 cases the format and the method are correct; only one multiplication is wrong, and the error carries through to the answer.
- A 1.5B model does arithmetic token by token and sometimes slips on 3-digit multiplications.

**It is not a data problem:** step 3.8 removed every training row with a wrong answer, so the model wasn't taught wrong sums.

**Part training choice:** the training data uses very short working (one line per step). That gives the model less room to compute than the base model's long step-by-step style. Even so, the fine-tuned model is more accurate (94% vs the base model's 84% lenient).

**Fix:** let the model call a calculator tool, or check the arithmetic after generation. This is cheaper than a bigger model.

**For a fuller picture of failure types, the base model's 106 errors fall into 4 groups:**

| Group | Example | Cause |
|---|---|---|
| Wrong output format | code fences; free-text math | the base model doesn't know the required style; **fixed by training** |
| Data conventions it can't know | singular product names; ISO currency codes | these are labelling rules, not knowledge; **fixed by training** |
| Intent confusions | billing vs refund; "phone number" → `change_address` | similar categories; **fixed by training** |
| Arithmetic slips | the 3 above | **model** capacity; **not fixed** |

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
- A first pass over the 30 hand-check answers and the error causes, which I then reviewed.
- Fixing two Colab errors from the newer `transformers` 5.x: `warmup_ratio` had been removed, and re-running the cell must not attach LoRA twice.

Every cleaning rule, fix and number in this README was checked by me against the notebook output and samples of real rows.

**Where AI changed the result most:** the audit. Writing a validator per task that recomputes the correct answer surfaced label errors that profiling alone does not show: swapped tools, 12/24-hour time conversion errors, day/month swaps and wrong math. This changed the plan from "drop bad-looking rows" to "fix what can be recomputed, remove the rest".

**Where the AI output was wrong or not good enough, and what I changed:**
- **Its first audit over-counted errors.** It flagged 95 wrong dates; there were really 10. The cause was that it parsed ISO dates (`2026-02-09`) as day-first. I noticed because the flagged examples looked correct when I read them. Fixed by parsing ISO dates as-is.
- **Its first cleaning run removed 6 valid rows.** They had Spanish JSON keys (`producto`, `cantidad`) that the AI's key-renaming map didn't cover. I found them by reading the rows removed in step 3.6b. Added the Spanish keys, so they are now fixed instead of removed (fixed count 67 → 73).
- **Its fuzzy duplicate matching over-matched.** Templated messages with different numbers scored ~95% similar. I added the "same numbers" rule and checked sample pairs by hand.
- **Its notebook crashed when cells ran out of order** in VS Code: a fix step assumed invalid JSON had already been removed. Fixed by making every step skip invalid JSON safely. Results unchanged.
