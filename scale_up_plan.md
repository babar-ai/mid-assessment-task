# Scale-up plan: fine-tuning GLM-5.3-Flash (321B MoE, 18B active)

**Today:** the model runs in production as a 4-bit W4A16 build on vLLM with 4×H100 80 GB.
**Goal:** teach it the same four support tasks (intent, extraction, tool calls, math), then return it to that same serving setup with no loss in quality or speed.

## 1. First, check whether fine-tuning is needed
A 321B model may already do these tasks well with a good prompt and a few examples. Step 0 is to run the production build on the cleaned held-out set with the same exact-match scoring used in the 1.5B experiment. Fine-tune only if specific gaps remain, such as output format, date handling or tool arguments.

## 2. Data
- Use the same pipeline as the 1.5B run: validate each label against its input, drop bad rows, fix rows whose correct value can be recomputed, mask personal data, remove exact and near duplicates, and remove anything that overlaps the test set.
- About 1.6k clean rows is small. Add a slice (10–20%) of general instruction data so the model doesn't lose general abilities on other production traffic.
- Format with **GLM's own chat template**. Train on the reply only.

## 3. Hardware
| Item | Estimate |
|---|---|
| Weights in bf16 | 321B × 2 bytes ≈ **640 GB**. Doesn't fit on the 4×H100 serving node (320 GB) |
| LoRA adapter, gradients and optimizer | Under 1% of parameters, a few GB |
| Activations | Small: examples are about 200 tokens long |
| **Recommended** | **1 node of 8×H200 (1.1 TB)**, or 2 nodes of 8×H100 (1.3 TB), with FSDP or expert parallelism |
| Cheaper option | QLoRA on a 4-bit (NF4) base, about 180 GB, which fits on 4–8×H100. Slower, less mature support for MoE, and the 4-bit format used in training differs from the one used in serving |

## 4. Training method
- **LoRA in bf16** (rank 16–32) on the attention layers and any shared or dense expert layers.
- **Keep the router and the routed experts frozen.** Retraining the router can unbalance expert usage and invalidate the quantisation calibration. LoRA on every expert would also multiply the adapter size.
- **Settings:** learning rate about 1e-4, cosine decay, 1–2 epochs, fixed seed. Validation loss every N steps, keep the best checkpoint, and use early stopping. Bigger models overfit small data faster.
- **Monitoring:** track expert load balance and the training-vs-validation loss gap. Run 2–3 short sweeps over rank and learning rate.

## 5. Back to production: quantisation
Two options, measured on the **actual 4-bit build served by vLLM**:
1. **Serve the adapter on the existing 4-bit base** (vLLM can serve LoRA adapters): no re-quantisation and instant rollback. The risk is a small mismatch, because the adapter was trained on bf16 weights. Also confirm vLLM supports LoRA on this MoE + 4-bit combination.
2. **Merge the adapter into the bf16 weights, then re-quantise to W4A16** with GPTQ/AWQ (e.g. `llm-compressor`). Calibrate on about 512 samples mixing this task data with general production prompts. The result has the same format and speed as today's build.

Start with option 1. Use option 2 if quality drops more than 1 point compared with the bf16 fine-tuned model.

## 6. Checks before release
- **Task quality:** per-task exact match, JSON validity and tool-argument accuracy on a held-out set the model was never tuned on. Results must beat the current production model, with confidence intervals and a paired significance test.
- **Quantisation drop:** the 4-bit build stays within 1 point of the bf16 fine-tuned model.
- **No regressions:** a general-ability suite plus a replay of real production traffic. Check refusals and safety behaviour, and confirm the model keeps its other languages and formats.
- **Serving:** load test on 4×H100: time to first token, tokens per second, KV-cache memory and maximum concurrency must match the current build.
- **Rollout:** shadow traffic first, then a 5% canary with live monitoring of JSON errors, tool-call failures and complaints, then full release. Keep the previous weights for one-command rollback.

## 7. Rough cost and time
Assuming about $3 per H100-hour and $4 per H200-hour (cloud on-demand):

| Phase | GPU-hours | Cost |
|---|---|---|
| Baseline eval on the current production model (4×H100) | ~8 | ~$25 |
| LoRA training: 3 runs × ~3 h on 8×H200 (mostly loading and sharding the weights; ~0.5M training tokens) | ~72 | ~$290 |
| Merge + GPTQ re-quantisation + calibration | ~20 | ~$60 |
| Evaluation, regression and load tests (4×H100) | ~16 | ~$50 |
| **Total compute** | **~120** | **~$400–800 with retries** |

**Time:** about 3–5 engineer-days, mostly infrastructure (sharded loading, the MoE and LoRA setup), evaluation and release work. Compute isn't the bottleneck at this data size. The canary period adds 2–3 days.
