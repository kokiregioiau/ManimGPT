# ManimGPT Phases 4–5 · CPU LoRA gate and sparse routing

Measured on 16 November 2026 on the Windows 11 MateBook: 11th Gen Intel Core i5-1155G7, 7,975 MiB of physical RAM, CPU only. The research environment under `experiments/cpu/` runs CPython 3.12.13. The project CLI runs CPython 3.14.4.

## Status

| Experiment | Status | Evidence |
| --- | --- | --- |
| Pretrained Qwen2.5-Coder-0.5B LoRA gate, FP32 | **Blocked at memory admission** (stage `load_frozen_backbone`) | [Gate report](../runs/adapter-gate-95yegz2n/report.json) |
| BF16 CPU operator probe on real block 23 with LoRA | **Passed** | [Probe worker](../runs/adapter-gate-95yegz2n/bf16-probe/worker.json) |
| Pretrained LoRA gate, BF16 | **Blocked at memory admission** (stage `load_frozen_backbone`) | Same gate report |
| Pretrained LoRA gate, exact layer-streamed FP32 (`--streamed`) | **Passed**: one optimizer step, save, and fresh reload on the real weights | [Streamed gate report](../runs/adapter-gate-t2ekk1b_/report.json) |
| Streamed fit versus the full PEFT model (random 24-block Qwen2) | **Passed** within declared FP32 tolerances | [Equivalence report](../runs/adapter-smoke-419o_lc2/report.json) |
| Gate pipeline on a random 24-block tiny Qwen2 with the pinned tokenizer | **Passed** (not pretrained) | [Pipeline report](../runs/adapter-smoke-gu6yfx_b/report.json) |
| Experimental BF16 gate with frozen blocks 0–22 offloaded to disk | **Failed** (access violation in the fit worker) | [Offload report](../runs/adapter-gate-zav1axvo/report.json) |
| Phase 5 first pretrained domain adapter (calculus, streamed with cached prefix) | **Passed**: trained, reloaded exactly, held-out teacher-forced loss measured | [Domain report](../runs/domain-iho7kh0g/report.json) |
| Cached-prefix domain training versus a 48-step replay on the full PEFT model (random 24-block Qwen2) | **Passed** within declared FP32 tolerances | [Domain pipeline report](../runs/domain-smoke-uyl2ev3k/report.json) |
| Phase 5 second pretrained domain adapter (geometry, independent training rows) | **Passed**: trained, reloaded exactly | [Geometry report](../runs/domain-78q5mgve/report.json) |
| Held-out comparison: backbone, single adapters, fixed mix, learned and rules prompt routing | **Passed**, with mixed results: adapters help; routing adds no clear gain | [Comparison report](../runs/compare-fkoryr8o/report.json) |
| Style-control adapter (one seeded training row per expert, same budget) | **Passed**: trained, reloaded exactly | [Control report](../runs/domain-4x5adzgx/report.json) |
| Domain adapters versus the style control (decision test for domain routing) | **Measured: domain routing not supported** at this adapter scale | [Control comparison](../runs/compare-pqwjlwac/report.json) |
| Wide adapters (all 7 projections of block 23, rank 8, 96 steps) versus a 96-step full-PEFT replay (random Qwen2) | **Passed** within declared FP32 tolerances | [Wide pipeline report](../runs/domain-smoke-z6k9cpub/report.json) |
| Wide calculus, geometry, and style-control adapters on the pretrained model | **Passed**: trained and reloaded exactly. Both domain adapters overfit | [Calculus](../runs/domain-7rqfeol8/report.json) · [Geometry](../runs/domain-873q5c8d/report.json) · [Control](../runs/domain-vn926vty/report.json) |
| Shared adapter (wide configuration, all 64 training rows, epoch chosen on validation) | **Passed**: trained, restored epoch verified, reloaded exactly. Test loss 1.737 → 0.964 | [Shared report](../runs/domain-h_nz6ump/report.json) · [Pipeline check](../runs/domain-smoke-9tityvq4/report.json) |
| llama.cpp b12436 application of wide (attention + MLP) LoRA on the Q4_K_M serving base | **Passed**: 14 tensors per adapter bit-identical; top-1 0.97–1.00, delta r 0.995–0.998, slopes 0.968–1.034 | [Wide GGUF report](../runs/gguf-oinwroyf/report.json) |
| Shared adapter versus the wide style control, test split | **Measured: shared is better**, −0.294 [−0.452, −0.135], lower on 6 of 8 test constructions | [Contrast report](../runs/contrast-aom3a_04/report.json) |
| Wide domain adapters versus the wide style control (capacity decision test) | **Measured: domain routing rejected.** The control beats every domain and routed condition, including on each expert's own constructions | [Wide comparison](../runs/compare-h6pf96v2/report.json) |
| GGUF LoRA conversion on llama.cpp b12436 (pinned converter) | **Passed**: both adapters tensor-exact | [GGUF report](../runs/gguf-cgh3opz8/report.json) |
| llama.cpp per-request LoRA scaling and two-adapter mixing | **Passed (diagnostic)** against the same base weights: slopes 0.995–1.004 | Same report |
| Deploying these adapters on the pinned Q4_K_M GGUF | **Failed**: that GGUF is Qwen's AWQ conversion, with rescaled norms | See [GGUF](#gguf-adapter-deployment) |
| Deploying on an F16 GGUF converted from the training checkpoint | **Passed**: top-1 100%, delta r = 1.000, slope 1.000 | [F16 report](../runs/gguf-x220zl02/report.json) |
| Deploying on a Q4_K_M GGUF quantized from that conversion (398 MB) | **Passed**, including the provenance gate: delta slopes 1.02–1.04 | [Q4_K_M report](../runs/gguf-cay_hvd3/report.json) |
| Generation-level comparison of the rank-4 adapters (`manimgpt adapters generate`) | **Passed (measured)**: no condition differs from the control; every condition writes a valid scene for at most 4 of 64 prompts | [Generation report](../runs/adapter-gen-j46vut6h/report.json) |
| Tiny sparse-routing reference (synthetic PyTorch reference) | **Passed**, with mixed routing results | [Reference report](../runs/reference-jfuw06oa/report.json) |
| Router-budget sensitivity, 400 router steps (synthetic PyTorch reference) | **Passed** | [Sensitivity report](../runs/reference-rf9muq5k/report.json) |

`manimgpt train adapter --dry-run` exits 0 when the gate passes, 1 when it fails, and 2 when it is blocked at memory admission. The final runs exited:

- 2 for the full-model gate;
- 0 for the pipeline check, the streamed equivalence check, and the streamed pretrained gate;
- 0 for the reference experiment and its sensitivity run.

A full-model gate still needs physical headroom this machine did not have. The streamed gate performs the same update on the same weights without holding the frozen blocks in memory.

## Workspace audit and handoff

At handoff the `--training` snapshot download was still running. It finished on its own. Every file then matched its pinned upstream digest: Git blob SHA-1 for the small files, SHA-256 for `model.safetensors`. The header lists 290 BF16 tensors, 494,032,768 parameters, and 988,065,536 data bytes. A full re-verification takes about 1 s. The snapshot lives in the ignored `models/coder-0.5b-training-ea3f2471cf1b/` folder.

Another agent was writing the same Phase 4/5 files when this session started. After the user stopped it and the tree had been quiet for 120 s, this session kept that work and revised it rather than replacing it. Inherited pieces: the Job Object helper, worker launcher, fixtures, PEFT fit/reload worker, random-Qwen2 fixture builder, reference task design, and initial tests. Its earlier `runs/` attempts are left in place but are superseded by the runs cited here.

## Phase 4 · CPU LoRA gate

### Memory preflight

The parent reads the verified safetensors header and `config.json`. For each stage it computes the process bytes needed: weights at the selected precision, plus 512 MiB documented runtime headroom (`runtime_headroom_mib`), plus a one-sample activation bound (three FP32 `128 × 151,936` logit-sized buffers and saved block activations). A stage is admitted only if measured available RAM also preserves the 512 MiB physical reserve. The 256 MiB emergency floor and 2 s pressure window remain in force while workers run. The worker re-checks admission after imports and before loading weights.

The reference import cost was measured before admission. torch, transformers, and PEFT together took 309 MiB of working set and 543 MiB of private bytes, inside the 512 MiB working-set headroom.

| Stage (process bytes) | FP32 | BF16 |
| --- | ---: | ---: |
| Weights from header | 1,884.6 MiB | 942.3 MiB |
| `load_frozen_backbone` | 2,396.6 MiB | 1,454.3 MiB |
| `forward_backward` (+236.7 MiB activation bound) | 2,633.3 MiB | 1,691.0 MiB |
| `optimizer_step` (+0.17 MiB AdamW state) | 2,633.4 MiB | 1,691.2 MiB |
| `reload_and_compare` | 2,470.8 MiB | 1,528.5 MiB |
| Required available RAM, including the 512 MiB reserve | 3,145.4 MiB | 2,203.2 MiB |
| Measured available at admission | 1,772.0 MiB | 1,789.8 MiB |
| Shortfall at load / at peak stage | 1,136.6 / 1,373.4 MiB | 176.5 / 413.3 MiB |

Across the three gate runs in this session, available RAM ranged from 1,673 to 1,790 MiB. Both precisions were blocked each time. No pretrained weights were loaded into a training process, and no pretrained adapter exists.

### BF16 operator probe

FP32 could not be admitted, so the gate ran a real-weight BF16 probe in a supervised child. The probe reads only block 23's 14,912,384 parameters from the verified file, plus the stored embedding rows for the 69-token training fixture. It builds `Qwen2DecoderLayer(23)` with eager attention and an explicit causal mask, and injects PEFT LoRA (rank 4, alpha 8) into `self_attn.q_proj` and `self_attn.v_proj`, giving 11,264 trainable parameters. An FP32 copy with the same initialization serves as the reference.

- Forward and backward were finite in BF16. Frozen block weights received no gradient.
- First step: both `lora_B` tensors had nonzero gradients. `lora_A` gradients were zero, as expected with B initialized to zero.
- After AdamW at `1e-4`, both `lora_B` tensors changed, and the second backward produced nonzero gradients for all four LoRA tensors.
- Compared with FP32: output relative error 1.26%. `lora_B` gradient relative error 4.66% (q_proj) and 1.06% (v_proj), with cosine 0.99901 and 0.99995.
- The worker took 5.8 s. Peak working set was 501.5 MiB and minimum available RAM was 1,320.8 MiB.

Peak private bytes reached 1,609 MiB while the working set stayed near 500 MiB. A standalone diagnostic that reads safetensors tensors one by one showed the same pattern: 1,405 MiB private versus 222 MiB working set. This is consistent with each copy-on-write file mapping being charged to commit for the whole file. It explains why the worker's Job Object commit cap is 4,096 MiB rather than the physical budget.

This probe establishes CPU operator support for one Qwen2 block in BF16. It does not admit the full model.

### Pipeline check (not pretrained)

`--pipeline-check` sends the same fit worker and a separate fresh reload worker through a deterministic random Qwen2. It has 24 blocks of width 24 and 3,776,280 parameters, and uses the pinned tokenizer and chat template. Its purpose is to exercise the machinery, not the pretrained model.

- **Fixtures:** developer-authored train and validation fixtures (`gate_fixtures.yaml`, version `lora-feasibility-v1`) tokenize to 69 and 70 tokens. In both, the prompt tokens form a prefix of the full conversation. Loss covers only the 29 and 31 assistant tokens.
- **Model inspection:** `model.layers.23` has the expected Linear modules. q_proj is 24×24 and v_proj is 12×24 in the tiny model; the upstream header gives 896×896 and 128×896.
- **LoRA setup:** rank 4, alpha 8, dropout 0.05, seed 42, batch size 1, AdamW at `1e-4` with weight decay 0.01. The KV cache is off (`use_cache=False`). There are 336 trainable parameters, and only `.lora_` tensors require gradients.
- **Step:** train loss 11.9392. Validation loss went from 11.951482 to 11.951460, and the maximum validation logit change was 7.53e-4.
- **Update provenance:** both `lora_B` tensors changed through nonzero gradients, by up to 1.0e-4. Both `lora_A` tensors moved only through decoupled weight decay, by 2.1e-7. The report separates these two cases.
- **Reload:** the fit worker exited before a fresh worker loaded a clean backbone plus the saved PEFT adapter. Tensors were equal, and the maximum logit difference was 0.0 against a declared tolerance of 1e-5. The adapter file is 1,880 bytes, SHA-256 `3d8e9d42…ae66dd`, identical across both pipeline runs.
- **Run:** total 18.4 s; workers took 5.6–5.8 s each. Peak child working sets were 363.9, 404.3, and 357.7 MiB.

### Experimental frozen-prefix offload

`--offload-frozen` keeps the embeddings, block 23, and the final norm resident, and maps blocks 0–22 from the BF16 file through accelerate's disk offload. Its resident budget of 165,960,320 parameters needed 1,577.4 MiB available, and 1,734.1 MiB was available, so it was admitted. The fit worker then crashed with Windows access violation 0xC0000005 during the first forward pass (`validate_before_step`). The last completed stage was `attach_adapters`, and the stack ends in `accelerate/utils/offload.py:171` → `torch/storage.py:470`. The previous agent's run hit the same crash.

The same per-tensor `safe_open` reads succeed in a plain process and under the worker's 4,096 MiB Job Object. Under a 1,024 MiB cap they fail cleanly with Windows error 1455. The memory limits therefore do not explain the crash, and its root cause within accelerate's hook path was not isolated. This variant is not the gate.

### Exact layer-streamed fit

`--streamed` computes the same one-step update without admitting the full model. Gradients never reach the blocks before the first LoRA target, so the worker proceeds as follows:

1. Reads blocks 0–22 one at a time from the verified safetensors file. These are plain reads at header offsets with no memory mapping, which avoids the mapped commit and working-set effects described above.
2. Runs both fixtures through each block without autograd and releases the block.
3. Keeps resident only block 23 with PEFT LoRA, the final RMSNorm, and the tied embedding/LM head, which stays in its stored BF16 form.
4. Computes the masked next-token loss in vocabulary chunks of 16,384 with a custom autograd function. It keeps a streaming log-sum-exp in the forward pass and recomputes chunks in the backward pass, so full-vocabulary logits are never materialized. Chunks are cast to the compute dtype; BF16 → FP32 is exact.

The weights, eager causal mask, rotary embeddings, norm, and tied head are those of the full model. Only the floating-point summation order differs.

**Equivalence with the full PEFT model.** `--pipeline-check --streamed` runs the streamed step on the random 24-block pipeline model. The same worker then repeats the step on the fully loaded `get_peft_model` model, starting from the same initial adapter tensors and the same LoRA-dropout seed. [Report](../runs/adapter-smoke-419o_lc2/report.json), exit 0.

| Quantity (FP32) | Max difference | Declared tolerance |
| --- | ---: | ---: |
| Train loss | 9.5e-7 | 1e-5 |
| Validation loss before / after the step | 0.0 / 1.9e-6 | 1e-5 |
| `lora_B` gradients (relative) | 4.7e-7, 5.9e-7 | 1e-5 |
| Updated adapter tensors | 1.0e-9 | 1e-6 |
| Post-step validation logits | 6.0e-8 | 1e-4 |
| Streamed checkpoint loaded by `PeftModel.from_pretrained`, logits | 0.0 | 1e-4 |
| Fresh streamed reload worker, logits | 0.0 | 1e-5 |

The streamed checkpoint uses PEFT's key names and `adapter_config.json`. The fit worker took 6.6 s, the reload worker 5.8 s, and peak child working sets were 449.8 and 397.3 MiB. Unit tests also match a 3-block Qwen2 loss and the chunked loss and gradient against full-logit `cross_entropy`.

**Streamed admission for the pretrained model.** The streamed budget keeps the 512 MiB runtime headroom and the 512 MiB reserve. Its process bytes per stage:

| Stage | FP32 | BF16 |
| --- | ---: | ---: |
| `stream_frozen_prefix` (one block in the compute dtype plus its stored read buffer) | 598.2 MiB | 569.8 MiB |
| `fit_resident_tail` (head 259.7 MiB stored + block 23 + 80 MiB chunk bound + activations) | 922.8 MiB | 894.4 MiB |
| `reload_and_compare` | 908.5 MiB | 880.1 MiB |
| Required available RAM | 1,434.8 MiB | 1,406.4 MiB |

That is 54% below the full-model FP32 requirement of 3,145.4 MiB.

The first streamed attempt ran while other desktop applications held available RAM at 1,126.8 MiB for FP32 and 1,312.6 MiB for BF16. It was blocked at `fit_resident_tail` for both precisions, short by 308.0 and 93.8 MiB; the BF16 probe passed again first. [Report](../runs/adapter-gate-kscxl46v/report.json), exit 2.

After the user freed memory, the retry admitted FP32 with 1,745.6 MiB available. [Report](../runs/adapter-gate-t2ekk1b_/report.json), exit 0.

**Streamed pretrained FP32 gate result.**

- **Streaming:** 23 frozen blocks of 14,912,384 parameters each were streamed in 1.16 s. Resident were block 23 (14,923,648 parameters in FP32) and the tied head (136,134,656 parameters in stored BF16).
- **Targets:** `model.layers.23.self_attn.q_proj` is 896×896 and `v_proj` is 128×896. LoRA has rank 4, alpha 8 and dropout 0.05, with 11,264 trainable parameters. AdamW ran at `1e-4` with weight decay 0.01. The dropout seed was 43, and the KV cache was not used.
- **The streamed forward is the real model:** before the step, validation loss on the 31 masked assistant tokens was 1.540947 nats/token. Greedy next-token accuracy was 67.7% (21 of 31). The random pipeline model scores 11.95.
- **Step:** train loss on the 29 assistant tokens was 1.140232, with a finite forward pass and finite gradients. Frozen weights received no gradients. `lora_B` gradient norms were 0.0919 (q_proj) and 0.0932 (v_proj). Both `lora_B` tensors changed through the gradient, by up to 1.0e-4. Both `lora_A` tensors moved only through weight decay, by 3.4e-8.
- **After the step:** validation loss was 1.540786, a change of −1.6e-4, and the maximum validation logit change was 1.27e-3. One step on one fixture measures feasibility, not domain improvement.
- **Saved adapter:** PEFT `adapter_model.safetensors`, 45,600 bytes, SHA-256 `f3305a5080b4ce9c42bf694fbcde0745a6c9392497eabdba18ca6253cbf40845`. `adapter_config.json` SHA-256 `ec0291c7…fe846a`.
- **Fresh reload:** the fit worker exited first. The reload worker streamed the prefix again, loaded the saved tensors with exact equality, and checked the saved PEFT configuration. It reproduced the post-step validation logits with a maximum absolute error of 0.0 (tolerance 1e-5) and the same validation loss, 1.540786.

| Worker | Elapsed | Peak child working set | Peak private bytes | Minimum available RAM |
| --- | ---: | ---: | ---: | ---: |
| Streamed fit | 10.8 s | 820.6 MiB (budget 922.8 MiB) | 983.6 MiB | 768.8 MiB |
| Streamed reload | 10.2 s | 729.6 MiB | 881.0 MiB | 887.2 MiB |

The whole command, including snapshot verification (1.13 s), took 22.6 s. Fit stages took:

| Stage | Seconds |
| --- | ---: |
| Imports | 6.45 |
| Tokenizing | 0.65 |
| Streaming | 1.16 |
| Loading the resident tail | 0.56 |
| Validation before the step | 0.28 |
| Forward | 0.11 |
| Backward | 0.19 |
| Optimizer step | 0.01 |
| Validation after the step | 0.17 |
| Save | 0.01 |

Available RAM stayed above the 512 MiB minimum throughout. During `load_resident_tail` it dipped below the preferred 1,024 MiB.

Equivalence with the full PEFT model is proven on the random pipeline model, not on the real model, whose full-model load is the blocked operation. On the real model, the evidence is the shared code path, the pretrained-level loss and token accuracy, and the bit-exact fresh reload.

### Gate checks

| Check | Pretrained FP32, full model | Pretrained BF16, full model | Pretrained FP32, streamed | Pipeline check (full / streamed) |
| --- | --- | --- | --- | --- |
| Snapshot and tokenizer match pinned digests | passed | passed | passed | passed (tokenizer) |
| Stage admission with physical reserve | blocked | blocked | passed | passed |
| BF16 forward/backward operator support (block 23) | — | passed | — | — |
| Prompt is a prefix; prompt masked; nonempty target | not reached | not reached | passed | passed |
| Backbone frozen; only LoRA tensors require gradients | not reached | not reached | passed | passed |
| Finite loss and gradients; adapter tensors changed through a gradient | not reached | not reached | passed | passed |
| Fresh-worker reload: tensor equality and logits within tolerance | not reached | not reached | passed (0.0 ≤ 1e-5) | passed (0.0 ≤ 1e-5) |
| Agreement with the full PEFT model | — | — | not measurable here | passed (streamed) |

## Phase 5 · Sparse experiments

### Pretrained adapters

The full-model gate is still blocked. The streamed gate passed, so the first domain adapter was trained through the streamed path: `manimgpt train domain`. The command exited 0 and took 126.9 s.

**Setup**, declared before training:

- **Domain:** `calculus`, chosen in `configs/training.yaml`. Its held-out constructions carry Phase 2's SymPy-verified claims.
- **Data:** the 8 training rows from `derivative-cubic` and `integral-constant`. Held-out rows are the 4 `secant-quadratic` validation rows and the 4 `stationary-quartic` test rows. The other 28 validation and 28 test rows (seven other experts) measure off-domain effects.
- **Checks:** the parent verifies the dataset manifest (`7efc3455…0594b`), each split's SHA-256, and the Phase 3 label map (`71cc438d…7927c`), and confirms the splits share no construction. ManimBench-Lite stays unused.
- **Format:** messages are a single user instruction with the template's default system prompt, for training and every evaluation.
- **Adapter and schedule:** the gate's adapter configuration (`model.layers.23.self_attn.{q,v}_proj`, rank 4, alpha 8, dropout 0.05, 11,264 parameters, FP32). 6 epochs over the 8 rows in a seeded shuffled order: batch size 1, 48 AdamW steps at `5e-4` with weight decay 0.01, per-step dropout seeds, and a sequence cap of 256.
- **Selection:** the adapter is taken at the last step. Validation was monitored after each epoch but not used for selection.

**Cached prefix.** All 72 rows (11,472 tokens) passed through the 23 frozen blocks once, in 36.3 s. Training and evaluation then ran only block 23, the norm, and the chunked head. On the random pipeline model, the same trainer was replayed step by step on the fully loaded PEFT model with the same initial adapter, row order, and dropout seeds. Across all 48 steps the training loss agreed within 2.9e-6, the final adapter tensors within 3.0e-8, and the held-out losses within 9.5e-7. [Pipeline report](../runs/domain-smoke-uyl2ev3k/report.json), exit 0.

**Training loss** (separate from held-out measurements): the mean per-epoch batch loss went 1.496, 1.478, 1.436, 1.380, 1.311, 1.230. A full evaluation pass over the 8 training rows gave 1.499 for the backbone and 1.184 for the adapter. Greedy token accuracy rose from 66.4% to 73.5%.

**Held-out measurements** are teacher-forced: mean masked next-token loss in nats per assistant token, and greedy next-token accuracy.

| Rows | Tokens | Backbone loss / accuracy | Calculus adapter loss / accuracy | Loss change |
| --- | ---: | ---: | ---: | ---: |
| Calculus validation (4) | 540 | 1.5839 / 67.6% | 1.3557 / 68.0% | −0.228 |
| Calculus test (4) | 500 | 1.4072 / 72.2% | 1.2567 / 74.0% | −0.151 |
| Other experts, validation (28) | 3,080 | 1.6087 / 64.8% | 1.5204 / 67.0% | −0.088 |
| Other experts, test (28) | 2,740 | 1.7969 / 62.2% | 1.7257 / 62.3% | −0.071 |

Domain validation loss fell after every epoch: 1.576, 1.552, 1.505, 1.448, 1.401, 1.356. The run had not converged when it stopped at its declared budget.

Each held-out group is one construction with four single-number variants, so per-expert numbers are noisy. On the test split:

- The calculus loss gain (−0.151) is about twice the off-domain mean (−0.071).
- The repair rows gained as much (−0.228).
- Latex accuracy dropped from 63.0% to 59.0% even though its loss improved.

Part of the gain is therefore shared corpus style, such as the `from manim import *` / `Fixture(Scene)` scaffolding, rather than calculus-specific behavior. The [domain report](../runs/domain-iho7kh0g/report.json) has the full per-expert table. These are teacher-forced measurements. Generation, rendering, and Manim quality for this adapter were not measured.

**Saved adapter:** PEFT `adapter_model.safetensors`, 45,600 bytes, SHA-256 `167f68be0808131717a0052b234f5109a140ae952d43f8468204db56e989e37a`, with the pinned base repo and revision in `adapter_config.json`. The largest tensor changes were 0.027–0.029.

**Reload:** a fresh worker streamed the 8 calculus held-out rows again and loaded the adapter with exact tensor equality and a matching PEFT config. It reproduced every row loss and greedy count, with a maximum loss error of 0.0 and a reference-logit error of 0.0 (tolerance 1e-5).

**Run statistics:**

| Worker | Elapsed | Peak working set | Peak private bytes | Minimum available RAM |
| --- | ---: | ---: | ---: | ---: |
| Fit | 111.1 s | 945.7 MiB (budget 1,042.0 MiB) | 1,222.5 MiB | 1,458.4 MiB |
| Reload | 14.5 s | 818.5 MiB | 1,037.4 MiB | 1,671.5 MiB |

Fit stages:

| Stage | Seconds |
| --- | ---: |
| Streaming | 36.3 |
| Backbone evaluation of 72 rows | 14.8 |
| 48 training steps plus per-epoch validation | 37.4 |
| Adapter evaluation | 16.2 |

Admission required 1,554.0 MiB available, and 2,267.3 MiB was available.

### Second adapter and held-out routing comparison

**Geometry adapter.** `manimgpt train domain --expert geometry` exited 0 and took 120.4 s. It was trained independently with the same backbone files, adapter configuration, schedule, and seeds. Its training rows came from `central-angle-polygon` and `perpendicular-bisector`, which do not overlap calculus's. Validation and test used `trapezoid-area` and `reflected-point`.

- **Training rows:** 1.709 → 1.361.
- **Geometry validation:** 1.7953 → 1.6540 (−0.141).
- **Geometry test:** 1.3168 → 1.3066 (−0.010).
- **Other experts' rows:** validation −0.073, test −0.077.

Its geometry test gain is essentially zero. The fresh reload matched exactly, with 0.0 loss and logit error. Adapter SHA-256 `9e957c0e…e38caf8`. The fit worker peaked at 940.6 MiB, and the reload worker took 13.3 s.

**Provenance gate before combining.** `manimgpt train compare --adapters runs/domain-iho7kh0g runs/domain-78q5mgve` refuses adapters unless all of the following hold:

- each comes from a passed domain run;
- each adapter file still matches the hash its run recorded;
- each `adapter_config.json` names `Qwen/Qwen2.5-Coder-0.5B-Instruct` at `ea3f2471…`;
- each run's backbone file hashes equal the current verified snapshot;
- rank, alpha, and target modules are identical;
- experts are distinct and training constructions are disjoint;
- dataset split hashes match each other and the current dataset.

Unit tests cover each refusal.

**Method.** All 64 held-out rows are streamed once (32.6 s). Each condition assigns adapter weights per row. Adapters are applied by merging `Σ_e w_e (α/r) B_e A_e` into the `q_proj` and `v_proj` weights. Identical row-and-weight pairs are evaluated once: 320 distinct evaluations in 68.1 s. Message format and teacher-forced metrics match the training runs, and nothing is decoded.

Prompt routing uses the Phase 3 router artifact (`943c5fa9…`) and keyword rules over the eight proposed experts, mapped onto the two adapters:

- **Restricted:** rank only the available adapters. Learned Top-2 weights are renormalized router probabilities. Rules have no scores, so rules Top-2 uses equal weights and equals the fixed mix.
- **Abstain:** if the top-ranked expert has no adapter, the row runs on the backbone.
- **Oracle:** uses the hand labels.

**Cross-checks.** The backbone condition reproduces both training runs' saved per-row held-out losses exactly (0.0). Each single-adapter condition reproduces its run's adapter losses within 4.8e-7 and 6.0e-7, which is the rounding difference between merged and unmerged LoRA. A second comparison run gave identical results. [First run](../runs/compare-t4dynzzk/report.json).

**Results.** Loss is nats per assistant token; accuracy is greedy next-token accuracy. In-domain means the 8 calculus and 8 geometry held-out rows. The last column is the paired bootstrap over held-out constructions: the mean per-construction loss difference against the fixed equal mix, with a seeded 95% percentile interval, 16 constructions, 2,000 resamples.

| Condition | All 64 rows | Validation 32 | Test 32 | In-domain 16 | Off-domain 48 | First choice | In-domain first choice correct | vs fixed mix, all (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| backbone | 1.6672 / 64.5% | 1.6050 | 1.7367 | 1.5414 / 69.4% | 1.7178 / 62.5% | backbone 64 | 0% | +0.1088 [+0.0852, +0.1349] |
| calculus adapter only | 1.5702 / 65.7% | 1.4958 | 1.6534 | 1.3888 / 70.9% | 1.6432 / 63.6% | calculus 64 | 50% | +0.0084 [−0.0049, +0.0209] |
| geometry adapter only | 1.5912 / 65.2% | 1.5224 | 1.6680 | 1.4706 / 70.1% | 1.6396 / 63.3% | geometry 64 | 50% | +0.0278 [+0.0118, +0.0458] |
| fixed equal mix | 1.5636 / 65.6% | 1.4945 | 1.6407 | 1.4049 / 70.4% | 1.6274 / 63.6% | tie 64 | — | — |
| prompt learned Top-1 | 1.5644 / 65.4% | 1.4875 | 1.6504 | 1.3863 / 70.4% | 1.6361 / 63.3% | calculus 28, geometry 36 | 75% | +0.0053 [−0.0085, +0.0191] |
| prompt learned Top-2 | 1.5588 / 65.8% | 1.4873 | 1.6387 | 1.3925 / 70.9% | 1.6257 / 63.7% | calculus 28, geometry 36 | 75% | −0.0039 [−0.0088, −0.0002] |
| prompt learned Top-1, abstain | 1.6160 / 65.1% | 1.5286 | 1.7135 | 1.4027 / 70.4% | 1.7018 / 63.0% | backbone 48, calculus 12, geometry 4 | 75% | +0.0664 [+0.0331, +0.0999] |
| prompt rules Top-1 | 1.5736 / 65.6% | 1.4944 | 1.6621 | 1.4006 / 70.7% | 1.6432 / 63.6% | calculus 56, geometry 8 | 100% | +0.0122 [−0.0026, +0.0257] |
| prompt rules Top-2 (= fixed mix) | 1.5636 / 65.6% | 1.4945 | 1.6407 | 1.4049 / 70.4% | 1.6274 / 63.6% | tie 64 | — | 0.0 |
| prompt rules Top-1, abstain | 1.6268 / 64.9% | 1.5504 | 1.7122 | 1.4006 / 70.7% | 1.7178 / 62.5% | backbone 48, calculus 8, geometry 8 | 100% | +0.0757 [+0.0429, +0.1063] |
| oracle Top-1, abstain | 1.6268 / 64.9% | 1.5504 | 1.7122 | 1.4006 / 70.7% | 1.7178 / 62.5% | backbone 48, calculus 8, geometry 8 | 100% | +0.0757 [+0.0429, +0.1063] |

**Findings.**

- **Every adapter condition lowered held-out loss below the backbone on all 16 held-out constructions.** The fixed equal mix was 0.109 lower [0.085, 0.135].
- **Prompt routing added no clear gain over the fixed equal mix.** Learned Top-2 was the lowest overall, but only 0.004 below the mix with an interval that barely excludes zero, and it is one of about 40 contrasts computed. Learned Top-1 and rules Top-1 intervals include zero.
- **Abstaining hurt.** Sending the 48 off-domain rows to the backbone was clearly worse (+0.066 and +0.076), because both adapters also improve other experts' rows.
- **Correct routing did not beat the stronger adapter.**
  - The rules and oracle policies selected the matching adapter for all 16 in-domain rows. Their in-domain loss, 1.4006, was still not lower than using the calculus adapter everywhere, 1.3888. The paired difference is +0.015 [−0.007, +0.053] over only 4 in-domain constructions.
  - On geometry rows, the calculus adapter (1.4793) beat the geometry adapter (1.5043).
  - The Phase 3 learned router's "mistakes" (geometry rows sent to calculus) therefore cost nothing.
- **The restricted rules policy routes 56 of 64 rows to calculus.** Phase 3's rules rank unmatched experts in registry order, and calculus precedes geometry.
- **These adapters mostly learned shared corpus style rather than domain skills.** They are small (rank 4 on two projections of one block, 8 training rows each, not converged), so the measured routing differences stay within the uncertainty of 16 held-out constructions.

These are teacher-forced held-out measurements. Generation, rendering, and Manim quality were not measured for any condition.

### Style control and the domain-routing decision

The comparison above left open whether the domain adapters learned domain skill or only shared corpus style. A control adapter separates the two. These choices were declared before training:

- **Rows:** `train domain --expert mixed-control` trains on one training row per expert. The rows are chosen by a seeded index (seed 42) within each expert's rows, sorted by ID: `number-line-opposites-3`, `derivative-cubic-2`, `perpendicular-bisector-2`, `distributive-expression-5`, `plan-angle-sweep-5`, `odd-sum-staircase-4`, `repair-missing-color-3`, and `collision-free-caption-3`.
- **Budget:** the domain adapters' exact budget: 8 rows, the same LoRA targets and rank, 6 epochs, 48 steps at `5e-4`, and the same seeds.
- **Decision rule:** domain routing is worth pursuing only if a domain adapter beats the control on its own expert's held-out constructions.

The seeded proof row is 257 tokens, so `domain_max_sequence_length` was raised from 256 to 288. The cap only rejects longer rows and never truncates, and every row in the earlier runs was under 256 tokens. The comparison reproduced the earlier calculus and geometry results exactly, as expected.

**Control run** (exit 0, 212.6 s):

- **Training rows:** 1.664 → 1.487.
- **Held-out:** all 32 validation rows 1.6050 → 1.4882; all 32 test rows 1.7367 → 1.6276.
- **Reload:** the fresh worker reproduced all 64 held-out rows with 0.0 loss and logit error.
- **Adapter:** SHA-256 `14b5c8cc…603ed3ad`. The fit worker peaked at 954.1 MiB.

**Comparison with the control.** `train compare --adapters runs/domain-iho7kh0g runs/domain-78q5mgve --control runs/domain-4x5adzgx` exited 0 and took 139.6 s. The control passes the same backbone, data and configuration provenance checks, is exempt from the disjoint-training rule, and is evaluated only as a single-adapter baseline, never mixed or routed. Every earlier condition reproduced exactly. The control's single-adapter condition matched its training run within 3.6e-7.

- **All 64 held-out rows:** the control scored 1.5540 / 64.9%. That is lower than every routed or mixed condition in the table above, including learned Top-2 at 1.5588 and the fixed mix at 1.5636.
- **Paired differences against the control, all rows** (16 constructions):

  | Condition | Difference from control (95% interval) |
  | --- | ---: |
  | Fixed mix | +0.010 [−0.0001, +0.020] |
  | Learned Top-2 | +0.006 [−0.008, +0.019] |
  | Learned Top-1 | +0.015 [−0.006, +0.036] |
  | Rules Top-1 | +0.022 [+0.002, +0.039] |
  | Calculus adapter alone | +0.018 [−0.002, +0.036] |
  | Geometry adapter alone | +0.038 [+0.022, +0.054] |
  | Backbone | +0.119 [+0.091, +0.149] |

The decision test, on each expert's own held-out constructions. With two constructions per expert, the bootstrap "interval" can only span the two observed values, so only the raw differences are shown.

| Domain adapter minus control | Validation construction | Test construction | Mean |
| --- | ---: | ---: | ---: |
| Calculus adapter on calculus rows | `secant-quadratic` −0.084 | `stationary-quartic` −0.009 | −0.047 |
| Geometry adapter on geometry rows | `trapezoid-area` +0.034 | `reflected-point` +0.039 | +0.036 |
| Each adapter on its own rows (oracle), 4 constructions | | | −0.005 [−0.054, +0.036], 2 of 4 lower |

**Decision.** At this adapter scale (rank 4 on `q_proj` and `v_proj` of block 23, 8 training rows, 48 steps), the evidence does not support domain routing:

- The geometry adapter was worse than the control on both geometry constructions.
- The calculus adapter was better on both calculus constructions, mostly on one of them. Two constructions are too few to separate that from construction-to-construction variation.
- Routing each held-out row to its own domain adapter matched the control on average.
- A single adapter trained on one row per expert was the best or tied-best option across all 64 held-out rows.

The measured benefit of these adapters is overwhelmingly shared corpus style. All of this is teacher-forced held-out loss; generation quality was not measured.

**Run.** The comparison worker took 107.7 s. Peak working set was 942.8 MiB and minimum available RAM was 1,291.8 MiB. Admission required 1,545.0 MiB available, and 2,185.0 MiB was available.

### Capacity experiment: wide adapters and the control decision test

The decision above was limited by adapter capacity. This experiment reran the same test with much larger adapters. All choices were declared in `configs/training-profiles.yaml` (profile `wide`) before any training:

- **Adapter:** rank 8, alpha 16 (the same scale of 2), and every linear projection of block 23: attention `q/k/v/o_proj` and MLP `gate/up/down_proj`. That is 183,296 trainable parameters, 16× the earlier adapter, in a 735,008-byte PEFT file.
- **Data and seeds:** the same 8 training rows per adapter and the same seeds, learning rate `5e-4`, and dropout as before.
- **Budget:** fixed at 12 epochs (96 steps) with no checkpoint selection, so both held-out constructions per expert stay usable for the decision test.
- **Invocation:** `train domain --profile wide [--expert …]` and `train compare --profile wide …`. Each report records the applied values under `configuration_overrides`, and the compare provenance check validates every adapter against them.

**Supporting changes.**

- **MLP targets.** A shared helper (`settings.local_module` / `module_path`) maps attention projections to `self_attn.*` and MLP projections to `mlp.*`, and refuses anything else. The gate, streamed fit, domain trainer, comparison, and GGUF worker all use it. The default configuration resolves to exactly the same paths as before.
- **Wide pipeline check.** On the random 24-block pipeline model, all 96 steps were replayed on the full PEFT model with LoRA on all seven projections. Per-step training loss agreed within 2.9e-6, the final adapter within 4.1e-7, and held-out loss within 9.5e-7. The fresh reload was exact. [Report](../runs/domain-smoke-z6k9cpub/report.json).
- **Per-worker admission.** The domain reload worker re-checks only its own held-out rows, so it is now admitted on a budget for those rows: 1,378 MiB for a domain adapter, 1,451 MiB for the control. Previously it was admitted on the fit worker's 72-row training peak. The fit worker is admitted on its stream and fit stages, 1,496 MiB for `wide`. Headroom and the physical reserve are unchanged.
- **Vocabulary chunk.** The chunked loss now casts 4,096 rows per step instead of 16,384, which cuts the transient by about 80 MiB. Two wide calculus fits that differed only in chunk size agreed within 1.3e-5 on every held-out row loss after 96 steps, with identical greedy counts on all 72 rows.
- **Earlier attempts.** Three earlier attempts were refused by the memory guard when other applications reduced free RAM: [`domain-4j2x3d5v`](../runs/domain-4j2x3d5v/report.json), [`domain-yzd0qml3`](../runs/domain-yzd0qml3/report.json), and [`domain-cmoic42k`](../runs/domain-cmoic42k/report.json). The third trained successfully before its reload was refused. No partial adapter was used.

**Training runs** (exit 0; every fresh reload reproduced its held-out rows with 0.0 loss and logit error):

| Adapter | Train rows: backbone → adapter | Own held-out validation | Own held-out test | Other experts' rows (val / test) | Validation minimum | Fit time · peak working set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calculus | 1.499 → 0.003 | 1.584 → 1.261 (−0.323) | 1.407 → 1.163 (−0.244) | +0.367 / +0.265 | 0.820 at epoch 3 | 173.5 s · 847.6 MiB |
| Geometry | 1.709 → 0.007 | 1.795 → 2.410 (+0.614) | 1.317 → 1.923 (+0.606) | +0.222 / +0.128 | 1.448 at epoch 2 | 176.8 s · 851.9 MiB |
| Style control | 1.664 → 0.140 | all 32: 1.605 → 1.075 (−0.530) | all 32: 1.737 → 1.262 (−0.475) | — | 0.920 at epoch 6 | 253.9 s · 871.8 MiB |

Both domain adapters memorized their two training constructions and then overfit:

- **Calculus** still ended below the backbone on its own held-out rows. Its greedy accuracy rose from 67.6% to 81.3% on validation and from 72.2% to 80.4% on test.
- **Geometry** ended above the backbone on its own rows, and its test accuracy fell from 75.0% to 64.5%.
- **On other experts' rows,** both domain adapters raised the loss while raising greedy accuracy, a sign of overconfidence on wrong tokens.
- **The style control** trains on one row from each of 8 constructions. It overfit least and improved every held-out group.

**Comparison** (`train compare --profile wide --adapters runs/domain-7rqfeol8 runs/domain-873q5c8d --control runs/domain-vn926vty`, exit 0, worker 142.0 s, peak 1,060.9 MiB). The backbone condition reproduced all three training runs exactly (0.0), and the single-adapter conditions matched within 9.5e-7. The last column is the paired construction-level bootstrap against the control.

| Condition | All 64 rows | In-domain 16 | Off-domain 48 | Calculus rows | Geometry rows | vs control, all (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| backbone | 1.6672 / 64.5% | 1.5414 / 69.4% | 1.7178 | 1.4989 | 1.5891 | +0.559 [+0.417, +0.721] |
| wide style control | **1.1634 / 74.8%** | **0.9749 / 79.2%** | **1.2392** | **0.8693** | **1.0932** | — |
| wide calculus only | 1.8947 / 70.8% | 1.6135 / 77.5% | 2.0079 | 1.2141 | 2.0610 | +0.738 [+0.589, +0.891] |
| wide geometry only | 1.9032 / 68.5% | 2.0421 / 65.9% | 1.8473 | 1.9013 | 2.1998 | +0.724 [+0.596, +0.858] |
| fixed equal mix (= rules Top-2) | 1.5481 / 72.9% | 1.3459 / 76.8% | 1.6294 | 1.0325 | 1.6971 | +0.387 [+0.281, +0.490] |
| prompt learned Top-1 | 1.8107 / 71.6% | 1.5270 / 77.2% | 1.9249 | 1.2141 | 1.8777 | +0.653 [+0.517, +0.787] |
| prompt learned Top-2 | 1.5560 / 73.2% | 1.3452 / 77.1% | 1.6408 | 1.0397 | 1.6876 | +0.394 [+0.290, +0.496] |
| prompt learned Top-1, abstain | 1.6595 / 67.0% | 1.5557 / 75.7% | 1.7013 | 1.2141 | 1.9385 | +0.552 [+0.388, +0.730] |
| prompt rules Top-1 | 1.9135 / 69.6% | 1.6789 / 73.5% | 2.0079 | 1.2141 | 2.1998 | +0.765 [+0.617, +0.902] |
| rules / oracle Top-1, abstain | 1.7067 / 65.7% | 1.6789 / 73.5% | 1.7178 | 1.2141 | 2.1998 | +0.600 [+0.415, +0.788] |

The decision test, on each expert's own held-out constructions (domain adapter minus control):

| Domain adapter | Validation construction | Test construction |
| --- | ---: | ---: |
| Wide calculus | `secant-quadratic` +0.158 | `stationary-quartic` +0.546 |
| Wide geometry | `trapezoid-area` +1.042 | `reflected-point` +1.192 |
| Oracle routing (each row to its own adapter) | worse on all 4 in-domain constructions | mean +0.735 |

**Decision.**

- **The control wins outright.** With 16× capacity, the domain adapters do specialize: calculus gains on calculus rows and both lose on other experts' rows. But the same-budget style control beats each of them on all of that adapter's own held-out constructions, beats every routed or mixed condition by 0.39–0.77 nats per token with intervals well above zero, and lowers held-out loss on all 16 constructions.
- **Data diversity mattered more than domain matching.** One row from each of eight constructions generalized far better than eight rows from two constructions of the same expert. Mixing the two domain adapters (fixed mix, learned Top-2) only partly offsets their overfitting.
- **Domain routing is rejected for this corpus and training budget.** The practical next adapter is a shared adapter trained on diverse rows.

All of this is teacher-forced held-out loss. Generation quality for the wide adapters was not measured.

**Caveat.** The fixed 12-epoch budget was declared to keep validation untouched, and it overfits the domain adapters most: their validation minima came at epochs 2–3, the control's at epoch 6. Selecting each adapter's best epoch on validation would narrow the gap, but would use up the validation construction that the decision test needs.

### Shared adapter on all training rows

The capacity experiment pointed to training-data diversity. This run trains one adapter on everything. The `shared` profile in `configs/training-profiles.yaml` was declared before training:

- **Adapter and rows:** the wide adapter configuration (all seven block-23 projections, rank 8, 183,296 parameters) on all 64 training rows, covering 16 constructions and every expert.
- **Schedule:** learning rate, seeds and dropout as before, batch 1, at most 5 epochs (320 steps).
- **Epoch selection:** the epoch with the lowest validation loss is kept (`domain_select_epoch`). Validation therefore stops being held out, and **the 32-row test split (8 constructions) is the only clean measurement.**
- **Wall limit:** raised to 900 s for the longer run.

**Implementation checks.**

- **Pipeline check** on the random 24-block model: all 320 steps replayed on the full PEFT model, with training loss within 2.9e-6, adapter within 3.9e-7, held-out loss within 9.5e-7, and an exact fresh reload. [Report](../runs/domain-smoke-9tityvq4/report.json). An earlier attempt of the same check ([`domain-smoke-stwnb01n`](../runs/domain-smoke-stwnb01n/domain_fit/result.json)) passed its fit, but was stopped during the reload by another session and has no report.
- **Restore check:** when an earlier epoch is restored, the worker now requires the restored tensors to reproduce that epoch's recorded validation loss within 1e-5, and refuses to save otherwise. On the pretrained run, epoch 1 was selected, and the restored validation loss was identical (0.8332799).
- **`train contrast`:** compares two passed runs on one split from their saved per-row results. It refuses unless the backbone files and dataset hashes match and the backbone rows agree within 1e-4 (here 0.0), then applies the construction-level paired bootstrap.

**Run** (`train domain --profile shared`, exit 0, 524.9 s; [report](../runs/domain-h_nz6ump/report.json)):

- **Memory:** admission required 1,569.1 MiB available, and 2,229.1 MiB was available. All 128 rows were cached through the frozen prefix (81.4 s). The fit worker took 456.2 s with a peak working set of 907.1 MiB and minimum available RAM of 985.4 MiB.
- **Epoch selection:** validation loss by epoch was 0.833, 0.849, 0.961, 0.968, 1.019. Epoch 1 was kept: **64 optimizer steps**, each row seen once.
- **Saved adapter:** 735,008 bytes, SHA-256 `a811c77bcf0e3119…`.
- **Reload:** the fresh worker reproduced all 64 held-out rows with 0.0 error.

| Rows | Backbone | Shared adapter | Change |
| --- | ---: | ---: | ---: |
| Training, 64 | 1.700 / 63.7% | 0.607 / 83.3% | −1.094 |
| Validation, 32 (used for selection) | 1.605 / 65.2% | 0.833 / 78.1% | −0.772 |
| **Test, 32 (clean)** | **1.737 / 63.7%** | **0.964 / 76.3%** | **−0.773** |

**Against the wide style control on the test split** (`train contrast --runs runs/domain-h_nz6ump runs/domain-vn926vty --split test`, exit 0; [report](../runs/contrast-aom3a_04/report.json)). The control scores 1.262 / 74.2% on these rows.

- **Shared minus control:** −0.294 [−0.452, −0.135], lower on 6 of 8 test constructions.
- **Shared minus backbone:** −0.810 [−0.990, −0.666], lower on all 8. The control minus backbone is −0.516 [−0.719, −0.303].

| Expert, test construction | Backbone | Shared | Wide control |
| --- | ---: | ---: | ---: |
| algebra | 1.714 | **0.672** | 1.286 |
| calculus | 1.407 | 0.695 | **0.617** |
| geometry | 1.317 | 0.737 | 0.731 |
| latex | 1.900 | **0.851** | 1.048 |
| manim-api | 2.396 | **1.799** | 2.133 |
| proof | 1.933 | **1.305** | 1.831 |
| repair | 2.072 | **0.811** | 1.159 |
| sequencing | 1.535 | **0.923** | 1.342 |

**Wide LoRA on llama.cpp.** `adapters gguf --adapters runs/domain-7rqfeol8 runs/domain-873q5c8d --profile wide --base quantized --base-outtype f16` (exit 0, 241 s; [report](../runs/gguf-oinwroyf/report.json)) reran the numerical check on the serving base. It used the reused, hash-verified Q4_K_M quantized from the training checkpoint.

- **Why these two adapters:** the wide calculus and geometry adapters have exactly the tensor layout of the shared and control adapters.
- **Conversion:** each adapter converted to 14 LoRA tensors (`attn_q/k/v/output` and `ffn_gate/up/down`), all bit-identical to PEFT.
- **Application, compared with streamed FP32 PyTorch** on held-out positions at scales 0.5, 1 and 2, each adapter alone and a 0.5/0.5 mix:
  - top-1 agreement 0.97–1.00;
  - correlation of adapter-induced log-probability deltas 0.995–0.998;
  - slopes 0.968–1.034.
- **Verdict:** all within the declared criteria (≥ 0.9, ≥ 0.9, and 0.8–1.25). llama.cpp therefore applies MLP LoRA as PyTorch does, and the generation test below can serve the wide adapters.

**Reading.** The selected shared checkpoint used fewer optimizer steps than the control: 64 against 96. Its advantage therefore does not come from more optimization. Sixty-four distinct rows seen once beat eight rows seen twelve times. The shared adapter is now the strongest adapter measured in teacher-forced held-out loss. Whether that changes generated code is the next measurement.

### Generation-level comparison of the rank-4 adapters

`manimgpt adapters generate --adapters runs/domain-iho7kh0g runs/domain-78q5mgve --control runs/domain-4x5adzgx` (exit 0, 31.5 min; [report](../runs/adapter-gen-j46vut6h/report.json)) generated greedy outputs on the 64 held-out prompts:

- **Setup:** the calculus, geometry, and control adapters from the first rank-4 round, served as GGUF LoRA on the training-derived Q4_K_M base (temperature 0, seed 42, 320 tokens, 1,024-token context).
- **Format:** the single-user-message format the adapters were trained with.
- **Conditions:** 384 distinct generations covering every routing condition, plus 64 on the production AWQ backbone.
- **Scoring:** outputs are checked statically and never executed.

**Resume.** An earlier attempt by another session stopped after 308 generations. It predated per-generation records, so its outputs could not be verified for reuse and were regenerated. This run was paused after 65 generations to free the lock for training, then resumed with `--reuse`. Four determinism repeats regenerated live were byte-identical, including one whose original was reused.

| Condition | Static pass | Syntax valid | Manim import | Scene class | Hit 320-token limit | Similarity to reference | Similarity vs control (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| backbone (adapter base) | 1.6% | 20.3% | 4.7% | 1.6% | 43.8% | 0.138 | +0.004 [−0.027, +0.034] |
| calculus only | 6.2% | 28.1% | 6.2% | 6.2% | 34.4% | 0.143 | +0.009 [−0.025, +0.052] |
| geometry only | 0.0% | 10.9% | 3.1% | 0.0% | 35.9% | 0.125 | −0.009 [−0.037, +0.020] |
| fixed equal mix (= rules Top-2) | 1.6% | 10.9% | 4.7% | 1.6% | 37.5% | 0.123 | −0.011 [−0.038, +0.015] |
| prompt learned Top-1 | 0.0% | 17.2% | 3.1% | 0.0% | 26.6% | 0.125 | −0.010 [−0.028, +0.008] |
| prompt learned Top-2 | 0.0% | 12.5% | 4.7% | 0.0% | 28.1% | 0.117 | −0.018 [−0.040, +0.004] |
| prompt rules Top-1 | 6.2% | 21.9% | 6.2% | 6.2% | 34.4% | 0.132 | −0.002 [−0.039, +0.043] |
| learned / rules / oracle Top-1, abstain | 1.6% | 18.8% | 4.7% | 1.6% | 39.1% | 0.123–0.124 | −0.010 to −0.011, intervals include 0 |
| style control | 1.6% | 23.4% | 3.1% | 1.6% | 45.3% | 0.134 | — |
| production AWQ backbone | 0.0% | 17.2% | 6.2% | 0.0% | 46.9% | 0.150 | +0.016 [−0.023, +0.056] |

No condition wrote a statically valid scene for any of the 16 in-domain prompts, and no similarity difference from the control has an interval that excludes zero.

**Why.** The held-out instructions describe the math, not the code. In the training message format, the model answers them as a math tutor:

- **The backbone always starts with prose.** All 64 of its outputs do, and 37 contain no code at all. A typical opening is "To find the secant slope… we need to follow these steps". Others are step lists that run into the token cap.
- **The adapters are too weak to change that.** They lowered teacher-forced loss on the reference code, but at rank 4 on two projections they do not move the first-token decision from prose to `from manim import *`.

Generation quality here is limited by output format, not by which adapter is selected. These are static checks; nothing was rendered.

### GGUF adapter deployment

`manimgpt adapters gguf --adapters runs/domain-iho7kh0g runs/domain-78q5mgve` (exit 1, 175 s; [report](../runs/gguf-cgh3opz8/report.json)) converts the calculus and geometry adapters with llama.cpp's own converter. It then serves them with the installed b12436 `llama-server` and compares next-token log-probabilities against streamed FP32 PyTorch on identical token IDs.

**Converter pinning** (`configs/gguf.yaml`). The source archive `.runtime/llama-source-b12436.zip` was downloaded by the previous agent; its origin URL was not recorded, so its authenticity rests on these checks:

- Its SHA-256 is pinned: `171e3bdc…a3ac6d`.
- Its zip comment records commit `1d2e880bad3f4f2adced6c9f5a3ecf035f7f0f61`, and the installed `llama-server --version` reports commit `1d2e880ba`.
- All 152 extracted converter files (`convert_hf_to_gguf.py`, `convert_lora_to_gguf.py`, `conversion/`, `gguf-py/`) are byte-identical to the archive, and the command refuses any extra `.py` file in that tree.
- The converters run inside the supervised worker with the locked environment. Qwen2 conversion does not import `sentencepiece`.

**Adapter conversion: passed.** Each adapter became a 4-tensor F32 GGUF LoRA with `general.type=adapter`, `adapter.type=lora`, and `adapter.lora.alpha=8.0`. Every tensor (`blk.23.attn_q.weight.lora_a` 4×896, `lora_b` 896×4, `attn_v` `lora_a` 4×896, `lora_b` 128×4) is bit-identical to the PEFT safetensors.

**Serving test.** One server loaded the pinned Q4_K_M base and both adapters; `/lora-adapters` confirmed IDs 0 and 1. The test covered:

- **Rows and positions:** 8 held-out rows (two from each calculus and geometry construction), 4 assistant positions each.
- **Scale vectors:** (calculus, geometry) = (0, 0), (0.5, 0), (1, 0), (2, 0), (0, 1), (0.5, 0.5), set per request through the `lora` field.
- **Requests:** 192 in total, taking 82.6 s, with the top 20 log-probabilities returned for each.

The criteria were declared in the config before measurement. Base top-1 agreement must be at least 0.9. The adapter-induced log-probability change must correlate with PyTorch at r ≥ 0.9 with a slope within [0.8, 1.25].

| Scale (calculus, geometry) | vs training weights: top-1 / median abs log-prob error / delta r / slope | vs dequantized deployment weights (diagnostic) |
| --- | ---: | ---: |
| 0, 0 | 0.969 / 0.272 / — / — | 0.969 / 0.051 / — / — |
| 0.5, 0 | 0.938 / 0.287 / 0.975 / **1.284** | 0.938 / 0.051 / 0.993 / 0.996 |
| 1, 0 | 1.000 / 0.333 / 0.975 / **1.266** | 0.938 / 0.048 / 0.998 / 1.001 |
| 2, 0 | 0.906 / 0.490 / 0.956 / 1.159 | 0.906 / 0.050 / 0.999 / 1.000 |
| 0, 1 | 0.906 / 0.330 / 0.982 / 1.169 | 0.938 / 0.053 / 0.998 / 0.995 |
| 0.5, 0.5 | 0.969 / 0.326 / 0.982 / 1.230 | 0.969 / 0.051 / 0.998 / 1.004 |

**Why the declared check failed.** The deployment GGUF reports `general.name = "Qwen2.5 Coder 0.5B Instruct AWQ"`: Qwen converted it from their AWQ checkpoint, not from the original weights the adapters were trained on.

- **Rescaled norms:** of its 121 unquantized F32 tensors, all 48 RMSNorm weights differ from the training checkpoint, with median ratios of about 1.33–1.61. The 72 biases and the final norm are identical.
- **Why that matters for adapters:** AWQ moves per-channel scale from each norm into the following linear layers. The base model's output barely changes, but a LoRA adapter reads the rescaled activations, so `A·x` becomes `A·(s⊙x)`.
- **What failed:** the declared check failed on the calculus slope at scales 0.5 and 1.0 (1.284 and 1.266). The new provenance gate also fails: every F32 tensor of a deployment base must equal the training checkpoint.

**What the diagnostic shows.** Repeating the PyTorch reference on the dequantized deployment weights removes the mismatch: delta correlation 0.993–0.999 and slopes 0.995–1.004 at every scale, for the second adapter, and for the two-adapter mix. The remaining 0.05-nat log-prob error comes from llama.cpp quantizing activations. So llama.cpp b12436 applies, scales, and combines these GGUF LoRA adapters exactly as PyTorch does on the same base weights. The deployment base is what is wrong for them.

**Bases converted from the training checkpoint.** A BF16 conversion needs about 3 GiB of transient memory for the 136M-parameter embedding. In gguf-py at this commit, `conversion/base.py:1555` upcasts to FP32, and `BF16.quantize_blocks` builds whole-tensor `uint32` and `uint64` temporaries, so it cannot be admitted on this machine. F16 needs about 1 GiB and was converted after the user freed RAM.

- **F16** (`--base converted --base-outtype f16`; exit 0, 137.1 s; [report](../runs/gguf-x220zl02/report.json)).
  - **Conversion:** 9.9 s, peak working set 1,119 MiB, output 994,156,640 bytes, SHA-256 `c03ece73…aa58f662`. It is cached in `models/converted/` with a sidecar recording the snapshot hashes and converter commit.
  - **Tensor verification:** all 290 tensors match the training checkpoint. 121 F32 tensors are exact upcasts. 169 F16 tensors are exactly the converter's BF16→F16 rounding; 116,176 values changed, by at most 3.0e-8.
  - **Serving result:** top-1 agreement 100% in every condition and median absolute log-prob error 0.0017–0.0019 nats (max 0.022). Adapter deltas: r = 1.000, slope 0.9999–1.000, median delta error 0.0001–0.0005 nats.
- **Q4_K_M from that F16** (`--base quantized`; [report](../runs/gguf-cay_hvd3/report.json)).
  - **Quantization:** the installed `llama-quantize` ran as a supervised native process under the Job Object and memory guard. It took 4.1 s and peaked at a 1,639 MiB working set, much of it the input file mapped into memory. Output: 397,807,712 bytes, SHA-256 `3a57848f…227c6131e`.
  - **Provenance gate:** passed, with all 121 F32 tensors identical to the training checkpoint.
  - **Against the training weights (declared):** top-1 0.938–1.000, median base log-prob error 0.23 nats (quantization), delta r 0.982–0.993, and slopes 1.020–1.038. Every criterion passed.
  - **Against the dequantized served weights (diagnostic):** slopes 0.990–1.012.
  - **Server:** 192 requests in 104 s, peak working set 453 MiB.

**Two operational findings during these runs:**

- **A bug in my verification code, now fixed.** The first F16 attempt ([report](../runs/gguf-uot7exmf/report.json)) converted successfully. Its verification worker, however, held whole-tensor copies of the embedding in four forms, reached a 2,390 MiB working set, and was stopped by the guard at the emergency floor (253 MiB available). Verification now compares in row chunks of at most 16 MiB of source data. The dequantized reference also keeps any whole quantized head or tied embedding in raw form, dequantized per chunk, which cut its peak from 1,451 to 803 MiB.
- **System sleep counts against the wall timeout.** One rerun ([report](../runs/gguf-hwlzzf3k/report.json)) overlapped laptop sleep: Windows Kernel-Power events 105/506 at 21:34:55 and 507 at 23:17:13. The guard recorded 185 samples, about 18.5 s of actual running, over 6,150 s of wall time, and on resume it stopped the diagnostic worker because the 600 s deadline had passed. The declared comparison in that run was identical to the others. The final run above was repeated while awake, and its declared and diagnostic metrics are bit-identical to the first quantized run ([report](../runs/gguf-88ywmniz/report.json)).

**Deployment status.** GGUF deployment of these adapters on llama.cpp b12436 is **supported on bases built from the training checkpoint**: the verified F16 conversion and the Q4_K_M quantized from it. It is **not supported on the pinned AWQ Q4_K_M**, which the provenance gate refuses.

Worker peaks during this check:

| Worker | Elapsed | Peak working set |
| --- | ---: | ---: |
| Converter (each) | 4–5 s | 289 MiB |
| Verifier | 8.5 s | 694 MiB |
| Reference | 13.8 s | 759 MiB |
| Dequantized reference | 59.0 s | 806 MiB |

### Tiny sparse-routing reference (synthetic PyTorch reference)

Every number in this section is a synthetic PyTorch reference measurement. None measures Manim quality, the pretrained model, or GGUF behavior.

**Task and data.** Each sequence is `[BOS, tag₁, x₁, tag₂, x₂, tag₃, x₃]`, with a domain tag before every number `x ∈ 0..7`, so domains mix within a sequence. Labels at the number positions are `domain × 8 + f_domain(x)`, using three domains: increment mod 8, reflection about 7, and `2x + 1` mod 8. The seed-42 generator samples 352 distinct sequences without replacement: 192 train, 64 validation, 96 test. Splits share no exact sequence. The test split has 288 supervised tokens; 12 test sequences and 6 validation sequences are single-domain. Dataset SHA-256 `d7ec3584…a37e35`.

**Models.** The shared model is a one-layer causal transformer: width 24, four heads, 5,928 parameters. It was pretrained for 100 AdamW steps on the neutral label `domain × 8 + x` and reached 100% neutral test accuracy, then was frozen. Its hash was checked unchanged after adaptation.

Three independent low-rank experts (rank 4, alpha 8, dropout 0.05, 192 parameters each) were each trained for 100 steps on their own domain's tokens only: 203, 180, and 193 training tokens. Final batch losses were 0.0048, 0.0128, and 0.0037, and every A and B tensor changed (maximum change 0.36–0.48).

As a baseline, one shared adapter of the same rank (192 parameters) was trained on all 576 tokens; its final batch loss was 0.166. Each router is a 24×3 linear map with 72 parameters, trained for 100 steps with the backbone and experts fixed.

**Dispatch and weighting.** Each token computes `s = W_router h` and `p = softmax(s)`, and selects the Top-K experts. The selected weights are `p_e / stopgrad(Σ selected p)`, and the weighted selected deltas are added to the shared hidden state before the frozen output head. Forward weights sum to one, so Top-1 applies weight exactly 1, matching how each expert was trained alone. The detached denominator keeps a differentiable router signal; for Top-1 the backward pass carries `∇ log p_e`.

Dispatch groups tokens per expert with `index_select`, scatters results back with `index_add`, and never calls an expert that received no tokens. Token routers learn from the task loss alone, with no domain labels. The balanced variants add the Switch-style loss `E · Σ f_e P_e` with weight 0.1.

At prompt level there are two methods, mirroring Phase 3. The learned prompt router is a supervised classifier: it predicts the majority domain from the mean hidden state. The rules router ranks the sequence's explicit tags by count, then by first occurrence.

**Results.**

| Condition | K | Validation acc / loss | Test acc / loss | Test mixed / pure acc | Test expert slots | Router entropy | Utilization entropy | Median latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| frozen-base | – | 2.6% / 8.636 | 2.4% / 8.561 | 2.4% / 2.8% | – | – | – | 31 µs |
| shared-adapter | – | 93.8% / 0.454 | 94.8% / 0.359 | 95.6% / 88.9% | – | – | – | 73 µs |
| fixed increment | 1 | 33.9% / 5.739 | 36.5% / 5.538 | 38.1% / 25.0% | 288/0/0 | – | 0.000 | 181 µs |
| fixed reflection | 1 | 37.0% / 3.925 | 36.1% / 3.745 | 36.1% / 36.1% | 0/288/0 | – | 0.000 | 187 µs |
| fixed affine | 1 | 33.3% / 7.414 | 31.9% / 7.506 | 30.6% / 41.7% | 0/0/288 | – | 0.000 | 180 µs |
| uniform-dense | 3 | 58.9% / 1.184 | 58.0% / 1.226 | 59.5% / 47.2% | 288/288/288 | – | 1.099 | 372 µs |
| random Top-1 | 1 | 42.2% / 5.034 | 33.7% / 5.331 | 34.5% / 27.8% | 88/115/85 | – | 1.089 | 343 µs |
| random Top-2 | 2 | 58.9% / 2.118 | 58.3% / 2.106 | 58.7% / 55.6% | 186/204/186 | – | 1.098 | 369 µs |
| prompt rules Top-1 | 1 | 64.6% / 3.083 | 63.5% / 3.282 | 58.3% / 100.0% | 108/99/81 | – | 1.092 | 641 µs |
| prompt rules Top-2 | 2 | 74.0% / 1.017 | 77.4% / 1.169 | 74.2% / 100.0% | 195/189/192 | – | 1.099 | 707 µs |
| prompt learned Top-1 | 1 | 64.1% / 2.927 | 64.6% / 2.908 | 59.5% / 100.0% | 102/114/72 | 0.447 | 1.081 | 421 µs |
| prompt learned Top-2 | 2 | 69.3% / 1.915 | 68.4% / 1.776 | 63.9% / 100.0% | 171/210/195 | 0.447 | 1.095 | 544 µs |
| token learned Top-1 | 1 | 67.7% / 1.785 | 76.7% / 1.266 | 75.8% / 83.3% | 110/118/60 | 0.615 | 1.060 | 439 µs |
| token learned Top-2 | 2 | 100.0% / 0.006 | 100.0% / 0.006 | 100.0% / 100.0% | 160/239/177 | 0.507 | 1.083 | 407 µs |
| token Top-1 + balance | 1 | 82.3% / 0.676 | 81.6% / 0.680 | 82.1% / 77.8% | 101/95/92 | 0.600 | 1.098 | 382 µs |
| token Top-2 + balance | 2 | 94.8% / 0.099 | 91.7% / 0.186 | 91.3% / 94.4% | 180/209/187 | 0.595 | 1.097 | 475 µs |
| oracle token Top-1 | 1 | 100.0% / 0.003 | 100.0% / 0.004 | 100.0% / 100.0% | 101/95/92 | – | 1.098 | 329 µs |

Entropies are in nats; the maximum for three experts is 1.099. Latency is the median of 30 warm repeats over the 288-token test batch. It covers routing, dispatch, and the output head, and excludes the shared backbone, whose encode took 483 µs per batch.

**Findings.**

- **Experts generalize; token routing beats prompt routing.** Learned token Top-2 matched the oracle router on held-out data, so the independently trained experts generalize when routed correctly. On mixed sequences, both prompt-level methods trail token routing, because a single expert per sequence cannot fit tokens from other domains.
- **The shared adapter is competitive at matched size.** With 192 parameters, the same as one expert, it reached 94.8% on test without any routing.
- **Top-1 underperforms because of weak exploration.** Learned token Top-1 reached only 67.7% / 76.7% (validation / test). Its router loss plateaued around 1.7–2.0 and one expert was underused (60 of 288 test slots).
- **Load balancing helps Top-1 but hurts Top-2.** The balance loss raised Top-1 to 82.3% / 81.6% and evened utilization (entropy 1.098). It lowered Top-2 from 100% to 94.8% / 91.7%.
- **Sparse dispatch is slower at this scale.** Grouped dispatch processed exactly tokens × K rows (288 for Top-1, 576 for Top-2, versus 864 for dense), but its Python grouping overhead made it slower than the shared adapter (73 µs). No speed benefit is claimed.

**Router-budget sensitivity.** `--router-steps 400` reused the same backbone and expert tensors (identical SHA-256 for all six non-router files) and retrained only the routers:

| Router | Validation acc, 100 → 400 steps | Test acc, 100 → 400 steps |
| --- | ---: | ---: |
| prompt learned Top-1 | 64.1% → 64.6% | 64.6% → 63.9% |
| prompt learned Top-2 | 69.3% → 68.2% | 68.4% → 65.3% |
| token learned Top-1 | 67.7% → 65.6% | 76.7% → 70.5% |
| token learned Top-2 | 100.0% → 100.0% | 100.0% → 100.0% |
| token Top-1 + balance | 82.3% → 82.3% | 81.6% → 79.9% |
| token Top-2 + balance | 94.8% → 95.3% | 91.7% → 91.7% |

With four times the budget, token Top-1 did not improve. Its gap comes from optimization through a single selected expert, not from a short training run.

**Verification.**

| Check | Result |
| --- | --- |
| Sparse dispatch versus dense masked reference (trained token Top-1 and Top-2) | maximum absolute error 0.0 (tolerance 1e-6) |
| Rows per expert equal selected slots; unselected experts skipped | passed; with every token routed to expert 0, calls were 1/0/0 |
| Rows processed = tokens × K, for every routed condition and both splits | passed |
| Forward weights sum to one | Top-1 deviation 0.0; Top-2 5.96e-8 |
| Router gradients finite and nonzero | Top-1 L2 0.774; Top-2 L2 0.011 |
| Fresh-process reload of all 10 safetensors modules: hash check, rebuild from a different seed, regenerate held-out data, reproduce outputs | 17 conditions, maximum logit error 0.0 (tolerance 1e-6); selected experts identical |
| Determinism: two separate default runs | all 10 artifact SHA-256 values identical |

**Saved tensors.** All are in the ignored `runs/reference-jfuw06oa/train/` folder. Backbone: 25,008 bytes, 5,928 parameters. Each expert and the shared adapter: 912 bytes, A `4×24` plus B `24×4`. Each router: 360 bytes, `3×24`. The held-out outputs file has SHA-256 `1d399dbe…20cc00e`, and the manifest is `synthetic-manifest.json`.

**Timing and RAM.** Training worker: 4.8 s, of which imports took 1.97 s, pretraining 1.03 s, expert fits 0.20 s, router fits 0.48 s, and evaluation 0.40 s. Its peak working set was 269.5 MiB and minimum available RAM 1,588.4 MiB. The reload worker took 2.5 s with a 207.3 MiB peak. The whole command took 7.6 s. Differences between conditions are below what process-level sampling can resolve, so RAM is reported per stage, not per condition.

## Reproduction

Setup with network access, run once:

```powershell
uv sync --locked --python 3.14 --link-mode copy
uv run --locked python scripts/fetch.py --training
uv sync --project experiments/cpu --locked --extra pretrained --link-mode copy
```

Offline runs, from the project root:

```powershell
uv run --offline --no-sync manimgpt train adapter --dry-run
uv run --offline --no-sync manimgpt train adapter --dry-run --pipeline-check
uv run --offline --no-sync manimgpt train adapter --dry-run --pipeline-check --streamed
uv run --offline --no-sync manimgpt train adapter --dry-run --streamed
uv run --offline --no-sync manimgpt train adapter --dry-run --precision bfloat16 --offload-frozen
uv run --offline --no-sync manimgpt train domain --pipeline-check
uv run --offline --no-sync manimgpt train domain
uv run --offline --no-sync manimgpt train domain --expert geometry
uv run --offline --no-sync manimgpt train compare --adapters runs/domain-iho7kh0g runs/domain-78q5mgve
uv run --offline --no-sync manimgpt train domain --expert mixed-control
uv run --offline --no-sync manimgpt train compare --adapters runs/domain-iho7kh0g runs/domain-78q5mgve --control runs/domain-4x5adzgx
uv run --offline --no-sync manimgpt train domain --pipeline-check --profile wide
uv run --offline --no-sync manimgpt train domain --profile wide --expert calculus
uv run --offline --no-sync manimgpt train domain --profile wide --expert geometry
uv run --offline --no-sync manimgpt train domain --profile wide --expert mixed-control
uv run --offline --no-sync manimgpt train compare --profile wide --adapters runs/domain-7rqfeol8 runs/domain-873q5c8d --control runs/domain-vn926vty
uv run --offline --no-sync manimgpt adapters gguf --adapters runs/domain-iho7kh0g runs/domain-78q5mgve
uv run --offline --no-sync manimgpt adapters gguf --adapters runs/domain-iho7kh0g runs/domain-78q5mgve --base converted --base-outtype f16
uv run --offline --no-sync manimgpt adapters gguf --adapters runs/domain-iho7kh0g runs/domain-78q5mgve --base quantized --base-outtype f16
uv run --offline --no-sync manimgpt train reference
uv run --offline --no-sync manimgpt train reference --router-steps 400
uv run --offline --no-sync python -m unittest discover -s tests -v
experiments/cpu/.venv/Scripts/python.exe -m unittest discover -s tests -p "test_phase_four.py" -v
```

The project interpreter ran 68 tests: 56 passed and 12 PyTorch tests were skipped. The research interpreter ran all 34 Phase 4 tests and they passed. These include:

- the attention/MLP module-path mapping and its refusal of unsupported modules;
- `wide` profile loading and its refusal of unknown profiles or fields;
- MLP target shapes read from the header;
- the shared vocabulary chunk;

- chunked verification of a converted F16 base, which accepts the converter's exact rounding and rejects a single altered value;

- converter pinning against a wrong hash, a modified file, or a planted module;
- the converted-GGUF hash recheck before serving;
- the log-probability delta comparison;
- the deployment-base provenance gate on synthetic GGUF files with AWQ-style rescaled norms;

- the seeded one-row-per-expert control selection;

- the adapter routing policies;
- the construction-level paired bootstrap;
- every provenance refusal before adapters are combined;

- the real-tokenizer check for prompt prefix and masking;
- the chunked loss and gradient against full-logit cross-entropy;
- the offset reader against safetensors;
- a streamed-versus-full Qwen2 loss match;
- the checksummed, construction-disjoint domain data loader;
- the cached-prefix memory budget. Workers run the research environment's base interpreter (`-I -S`) under a one-process Job Object with a CPU-time cap and a 4,096 MiB commit cap. They hold the project heavy-work lock shared with inference and rendering, and run offline (`HF_HUB_OFFLINE=1`). Model-generated Manim code is never executed.

## Files

- `src/manimgpt/training/supervise.py`: lock, full-model and streamed stage budgets from the header, FP32 → BF16 admission sequence, `StageWatch` per-stage memory attribution, pipeline and equivalence checks, and fresh-process reference reload.
- `src/manimgpt/training/_worker.py`: child entry point with start/end/failed stage events and exit code 2 for in-worker admission refusal.
- `src/manimgpt/training/gguf.py` and `gguf_worker.py` implement `manimgpt adapters gguf`:
  - converter pinning, supervised conversions, and a cached converted base;
  - GGUF tensor verification against safetensors and PEFT, and the deployment-base provenance gate;
  - streamed FP32 references from the training weights and from the dequantized deployment GGUF;
  - per-request LoRA scale requests to `llama-server` and the declared comparison.

  `configs/gguf.yaml` pins the converter and declares the criteria. `models/loader.py` gains `extra_args` and `lock_held`. `streamed.py` accepts any weight reader.
- `src/manimgpt/evaluation/adapter_generation.py` implements `manimgpt adapters generate`:
  - greedy generation on the 64 held-out prompts in the training message format, through the registered `coder-0.5b-train-q4` adapter base (`configs/models.yaml`, status `adapter-base`), using per-request LoRA scales for every adapter and routing condition;
  - the production AWQ backbone as a reference;
  - static, non-executing scoring: syntax, Manim import, a scene class, token-limit hits, similarity to the reference, and overlap of called APIs;
  - a determinism check, a run manifest, and `--reuse` of interrupted runs under an identical manifest.

  `hardware/power.py` holds a Windows keep-awake request during the run. `models/inference.complete` accepts extra request fields.
- `src/manimgpt/training/domain.py`: cached-prefix domain trainer, per-expert held-out evaluation of backbone and adapter, PEFT save, fresh reload comparison, and the full-PEFT multi-step replay. It also holds the held-out adapter comparison: merged per-row deltas, memoized evaluations, the paired bootstrap, and cross-run checks.
- `src/manimgpt/training/adapter_routing.py`: torch-free restricted and abstaining prompt routing over the available adapters, plus the construction-level paired bootstrap. `supervise.py` adds `adapter_provenance`, the seeded `mixed-control` row selection, and `train compare` with `--control`. `cli.py` adds `train domain --expert`. `settings.py` defines `CONTROL_EXPERT`. `configs/training.yaml` and `settings.py` add `domain_expert`, `domain_max_sequence_length`, `domain_epochs`, and `domain_learning_rate`.
- Capacity experiment:
  - `settings.py` adds the attention/MLP module-path helpers (`local_module`, `module_path`, `target_paths`) and `load_profile`.
  - `configs/training-profiles.yaml` declares the `wide` profile, and `cli.py` adds `--profile` to `train domain` and `train compare`.
  - `supervise.py` admits each domain worker on its own budget.
  - `streamed.py` adds `resident_targets` / `target_dimensions` and the 4,096-row vocabulary chunk.
- `src/manimgpt/training/streamed.py`: offset-read safetensors loader, streamed Qwen2 prefix, resident target blocks, chunked tied-head cross-entropy with a custom backward, PEFT-format save and reload, and the full-PEFT equivalence check.
- `src/manimgpt/training/cpu_feasibility.py`: fixture encoding and masking, PEFT fit/reload worker, module inspection, gradient versus weight-decay update provenance, BF16 real-block probe, and 24-block random Qwen2 builder.
- `src/manimgpt/routing/sparse_router.py`: renormalized Top-K routing with a detached denominator, grouped dispatch with tracing, dense masked reference, and load-balance loss.
- `src/manimgpt/training/reference.py`: synthetic task, backbone, independent experts, routers, 17 conditions, checks, and save/reload.
- `src/manimgpt/training/settings.py`, `gate_fixtures.yaml`, `assets.py` (`safetensors_header`), `hardware/windows_job.py` (`limited_job`), `hardware/monitor.py` (samples returned to subclasses), `cli.py`, `configs/training.yaml`, `tests/test_phase_four.py`, and this report.

## Versions and hashes

- **Research environment:** torch 2.9.1+cpu, transformers 4.57.3, PEFT 0.18.0, accelerate 1.12.0, safetensors 0.6.2, NumPy 2.2.6, tokenizers 0.22.2, psutil 7.2.2, PyYAML 6.0.3. `experiments/cpu/uv.lock` SHA-256 `6792120f…da2445`. An offline `uv sync --dry-run` resolves 31 locked packages and reports one extra installed package, `sentencepiece 0.2.1`, that is not in the lock. It was probably installed for the previous agent's converter run. The workers do not import it, and the locked sync above removes it.
- **Backbone:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. `model.safetensors` SHA-256 `f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44`; `tokenizer.json` SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`.
- **Gate fixtures:** `gate_fixtures.yaml` SHA-256 `62d971a6dd40b0ab20055c06c20f3595c0f4f6e061ef0cb8b7aadd2ff18a8830`.
- **Phase 2 corpus:** recipe `ccc3401a…ed5f2c`; splits train `8af19319…579b317`, validation `2207e7f0…a2fd32`, test `755efc99…af297c`.
- **ManimBench-Lite v1:** frozen SHA-256 `bdc62aa97844b513cb2d1d3370e4f3d54b344828ef7156063104d7003f825afe`, held out and unused here.
- **Phase 3 prompt router:** `943c5fa9…913d3ff`.
- **Synthetic reference dataset:** `d7ec3584ba09a309a2ebb1161f47e441e3cc59502b0e299e3bdd1f6112a37e35`.

## Next engineering step

Stop pursuing per-domain experts for this corpus. With 16× capacity the domain adapters specialized but lost to a same-budget style control on every one of their own held-out constructions. The measured lever is training-data diversity, not domain matching.

The next training experiment is one shared adapter, using the `wide` profile:

1. **Train on all 64 training rows** (16 constructions from every expert) instead of 8.
2. **Select the step budget on validation**, now that no per-expert decision needs the validation constructions, and report test once.
3. **Compare** against the backbone and the wide control on all 64 held-out rows with the same paired bootstrap.
4. **Evaluate at generation level** before making any Manim quality claim. The rank-4 generation run shows the first token decides the outcome, so measure the shared and wide-control adapters' static pass rate directly. That needs `--profile` support in `adapters gguf` and `adapters generate`, and a GGUF conversion check for the MLP LoRA tensors. Also add the backbone with the project's "improved" system prompt as a reference condition.

More held-out constructions per expert would still sharpen any future per-domain test, but they are no longer the blocking question.

The GGUF path is now verified, so generation-level evaluation is possible. Two steps make it usable:

1. **Register the base.** Add the training-derived Q4_K_M (`models/converted/…-Q4_K_M.gguf`, SHA-256 `3a57848f…227c6131e`) to `configs/models.yaml` as the adapter-serving model. Keep the AWQ file for adapter-free inference only, since the provenance gate refuses it for adapters.
2. **Run generation-level conditions.** Serve the adapters with `--lora`, then compare the backbone, the shared control adapter, and any routed adapter set by setting per-request `lora` scales. Use the same generation settings, static checks, and held-out prompts for every condition. Only then make Manim generation-quality claims.

For routing, the next measurement is a better-explored token Top-1 signal, such as noisy Top-K or a dense warm start, on the same frozen backbone and expert set.
