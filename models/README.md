# Model weights

The model checkpoints and adapters used in this project are stored here. Git LFS holds the model binaries. Install Git LFS before cloning, then run `git lfs pull` after cloning if the clone initially contains LFS pointer files. A full checkout transfers about 8.6 GiB; use the selective pull command in the root README to download one model instead.

| Model asset | Location | Size | License or origin |
| --- | --- | ---: | --- |
| Qwen2.5-Coder 0.5B, Q4_K_M | `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | 491 MB | Apache-2.0 |
| Qwen2.5-Coder 1.5B, Q4_K_M | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | 1,117 MB | Apache-2.0 |
| Qwen2.5-Coder 3B, Q2_K | `qwen2.5-coder-3b-instruct-q2_k.gguf` | 1,377 MB | Qwen Research License |
| Qwen2.5-Coder 3B, Q3_K_M | `qwen2.5-coder-3b-instruct-q3_k_m.gguf` | 1,724 MB | Qwen Research License |
| Qwen2.5-Coder 3B, Q4_K_M | `qwen2.5-coder-3b-instruct-q4_k_m.gguf` after restoration | 2,105 MB | Qwen Research License |
| Qwen2.5-Coder 0.5B pretrained snapshot | `coder-0.5b-training-ea3f2471cf1b/` | 1,006 MB | Apache-2.0 |
| Qwen2.5-Coder 0.5B project conversion, F16 | `converted/coder-0.5b-training-ea3f2471cf1b-f16-1d2e880ba.gguf` | 994 MB | Apache-2.0 |
| Project quantization of the training snapshot, Q4_K_M | `converted/coder-0.5b-training-ea3f2471cf1b-f16-1d2e880ba-Q4_K_M.gguf` | 398 MB | Apache-2.0 |
| Trained LoRA adapters | `adapters/` | Under 1 MB each | Apache-2.0 base checkpoint |

The Qwen 3B weights are split into Git LFS parts because GitHub limits individual LFS files to 2 GB for this account. Restore the model after cloning by running:

```powershell
uv run --no-sync python scripts/restore_large_models.py
```

The restore command checks each part, the combined byte count and the pinned SHA-256 before writing the model. It preserves every part and refuses to overwrite an existing file that does not match the pinned checksum.

The seven research adapters that completed training, reload, and declared checks are under `adapters/`. This includes rank-4 calculus and geometry adapters, their mixed control, wide rank-8 variants, and the shared adapter. The `training-gate` directory contains the separate one-step pretrained LoRA pipeline gate. `llama-cpp-wide/` includes the converted calculus and geometry GGUF adapters from the passing conversion checks. The nested sparse-routing directories contain the trained weights and reload fixtures for the project's synthetic reference tests. Those deliberately small synthetic weights demonstrate the test pipeline. They are not Manim models. Router JSON models are in the root `adapters/` directory. Every model artifact includes its configuration or a provenance record with the exact base model revision and hash, dataset split hashes, and source experiment identifier.

The 3B weights are distributed under the included [Qwen Research License](licenses/QWEN-RESEARCH-LICENSE.txt). That license permits distribution for non-commercial purposes when its conditions are met. Read it before using or redistributing these weights. The pretrained 0.5B snapshot carries its upstream Apache-2.0 license in its model directory.
