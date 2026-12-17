# Reproduce or audit the study

[Results](RESULTS.md) · [Methods](METHODOLOGY.md) · [Training guide](../../docs/oftv2.md)

## CPU evidence checks

From the repository root use Python 3.12 with Pillow and WebP support. The release used Pillow 13.0.0. Font rendering and encoder versions can affect derived hashes. The [utility](../../checks/oftv2/benchmark_report.py) checks the release without any private data.

```sh
python checks/oftv2/benchmark_report.py --output benchmarks/oftv2
python -m pytest -q checks/oftv2/test_benchmark_report.py
```

For a full audit, point the tool at the private snapshot's `workspace` directory. A new build requires a nonexistent destination with an existing parent. The tool renders the sheets and rebuilds the manifest. It copies the curated text and numerical extracts listed by the recipe as fixed inputs. It does not run training or recalculate them.

```sh
python checks/oftv2/benchmark_report.py --root "$SNAPSHOT/workspace" --output benchmarks/oftv2
python checks/oftv2/benchmark_report.py --root "$SNAPSHOT/workspace" --recipe benchmarks/oftv2/configs/selection.json --output ./oftv2-rebuilt
```

For an independent check of [pixel differences](metrics/replay.json), pair each named research PNG in the Success First run's `images` folder with the corresponding replay in `output_loras/oft-full/evaluation/images`. Replace the replay prefix `original_` with `integration_` for the second comparison. Decode to RGB before subtraction. The original 64 inputs and replay images are indexed by SHA-256 in the [manifest](manifest.json).

## Private inputs

Work in a separate restored copy. Keep the snapshot immutable. Preserve the directory structure and use Windows long-path support where necessary. The [source configuration](configs/p_full.json) gives full SHA-256 values for MOSS Image Base BF16, the INT8 ConvRot inference model, Qwen 3.5 9B INT8 ConvRot and Flux2 small VAE. Shared weights, the original external candidate uploads, the Windows Python environment, ComfyUI installation and its OFT extension must be supplied separately if needed. The [historical loader record](metrics/gates.json) gives commits for that probe only. Use the project's [requirements](../../requirements.txt) and [test dependencies](../../checks/requirements.txt). The historical runtime and the Linux test runtime differ.

The research root is `OFT_Success_First_External/runs/oft_success_first_external_v1`. Verify `dataset/approved_manifest.json` against the approved digest in the configuration. Restore the 128 images, captions, masks, eight qualification examples, 192 universal and 64 related bank entries, text and image caches, teacher cache and original checkpoint states. The [integration settings](configs/integration.json) describe the local dataset and reference groups. The reference runner expects the archived sibling packages including R6C C R2 and Overnight. Absolute paths in historical jobs, scripts, manifests and caches reflect the original machine. Resolve them in a working copy and revalidate model and data identities. Do not bypass approval or digest checks.

## Historical workflow

These are the original package entry points in order. Inspect the archived package README, review sheets and approval state before advancing each stage. The bank command is for an additional review round when needed. The completed run used a separate recovery script after interruption. Only use that script for the corresponding incomplete run with the committed E2 state, never on top of a later milestone.

```powershell
.\OFT_Success_First_External\run_success.ps1 -Stage Preflight
.\OFT_Success_First_External\run_success.ps1 -Stage Prepare
.\OFT_Success_First_External\run_success.ps1 -Stage Concept
.\OFT_Success_First_External\run_success.ps1 -Stage Bank -Round 1
.\OFT_Success_First_External\run_success.ps1 -Stage Train
# Interrupted training only
.\OFT_Success_First_Recovery\run_recovery.ps1
```

Use `trials/P_full/train_c5e0392a/probe-000002-state` for the recorded boundary. The E4 and E8 exports came from `trials/P_full/resume_e02_c36ea861`. The [milestone audits](metrics/p_full.json) give full hashes. The experimental implementation is bundled under the research package's `fg` directory.

## Integrated implementation

The [CPU comparison](../../checks/oftv2/compare_benchmark.py) requires the private research packages and E8 checkpoint. The [Windows validator](../../checks/oftv2/validate_windows.py) requires the local CUDA environment for training. Run ComfyUI on loopback port 7821 for sentinel and evaluation, and set `$env:COMFY_LORAS` to its writable LoRA directory. These commands create new files and may stage adapters for inference. Use new output paths. Retain `oft-full` under its original name for the archived comparisons.

```powershell
$python = ".\venv\Scripts\python.exe"
$check = ".\checks\oftv2\validate_windows.py"
& $python .\checks\oftv2\compare_benchmark.py
& $python $check smoke .\output_loras\new-smoke
& $python $check sentinel .\output_loras\new-smoke --loras $env:COMFY_LORAS
& $python $check full .\output_loras\new-full
& $python $check evaluate .\output_loras\new-full --loras $env:COMFY_LORAS
```

Check loss records, raw and EMA resume differences, exported shapes, repeated sentinel history, zero strength and the matched images before interpreting the result. Missing external dependencies or changed precision, drivers, seeds, model files and sampler implementations can prevent reproduction. No new training or generation is needed to read this report.
