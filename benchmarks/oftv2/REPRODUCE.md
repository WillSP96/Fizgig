# Reproduce or audit the study

[Results](RESULTS.md) · [Methods](METHODOLOGY.md) · [Training guide](../../docs/oftv2.md)

## Start here: public evidence only (CPU)

The Git-tracked folder is a historical results archive, not a standalone training benchmark. No archive download, GPU, model weights or ComfyUI are required for the following two commands. From the repository root, use Python 3.12 and install Pillow (with WebP support) and pytest if missing:

```sh
python -m pip install pillow pytest
python checks/oftv2/benchmark_report.py --output benchmarks/oftv2
python -m pytest -q checks/oftv2/test_benchmark_report.py
```

The first command is read-only: it verifies listed public SHA-256 hashes, decodes contact sheets, checks dimensions and sheet hashes, and checks tile positions and recorded source/checkpoint hash links. It does not verify original source bytes unless `--root` is supplied. It prints a summary and exits zero on success; errors exit nonzero. It does not execute model code, generate images, recalculate metrics, or judge image quality. Expect seconds on a typical local disk.

The second command runs 13 report-utility test cases using temporary synthetic images, not OFTv2 weights:

| Cases | What is tested |
| --- | --- |
| 1 | Aspect-preserving fit, native crop, invalid crop and oversized label rejection |
| 1 | Repeatable manifest, missing metadata as null, no overwrite, changed source and sheet detection |
| 8 | Rejection of unsafe or malformed relative paths |
| 1 | Symlink traversal rejection (may skip where symlinks are unavailable) |
| 1 | Copy mismatch detection and no overwrite |
| 1 | Rejection of an image whose recorded passing report has the wrong hash |

Use `python -m pytest -v checks/oftv2/test_benchmark_report.py` to see individual cases. These tests do not validate training or inference. The existing implementation tests under `checks/oftv2/test_*.py` are separate; they require the repository source and relevant test dependencies. No unified `run_benchmark.py` command exists in the supplied checks tree.

## Historical reproduction: public artifacts and external dependencies

The [public Hugging Face artifact archive](https://huggingface.co/datasets/Chocoholic96/fizgig_oftv2_hf) contains retained datasets, original evaluation images, adapter checkpoints, research code and records. It is separate from Git and is not a complete copy of the historical snapshot. Some caches, internal optimizer/checkpoint states and redundant exports were omitted. Consult the dataset's README, licensing notices and manifests for its actual contents. Exact training continuation is not supported by the public archive alone.

### Download and restore

From the Git repository root, install the Hugging Face CLI and download the dataset into a separate directory. The following commands work with a Python environment on Windows or Linux:

```sh
python -m pip install -U huggingface_hub
hf download Chocoholic96/fizgig_oftv2_hf --repo-type dataset --local-dir ./oftv2-artifacts
```

For a repeatable download, add `--revision <commit-sha>` using the dataset revision shown on Hugging Face. Record that revision in your audit. Allow space for both the download and restored files; restoration expands deduplicated aliases.

If the downloaded dataset includes `tools/regenerate_sha256sums.py`, verify its published checksums with:

```sh
python ./oftv2-artifacts/tools/regenerate_sha256sums.py --check
```

For the experiment-first publication layout, list and restore the retained historical paths using the included restoration utility:

```sh
python ./oftv2-artifacts/tools/restore_workspace.py --list
python ./oftv2-artifacts/tools/restore_workspace.py ./oftv2-restored --prefix workspace/
```

The restore destination must not already exist. The resulting `oftv2-restored/workspace/` contains original relative paths. The utility verifies restored file hashes. Restore the full retained workspace for cross-experiment dependencies. If the downloaded revision instead uses an earlier category-first layout, consult its manifest and restoration instructions before proceeding; do not pass the publication directory directly as the historical workspace.

Paths in the manifest and selection recipe are historical identifiers relative to that archived workspace, not missing files that Git should contain. The source map in `manifest.json` is the exact inventory of files needed for full source-hash verification. Model weights, Python environment and ComfyUI may be separate from the snapshot. Do not substitute arbitrary data or checkpoints for a historical reproduction.

From the Git repository root, point the report tool at the restored workspace. A new build requires a nonexistent destination with an existing parent. The historical release used Pillow 13.0.0; font rendering and encoder versions can affect derived hashes. The tool renders the sheets and rebuilds the manifest. It copies the curated text and numerical extracts listed by the recipe as fixed inputs. It does not run training or recalculate them.

```sh
python checks/oftv2/benchmark_report.py --root ./oftv2-restored/workspace --output benchmarks/oftv2
python checks/oftv2/benchmark_report.py --root ./oftv2-restored/workspace --recipe benchmarks/oftv2/configs/selection.json --output ./oftv2-rebuilt
```

The first command verifies the original source bytes against the Git-tracked manifest. Missing or changed source files are audit failures, not evidence of successful reproduction. The second command rebuilds the curated report from historical inputs; it may reproduce the earlier documentation rather than this updated access guide.

For an independent check of [pixel differences](metrics/replay.json), pair each named research PNG in the Success First run's `images` folder with the corresponding replay in `output_loras/oft-full/evaluation/images`. Replace the replay prefix `original_` with `integration_` for the second comparison. Decode to RGB before subtraction. The original 64 inputs and replay images are indexed by SHA-256 in the [manifest](manifest.json).

## External inputs and historical dependencies

Work in a separate restored copy. Keep the downloaded archive immutable. Preserve the directory structure and use Windows long-path support where necessary. The [source configuration](configs/p_full.json) gives full SHA-256 values for MOSS Image Base BF16, the INT8 ConvRot inference model, Qwen 3.5 9B INT8 ConvRot and Flux2 small VAE. Shared weights, the original external candidate uploads, the Windows Python environment, ComfyUI installation and its OFT extension must be supplied separately if needed. The [historical loader record](metrics/gates.json) gives commits for that probe only. Use the project's [requirements](../../requirements.txt) and [test dependencies](../../checks/requirements.txt). The historical runtime and the Linux test runtime differ.

The research root is `OFT_Success_First_External/runs/oft_success_first_external_v1`. Verify `dataset/approved_manifest.json` against the approved digest in the configuration. Restore the retained 128 images, captions, masks, eight qualification examples, and 192 universal and 64 related bank entries. Historical execution also requires text and image caches, teacher cache and original checkpoint states as applicable. Regenerate omitted caches using the original configuration where supported; obtain missing indispensable states separately or stop that reproduction step. The [integration settings](configs/integration.json) describe the local dataset and reference groups. The reference runner expects the archived sibling packages including R6C C R2 and Overnight. Absolute paths in historical jobs, scripts, manifests and caches reflect the original machine. Resolve them in a working copy and revalidate model and data identities. Do not bypass approval or digest checks.

## Historical workflow

These are the original package entry points in order, preserved for reference. They are conditional on the required inputs being available; the public archive alone does not establish that every stage is runnable. Inspect the archived package README, review sheets and approval state before advancing each stage. The bank command is for an additional review round when needed. The completed run used a separate recovery script after interruption. Only use that script for the corresponding incomplete run with the committed E2 state, never on top of a later milestone.

```powershell
.\OFT_Success_First_External\run_success.ps1 -Stage Preflight
.\OFT_Success_First_External\run_success.ps1 -Stage Prepare
.\OFT_Success_First_External\run_success.ps1 -Stage Concept
.\OFT_Success_First_External\run_success.ps1 -Stage Bank -Round 1
.\OFT_Success_First_External\run_success.ps1 -Stage Train
# Interrupted training only
.\OFT_Success_First_Recovery\run_recovery.ps1
```

The recorded recovery boundary was `trials/P_full/train_c5e0392a/probe-000002-state`; do not attempt recovery unless that complete state is available. The E4 and E8 exports came from `trials/P_full/resume_e02_c36ea861`. The [milestone audits](metrics/p_full.json) give full hashes. The experimental implementation is bundled under the research package's `fg` directory.

## Integrated implementation (historical qualification)

The [CPU comparison](../../checks/oftv2/compare_benchmark.py) requires the restored research packages and E8 checkpoint. The [Windows validator](../../checks/oftv2/validate_windows.py) requires the local CUDA environment for training. Run ComfyUI on loopback port 7821 for sentinel and evaluation, and set `$env:COMFY_LORAS` to its writable LoRA directory. These commands create new files and may stage adapters for inference. Use new output paths. Retain `oft-full` under its original name for the archived comparisons.

```powershell
$python = ".\venv\Scripts\python.exe"
$check = ".\checks\oftv2\validate_windows.py"
& $python .\checks\oftv2\compare_benchmark.py
& $python $check smoke .\output_loras\new-smoke
& $python $check sentinel .\output_loras\new-smoke --loras $env:COMFY_LORAS
& $python $check full .\output_loras\new-full
& $python $check evaluate .\output_loras\new-full --loras $env:COMFY_LORAS
```

The CPU comparison checks 256 reference schedule entries, eight exact output/gradient/AdamW/EMA comparisons against research arithmetic, and audits the historical E8 export. Smoke trains eight images for two epochs and resumes from epoch one; full trains the approved 128-image dataset for eight epochs. Sentinel and evaluate generate new images through ComfyUI, saving them under the output directory in `sentinel/` or `evaluation/`. The full evaluation compares base, original and integrated E2/E4/E8 images. Historical smoke training took about 9 minutes and full training about 4 hours 56 minutes on the RTX 3070 Ti; inference adds time. These are recorded runtimes, not guarantees. The scripts resolve research packages relative to the repository root and use archived model paths, so restore a separate working copy before running.

Check loss records, raw and EMA resume differences, exported shapes, repeated sentinel history, zero strength and the matched images before interpreting the result. Missing external dependencies or changed precision, drivers, seeds, model files and sampler implementations can prevent reproduction. No new training or generation is needed to read this report.
