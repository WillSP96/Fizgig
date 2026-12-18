# MOSS Image OFTv2

Under Training, choose MOSS Image Base, Standard training and OFTv2 in Network. Start with block size 16 and full targets. Attention-only excludes feed-forward layers. Each of Q, K and V has its own rotation. Select the original BF16 transformer. Explicit INT8 uses weight-only quantization with BF16 activations. Auto uses the existing hardware planner. Rotation arithmetic runs in FP32. Batch size is one, with gradient accumulation available.

Masked training supports **Reduce the background sent through the model**. Auto follows the MOSS setting for your GPU. Half and quarter keep the subject and a surrounding ring, then sample the remaining background each step. The frozen prior and the adapter use the same tokens. DOP and reference examples still use the full image. Resume with the same effective fraction. For checkpoints from before this option, choose Off to keep every token.

Under Masked training, the background floor controls ordinary loss outside the mask. The prior weight separately matches the frozen model there. A full mask leaves no outside area. Under Subjects, enable the trigger-free option to use DOP and check the trigger and class replacement. Its weight applies to each additional pass and the interval counts microbatches.

For **Reference preservation**, select one or both separate folders of still images. Give each image a unique filename stem and a nonempty caption with the selected caption extension. Write the caption exactly as the base should see it, without the training trigger. Keep reference folders outside the training dataset. Conventional regularisation is incompatible. Each bank has a weight and number of passes per 16 microbatches. The frequencies are independent, so both banks can run on one step. A weight of zero disables that bank's loss. The log shows reference input counts, teacher hits and misses, and student losses. A miss costs a frozen forward pass. Each active sample adds a student forward and backward pass before the ordinary optimizer update.

Clean-end share controls training noise. Choose Native for MOSS sampling, Single for a constant percentage, or Slide for a transition. The saved value remains compatible with the CLI. For example, `11:7:40:8:3` holds 11% through epoch 7 and reaches 40% at epoch 8. Epochs 11, 14 and subsequent refreshes use 11% and half the scheduled learning rate.

Initialize OFTv2 weights starts a fresh optimizer and EMA from an export. Resume Training restores an epoch boundary, including raw adapter weights, optimizer, scheduler, EMA when enabled, and RNG. Keep the original training plan and cache files. Older direct-matrix FP32 training states use different arithmetic. Start a new schedule from their exported weights.

## Windows qualification (private historical benchmark)

These commands are not runnable from a public clone alone. See [public evidence checks and private archive requirements](../benchmarks/oftv2/REPRODUCE.md). The public report checks require no models and do not train or generate images. The historical qualification below requires an authorized restored archive and separately supplied model and inference environment.

Run these PowerShell commands from the existing workspace. The local benchmark package supplies the approved dataset, caches, model paths, hashes and ComfyUI graph. Use fresh output directories and an idle ComfyUI instance. The sentinel stages a copy of the export in the LoRA folder and requests model unloading before the repeat. Inspect the training log if the subprocess stops.

```powershell
$python = ".\venv\Scripts\python.exe"
$check = ".\checks\oftv2\validate_windows.py"
& $python $check smoke .\output_loras\oft-smoke
& $python $check sentinel .\output_loras\oft-smoke --loras "I:\AI\models\LoRA"
```

Smoke trains the eight approved qualification images for two epochs, then resumes from epoch one in a separate directory. Review training.log, validation.json and resume_max_abs.json for memory, runtime, fallback counts, export topology, losses and raw/EMA differences. Investigate differences before accepting parity. The sentinel checks the repeated sampler history and compares strengths zero and one. Review the resulting images.

For the separately authorized long run, use the following commands. They reproduce the P_full configuration from the benchmark, then render matched base, original and integrated comparisons at epochs 2, 4 and 8.

```powershell
& $python $check full .\output_loras\oft-full
& $python $check evaluate .\output_loras\oft-full --loras "I:\AI\models\LoRA"
```

Compare concept detail, photographic quality, unrelated subjects and styles, alternate colors and styles, rear views and generic backpack prompts. The historical run still showed generic backpack resemblance. Check field visibility, presets, queue, Start and Resume in the Windows UI.
