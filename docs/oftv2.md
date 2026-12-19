# MOSS Image OFTv2

## Choosing the source checkpoint

Use original BF16 for the configuration covered by the historical qualification runs. You can select **INT8** under **Memory & Precision** with that same file to reduce VRAM use.

Both loaders also accept a single MOSS safetensors checkpoint with Comfy `int8_tensorwise` weights, including ConvRot. Fizgig warns and continues with your file. It decodes the stored weights and undoes any ConvRot rotation before applying the selected training precision. Runtime INT8 therefore rounds the decoded weights again. OFTv2 learns its own rotations in the decoded model’s coordinates.

Prequantized sources are permitted but have not been numerically qualified. Additional rounding may affect preservation and adapter quality, especially on a different base. Compare the exported adapter on your intended inference model. Historical benchmarks still require their original source files.

## Training

Under Training, choose MOSS Image Base, Standard training and OFTv2 in Network. Start with block size 16 and full targets. Attention-only excludes feed-forward layers. Each of Q, K and V has its own rotation. Original BF16 is the recommended transformer source. Explicit INT8 uses weight-only quantization with BF16 activations. Auto uses the existing hardware planner. Rotation arithmetic runs in FP32. Batch size is one, with gradient accumulation available.

Masked training supports **Reduce the background sent through the model**. Auto follows the MOSS setting for your GPU. Half and quarter keep the subject and a surrounding ring, then sample the remaining background each step. The frozen prior and the adapter use the same tokens. DOP and reference examples still use the full image. Resume with the same effective fraction. For checkpoints from before this option, choose Off to keep every token.

Under Masked training, the background floor controls ordinary loss outside the mask. The prior weight separately matches the frozen model there. A full mask leaves no outside area. Under Subjects, enable the trigger-free option to use DOP and check the trigger and class replacement. Its weight applies to each additional pass and the interval counts microbatches.

For **Reference preservation**, select one or both separate folders of still images. Give each image a unique filename stem and a nonempty caption with the selected caption extension. Write the caption exactly as the base should see it, without the training trigger. Keep reference folders outside the training dataset. Conventional regularisation is incompatible. Each bank has a weight and number of passes per 16 microbatches. The frequencies are independent, so both banks can run on one step. A weight of zero disables that bank's loss. The log shows reference input counts, teacher hits and misses, and student losses. A miss costs a frozen forward pass. Each active sample adds a student forward and backward pass before the ordinary optimizer update.

Clean-end share controls training noise. Choose Native for MOSS sampling, Single for a constant percentage, or Slide for a transition. The saved value remains compatible with the CLI. For example, `11:7:40:8:3` holds 11% through epoch 7 and reaches 40% at epoch 8. Epochs 11, 14 and subsequent refreshes use 11% and half the scheduled learning rate.

Initialize OFTv2 weights starts a fresh optimizer and EMA from an export. Resume Training restores an epoch boundary, including raw adapter weights, optimizer, scheduler, EMA when enabled, and RNG. Keep the original training plan and cache files. Older direct-matrix FP32 training states use different arithmetic. Start a new schedule from their exported weights.
