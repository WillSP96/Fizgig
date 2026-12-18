# What P_full learned

**At epoch 8, P_full reproduced the distinctive backpack even without its trigger.** At seed 42 the station photograph changes from a dark, plain bag to a green pack with a tan flap, paired buckles and a pale diamond. Most of that shape appears by epoch 4. The same features appear in the generic photo and render controls. The user described P_full's visuals as excellent. The review sheet contains no numerical ratings.

![Seed 42 progression from base to epochs 2, 4 and 8, including a generic backpack and a mountain watercolor.](evidence/progression.webp)

The goal was to teach “navorix” while keeping control of medium, color and unrelated subjects. The blue request still gives a blue bag. The chair image retains a watercolor treatment. The bicycle and kettle remain recognizable, though their angles and backgrounds move. Watercolor borders and mountain composition change substantially. These observations are specific to the examples below.

### Matched gallery

Each link opens a labeled sheet. Columns run from base to the research export and then to a separately trained integration export. Both adapters are at epoch 8 and strength 1.

| What to inspect | Seed 42 | Seed 123 |
| --- | --- | --- |
| Triggered photograph, render, straps from behind, blue variant and watercolor | [Concept](evidence/concept-42.webp) | [Concept](evidence/concept-123.webp) |
| Generic photo, render and rear view, bicycle and kettle | [Controls](evidence/controls-42.webp) | [Controls](evidence/controls-123.webp) |
| Mountain watercolor, anime bicycle, landscape photo and anime landscape | [Styles](evidence/styles-42.webp) | [Styles](evidence/styles-123.webp) |

The [native-scale crops](evidence/detail.webp) show buckle placement, stitching, pocket edges and rear straps. The [integration progression](evidence/integration-progression.webp) repeats the four early prompts. The base column uses the historical image, verified against the later base replay.

## Training and provenance

Original evaluation images, retained checkpoints, datasets and supporting records are available in the [public Hugging Face artifact archive](https://huggingface.co/datasets/Chocoholic96/fizgig_oftv2_hf). See [artifact access and restoration](REPRODUCE.md#historical-reproduction-public-artifacts-and-external-dependencies) for verification and exclusions. The publication does not constitute a new training or inference run.

The research run was `oft_success_first_external_v1` on a GeForce RTX 3070 Ti, Python 3.14.5, Torch 2.15.0+cu134 and CUDA 13.4. A refused connection and an incomplete-stage guard appear in the history. Training recovered from the committed epoch-2 state of `train_c5e0392a` into `resume_e02_c36ea861`. The 256 restored and 768 new microbatches give 1,024 total, with 256 optimizer updates. One update record was reconstructed from the checkpoint. The recorded 13,049.2707898 seconds cover only the resumed segment.

| Research export | SHA-256 prefix | Mean logged loss for that epoch |
| --- | --- | --- |
| E2 | `35948fdb84201af1` | 0.46836 |
| E4 | `c6a475d28f061a91` | 0.47487 |
| E8 | `0859e95eac498b2d` | 0.55854 |

The clean sampling share changes from 11 to 40 in the last epoch. Loss alone cannot rank the pictures. [Training records](metrics/p_full.json) include every loss, update, export audit and the 16 sampled gradient records.

The [research configuration](configs/p_full.json) uses 128 approved images (48 render, 56 photo, 24 art), 1024 square, accumulation 4, AdamW at 0.0001, EMA 0.98, seed 42, block 16 and full targets. The mask floor is 0.2. Background teacher weight is 0.25. Trigger-free conditional preservation (DOP) uses 0.5 every fourth microbatch. The 256 reference calls alternate three general examples per related example, with weights 0.5 and 1.0 respectively. Training logged 1,024 prior calls and 256 DOP calls.

### What the preservation trials can tell us

![Each row compares a generic backpack under P_full, stronger conditional preservation, stronger related preservation and the combination. The tan flap remains in the front views.](evidence/category.webp)

At seed 42 all four front-facing controls still show the learned design. [Triggered counterparts and bicycle](evidence/conditional.webp) show what remained under each change. C_cond doubles conditional weight to 1. C_rel doubles related weight to 2 and changes its interval from four reference calls to two. C_combo applies both changes. The latter changes couple weight and frequency. These runs do not isolate the contribution of the mask, background teacher or enabling the reference bank. See the [recorded settings and diagnostics](metrics/category.json).

## Numerical checks

* [Research preflight](metrics/arithmetic.json) passed 12 cases. Worst relative gradient error was 9.684 × 10⁻⁸ (rounded up, limit 3 × 10⁻⁶) and worst finite-difference error was 9.588 × 10⁻⁹ (rounded up, limit 10⁻⁶). The exact Cayley check uses a separate 10⁻¹¹ bound.
* The trained raw rotation's maximum generator Frobenius norm was 0.05477279, maximum orthogonality defect 0.000004979 and maximum displacement 0.10948066. Applying the exact-reference bound to the polynomial approximation would conflate two different measurements. The sampled primary scaled gradient norms ranged from 0.02543 to 0.34626. The initial conditional and reference samples were zero. All 714 frozen-base entries matched the starting digest.
* [R6C diagnostics](metrics/r6c.json) explain the residual FP32 choice. C2 failed on both nonzero cases at timestep 750. Case 00 had relative prediction error 0.011918 against 0.01 and gradient relative L2 1.26377 against 0.05. R1 alignment improved its headline gradient cosine to 0.99839 but relative L2 stayed at 0.05776. R2 recorded zero pooled gradient difference on the six gradient cases under diagnostic overrides. This test excluded native offload and optimizer orchestration.

## Historical comparison

![At 25 steps the base, native and residual Fizgig and OneTrainer render differently. The middle columns also stylize the generic bag and bicycle scene.](evidence/historical-42.webp)

[Second seed](evidence/historical-123.webp) · [Residual E16 strength 0, 0.33, 0.66 and 1](evidence/strength.webp) · [B2 E4 versus base at 25 and 50 steps](evidence/sampling.webp)

The first R6C visual package stopped before completing compute and inference. The first fresh run also stopped in a training child. The completed Fresh R1 and OneTrainer runs supplied the historical rows. At seed 42 the native and residual E16 columns transfer the palette and buckles but turn the requested photo toward a dark render. OneTrainer retains a darker station bag with a different flap and emblem. At 0.33 the residual photo stays close to the plain base. By 1 the bicycle scene also darkens. B2 remains a mostly dark bag at both step counts. These comparisons use earlier training data and recipes. Matching prompts and inference settings does not establish a trainer ranking.

## Memory and failure boundaries

| Recorded INT8 workload | Swapped blocks | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| Gate 1 full-model probe, 0.25 MP, one update | 36 | 1976.6 MiB | 2456.0 MiB |
| Gate 3 pause and resume, 1 MP | 36 | unreported | 4.2 GiB |
| Gate 3 weight restart, 1408 square | 40 | unreported | 6.2 GiB |
| Research, 1024 square | 40 | 4,372,987,392 B | 4,877,975,552 B |
| Integration, 1024 square | 40 | 4,480,580,096 B | 4,989,124,608 B |

The last two rows take maxima over epoch records. Allocator reserve includes reusable blocks. Other processes, runtime allocations and device use at epoch end are separate. The integrated run recorded zero INT8 fallbacks. Gate 4C failed during text caching. Its revision skipped marginal 2 MP continuation. Gate 4E ran out of memory during decode after encoding and sampling passed. R1 recorded a successful GPU retry. R5A stopped when a zero generator failed to reproduce its fresh base. The revised run required visual review. See [gate reports](metrics/gates.json). These measurements cannot guarantee fit on another system.

## Export and integration

The historical [basic loader checks](metrics/gates.json) passed 16 ordinary and 16 low-VRAM strength cases with zero maximum weight error. The optional original-weights hook failed. The research and production E8 exports each have 252 nonzero FP32 projections and 7,418,880 parameters. The integrated E8 digest starts with `1ad746d6dc5177ec`. Its full training report records 17,762.8784127 seconds.

The [production evaluation](metrics/inference.json) has 104 successful cases. Its historical sentinel MAE was 2.22693 on the 0–255 scale (warning only). The local repeat was exact with no cached nodes, within the 0.5 MAE gate. Strength zero reproduced the base. Strength one changed it by 35.9022 MAE. All 64 historical evaluation images reproduced exactly as decoded RGB when the original exports and base were replayed. The 36 independently trained adapter comparisons differed by 7.577–61.660 MAE. [Per-image differences](metrics/replay.json) measure pixel changes only.

The [smoke resume comparison](metrics/integration.json) recorded maximum absolute differences of 0.000093739 for EMA and 0.000146154 for raw weights. Exact resume equivalence remains unproven. The [prior Linux CPU regression record](metrics/regression.json) reports 1,320 passed and 77 skipped, with eight bitwise-matched synthetic optimization steps in a separate check. The checkout had uncommitted changes. There is no identified release commit for the Windows runs. No new GPU, full-model or interactive UI tests were run for this report.

[Methods and exclusions](METHODOLOGY.md) · [Reproduction and dependencies](REPRODUCE.md)
