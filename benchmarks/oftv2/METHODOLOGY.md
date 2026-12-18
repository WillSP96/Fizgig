# How to read the evidence

[Results](RESULTS.md) · [Reproduce](REPRODUCE.md) · [Manifest](manifest.json)

## Selection before visual interpretation

The unit is a generated image keyed by run, adapter, epoch, prompt identifier, seed and settings. The selection starts with every scored-or-scorable historical P_full evaluation row. It includes both recorded seeds at E8 and every available E2/E4 prompt at seed 42. There is no interpolation. Preserving the generic-bag controls alongside triggered successes makes category bleed visible. Secondary panels favor comparable endpoints and fixed prompt sets over extreme examples.

| Source | Reported passing cases | Distinct images shown | Selection |
| --- | ---: | ---: | --- |
| Success First External | 324 | 64 | 28 bases, 8 intermediate and 28 final. Exclude 256 bank images and four technical checks. |
| Integrated full evaluation | 104 | 36 | Every integrated E2/E4/E8 evaluation. The 64 base and historical replays duplicate decoded images, and four cases check the loader. |
| Category follow-up | 123 | 21 | Three E8 variants × seven seed-42 prompts. Omit E4, other seeds, duplicated baselines, variants of color and style, and technical checks. |
| Fresh R1 | 96 | 30 | Base, native and residual E16 on five prompts, two seeds. |
| OneTrainer | 41 | 10 | Same prompts and seeds, E16 EMA. Exclude the zero control and earlier exports. |
| Strength sweep | 48 | 8 | E16 residual at 0.33 and 0.66 for four seed-42 prompts. The endpoints come from Fresh R1. Omit E4 and above-unit OneTrainer strengths. |
| Convergence | 122 | 16 | B2 E4 and base at 25 and 50 steps, four seed-42 prompts. Omit 40 steps, other trials, second seed and sentinels. |

The historical rows use photo and render with and without the trigger plus a bicycle. The two sweeps retain both photo prompts, the triggered render and bicycle. LoKR, mixed timesteps, other overnight trials and conditioning diagnostics are archived separately because they change the intervention or evaluation protocol. Dataset approval comments describe training candidates. They are excluded from output ratings. No blank rating was converted to zero.

## Matching and measurement

* The [selection](configs/selection.json) fixes the order and original paths. Each of 185 distinct sources has a matching passing case and PNG digest. The 225 cells reuse baselines and detail regions. In [the manifest](manifest.json), row and column start at zero. Null epoch and checkpoint indicate the base. Null rating, comment or source revision means unavailable for that tile. The integration base commit does not identify an experimental image.
* Positive and negative prompts, seed, sampler, scheduler, CFG, denoise and loader inputs agree within each row. The sampling panel intentionally varies step count. The historical comparison and strength sweep use 25 steps. The main and category panels use 50. ComfyUI uses ER-SDE with the simple scheduler and CFG 3 for the main study. The report records a static MOSS shift of 5 without runtime class verification. Earlier graphs use CheckpointLoaderSimple and later graphs use UNETLoader. Comparisons across packages cannot isolate one training change.
* Each adapter filename carries a digest prefix checked against the corresponding checkpoint. The source map also covers graphs, original reports, input configurations and evaluation replays. SHA-256 identifies bytes. It cannot independently certify how they were produced.
* [Replay metrics](metrics/replay.json) use the original PNGs. Decode RGB, take absolute channel differences, report the maximum and the arithmetic mean across all pixels and channels, then give each pair equal weight. The replay and historical graphs match after ignoring output naming and adapter loader identifiers. Verify the checkpoint separately. PNG metadata can change without changing pixels. Pixel distance cannot measure concept quality or style fidelity.
* The 512 px compositions use Lanczos fitting on a neutral field and a separate 38 px label band. The detail selection takes the central 512 square at original scale, with left/top inclusive and right/bottom exclusive. Coordinates are in source pixels. WebP quality 90 is lossy. Use original PNGs for measurements. Visual descriptions are a qualitative reading of the sheets, with no new human scores.
* [P_full metrics](metrics/p_full.json) retain recorded values. Epoch means average the 128 logged losses. The final epoch has a different timestep mixture. Gradient observations are intermittent. The raw health summary is separate from the EMA export. [Gate checks](metrics/gates.json) include failures and keep their original units. MiB and GiB denote powers of two.
* Git-tracked excerpts omit absolute directories, machine identifiers, raw tracebacks and cache or optimizer internals. Paths in the source index are relative to the historical workspace. Retained original records and training assets are available in the [public Hugging Face artifact archive](https://huggingface.co/datasets/Chocoholic96/fizgig_oftv2_hf); it is a filtered, deduplicated publication, not the complete original snapshot. Consult its licensing notices and manifest for scope and exclusions. Keep large artifacts outside Git.

For access and restoration requirements, see [historical reproduction](REPRODUCE.md#historical-reproduction-public-artifacts-and-external-dependencies). The public checks do not independently verify original source bytes without a restored workspace or repeat model execution.
