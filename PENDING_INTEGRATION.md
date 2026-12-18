The following official Fizgig master features are unavailable or limited under OFTv2:
- Adaptive learning rate is disabled because its existing weight-growth heuristic hasn’t been calibrated for OFTv2 rotations. The UI also forces a fixed 5e-5 value when switching from Adaptive LR.
- Prodigy+ Schedule-Free is excluded by OFTv2’s optimizer allowlist. Its evaluation weights and optimizer state would need explicit OFTv2 support and resume checks.
- NF4 precision is excluded because OFTv2 has no NF4 training path.
- Turbo and preview look LoRAs are disabled. OFTv2 previews use the same base model and OFT adapter.
- Training maps, multi-caption, and several MOSS/LoRA helper options are hidden or forced off by the OFTv2 UI policy.
- Full training-state continuation cannot change the saved schedule, learning rate, precision, block swap, or dataset settings. Starting from OFTv2 weights offers a separate restart path.
These restrictions are explicit in the OFTv2 policy and validation code and currently intentional. Each requires further review and integration considerations.