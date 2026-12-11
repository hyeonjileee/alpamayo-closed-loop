# Third-party origins and modification notice

- Alpamayo model weights: `nvidia/Alpamayo-1.5-10B`, revision
  `7aba8293c09993f2e125c6819df05d7fa3e873ea`, licensed under OpenMDW-1.1.
  This bundle is a modified derivative: selected Qwen text projection weights
  were converted once from BF16 to symmetric per-output-channel TorchAO INT8.
  The visual tower, `lm_head`, input embedding, and Alpamayo action modules
  retain BF16 values. At runtime the unchanged BF16 input embedding is placed
  on CPU.
- Alpamayo Python code: NVlabs/alpamayo1.5 revision
  `f42e594aaf8b50dcd2cbb359d62e3ffc7b12fcf8`, Apache-2.0.
- Cosmos-Reason2 constructor metadata: `nvidia/Cosmos-Reason2-8B` revision
  `a9fae2cf89dc64db96b12860417f0eb403013bb9`. It is redistributed with its
  model card and NVIDIA Open
  Model License in `COSMOS_REASON2_MODEL_CARD_AND_LICENSE.md`.

  Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

  Built on NVIDIA Cosmos.
- Qwen processor metadata: `Qwen/Qwen3-VL-2B-Instruct` revision
  `89644892e4d85e24eaac8bacfd4f463576704203`, Apache-2.0. No Qwen model
  weights are included.
- TorchAO 0.14.1 is included under `vendor/`; its distribution metadata retains
  the upstream BSD-3-Clause license.
- The bundle-local adaptive service derives from the Apache-2.0 AlpaSim driver
  APIs. It adds session-isolated trajectory replay, measured cadence control,
  and asynchronous caching of CPU Qwen image-processor outputs; it does not
  modify the serialized model weights or cache GPU vision features.
