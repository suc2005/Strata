# Expert parallelism for Qwen4 .strata on CUDA

A second CUDA device can hold routed experts for the standalone `strata-q4-lite` executable. With expert parallelism enabled, the peer computes the experts it holds. The primary device owns attention, router, shared experts, KV state, the MTP drafter and the output head.

Add these arguments to the standalone engine or its server configuration's `args` list. Device numbers are relative to `CUDA_VISIBLE_DEVICES`.

```sh
--device 0 --peer-device 1 --elastic off --expert-parallel prefill
```

| Mode | Prompt chunks | Decode and MTP target verification |
| --- | --- | --- |
| `off` (default) | Primary | Primary |
| `prefill` | Multi-row prompt chunks use both devices | Original primary-device path |
| `full` | Both devices | Both devices, eager execution |

Placement uses the fixed expert tier's existing order and VRAM budget. The primary takes the first experts, the peer takes the next ones and the primary computes any overflow from pinned host memory. Use `--vram-budget` (GiB) to limit primary expert residency. Leave room on both cards for workspace and on the primary for MTP and verification. Check the startup placement counts. Both devices must support CUDA P2P, and the binary must contain compatible GPU kernels. EP initialization fails if the peer holds no experts. Omitting both new flags preserves the single-device configuration.

Each device has its own stream, scratch, descriptors and slab table. A null slab skips that expert on that device. After routing, the peer waits on a CUDA event and receives a chunk's rotated activations and integer top-k indices. Both devices run the existing expert kernels, grouped by expert for prompt batches. Per-layer quantization masks limit the tensor-core launches to codes present on that device. The primary waits for peer completion and gathers just the peer-owned output rows directly over P2P. It applies the original weights in their original slot order. The next router event orders scratch reuse. The implementation broadcasts the whole input chunk once to the peer, including token rows with no peer selection. Output storage has room for every top-k slot. Full mode disables target CUDA graphs, which can cost decode throughput.

## Reproduce the numerical check

Build the hardware integration target in the existing q4-lite CUDA build and provide two idle GPUs. The final argument is the primary expert budget in GiB. Choose one that places whole layers on both cards. The test uses expert ID order for this purpose.

```sh
cmake --build "$BUILD" --target q4_expert_parallel_test
"$BUILD/q4_expert_parallel_test" "$ULTRA" "$PLE" 0 1 9.1
```

The test uses the same loaded weights for the P2P reference and EP, resets the state between passes, and compares every captured MoE output and each final vocabulary logit for a 64-token prompt and four decode steps. It also checks greedy token IDs, finite values, both one-sided routing cases and a maximum absolute difference of 1e-4. Performance measurements should use the normal API with capture disabled. Keep placement, chunk size, KV type, context, MTP settings and output length fixed across all three modes.

Generate the seven chat request bodies with `python engine/tests/q4lite/q4_ep_prompts.py "$TOKENIZER_DIR"`. Use the tokenizer directory containing `tokenizer.json` and `chat_template.jinja`. Restart the server for each mode, warm it with the question “What is a prime number?” at temperature zero and 48 output tokens, then post the seven lines separately to `/v1/chat/completions` in order. Measure TTFT at the first nonempty SSE content. Read the engine prompt, generation and draft counters from the response timings or the immediately following `/v1/status`.

## Historical dual V100 measurement

Batch one, 64 generated tokens, fresh prompts, one warmed request per cell. Values are prompt tok/s / decode tok/s / client TTFT in seconds. All three modes used MTP depth 2 and identical expert placement, chunk 512, INT8 KV, 33,792 context and no optional S8 repack. At 32K full EP used 14205 / 14955 MiB and accepted 40 of 46 draft tokens. The full per-request table includes device activity, traffic and draft counts.

| Input tokens | P2P | Prefill EP | Full EP |
|---:|---:|---:|---:|
| 128 | 323.0 / 88.2 / 0.408 | 444.4 / 88.1 / 0.300 | 442.3 / 109.4 / 0.301 |
| 512 | 569.7 / 85.4 / 0.912 | 751.8 / 85.3 / 0.694 | 752.6 / 105.5 / 0.693 |
| 2,048 | 597.1 / 88.7 / 3.446 | 764.8 / 88.5 / 2.694 | 765.9 / 107.9 / 2.688 |
| 4,096 | 614.8 / 86.6 / 6.685 | 772.0 / 86.5 / 5.327 | 772.7 / 104.6 / 5.324 |
| 8,192 | 625.9 / 87.9 / 13.115 | 778.6 / 87.9 / 10.550 | 779.1 / 107.7 / 10.542 |
| 16,384 | 633.4 / 67.8 / 25.913 | 780.4 / 67.8 / 21.038 | 781.1 / 74.1 / 21.018 |
| 32,768 | 635.7 / 84.0 / 51.618 | 780.3 / 84.0 / 42.065 | 779.4 / 102.6 / 42.116 |

## Hardware configuration

2 × Tesla V100-SXM2-16GB (SM70), six NVLink connections, 225 W per card, dual Xeon E5-2630 v2, 128 GB RAM, CUDA 12.2 and driver 535.216.03. The deployment uses its pre-existing Ivy Bridge host compilation adjustment. These measurements used [the original EP revision](https://github.com/suc2005/Strata/commit/9552bffc8485e83f09bac8965531efc3d1122625) on upstream base `209be8e61`, engine 0.1.75.2. Model is Qwen4-35B-A3B Ultra with PLE Q8_0 and the official MTP sidecar.

[Per-request measurements](bench-results/q4-lite-cuda-ep-v100/results.csv)
