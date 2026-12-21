# NemoChonk Nano on two V100s — shared input set v1

Synthetic survey records followed by a writing task. The goal is to give two different deployments identical token IDs. These are independent, AI-assisted experiments for [#10424](https://github.com/Niko1221/Strata/issues/10424) and [#10432](https://github.com/Niko1221/Strata/issues/10432). MIT license as in the repository root. No weights, live traffic or generated replies are included.

## Inputs and provenance

[inputs.jsonl](inputs.jsonl) contains one row per input with name, token count, SHA-256 of the UTF-8 user text and the complete list of integer IDs. Use the IDs directly with the native `strata-nemochonk --serve` protocol, without adding BOS or chat tags. SHA-256 of the LF file is `450a89bbbab37c8b8b5226a4cf14dbdebc90e70d98a08eeb6ea8fe9f422c2b06`.

* `survey00`–`survey09` were reconstructed from the archived generator, seeds 41–50. The original HTTP measurements recorded lengths and timings. No original input ID dump survived. All ten lengths match. Regeneration using the old local tokenizer and [Strata 69332f62e](https://github.com/Niko1221/Strata/blob/69332f62ec804194c8c32070e49c8bf4610a96a8/engine/src/nemochonk/nc_tekken.hpp) produced byte-identical JSONL.
* `survey10`–`survey12` (32K, seeds 51–53) and `warm` (4,224 arithmetic tokens) are **new**. No prior 32K score is attached to these IDs. This is separate from the weather/counting corpus.

Use [Unsloth UD-Q4_K_XL at 25d0e9572ce7](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/25d0e9572ce7fec24a70273d1b1e745f5f052290), MXFP4 routed experts, native Tekken v15 (n4-v6) from GGUF metadata. One user message, no tools or system message, reasoning `none`. Five chat tokens including empty thinking delimiters. To regenerate from the repository root with Python 3.10 and a C++20 compiler, set `GGUF` to shard one with both shards present.

```sh
b=bench/nemochonk-v100
g++ -O1 -std=c++20 -Iengine/src/nemochonk -Iengine/include -Iengine "$b/encode.cpp" -o encode-survey
python3 "$b/generate.py" ./encode-survey "$GGUF" regenerated
sha256sum "$b/inputs.jsonl" regenerated/inputs.jsonl
cmp "$b/inputs.jsonl" regenerated/inputs.jsonl
```

The function `prompts(encode)` yields the text as well as its name and length. Use the checked-in IDs if a different tokenizer or random-number implementation changes the checksum.

## Matched run

Use a fresh process per arm with the same starting expert profile or use `off` in both. Keep the expert LRU across requests. One request at a time. Greedy, reasoning off, no lookup, 128 generated IDs, 127 decode intervals. After the arithmetic warm-up, run three cycles in order.

| Cycle | 4,096 | 8,192 | 32,768 | 512 follow-up |
| --- | --- | --- | --- | --- |
| 1 | survey02 | survey03 | survey10 | survey01 |
| 2 | survey05 | survey06 | survey11 | survey04 |
| 3 | survey08 | survey09 | survey12 | survey07 |

Example for a **free, compatible** NVLink machine. Set `BIN` to a prebuilt executable, `MMPROJ` to the BF16 projector and `MTP` to the external Q8_0 MTP GGUF. These are example settings for an experimental build. Check memory headroom first. Local workspace and expert scheduling changes can determine whether a chunk fits.

```bash
b=bench/nemochonk-v100
cmd=("$BIN" --model "$GGUF" --serve --gpus 2 --gpu-ids 0,1 --split 20
     --ctx 262144 --elastic 1 --kv-init 4096 --kv bf16 --chunk 4096
     --cpu-threads 12 --vram-reserve-gb 0.5 --promote 16 --expert-profile off
     --mmproj "$MMPROJ" --reasoning none --lookup 0 --temp 0)
python3 "$b/run.py" --label nv6-off --depth 0 -- "${cmd[@]}" --mtp 0 >off.jsonl
python3 "$b/run.py" --label nv6-d2 --depth 2 -- "${cmd[@]}" --mtp 1 --mtp-depth 2 \
  --mtp-adaptive 0 --mtp-gguf "$MTP" >d2.jsonl
```

For a static peer, replace `--gpus 2 --gpu-ids 0,1 --split 20` with `--gpus 1 --gpu-ids 0 --peer-device 1`. Use a safe reserve locally and report it. Pin all other settings within each A/B. Record revision, compiler, driver, CPU/threads, GPU model/power, links, placement, KV format/init, chunk and mixer rows, context, vision, profile, slots per device, page policy, graphs and observed WY path alongside each file. MTP can change expert residency. Compare each topology to its own baseline.

[run.py](run.py) emits JSONL arm metadata, individual requests and median/min/max by length. Prefill uses the engine's `pp_ms`. Decode uses subsequent IDs divided by `tg_ms`. Client `ttft_ms` starts before writing GEN and ends at the first T line, including in-request reset and checkpoint work up to that point. `wall_ms` runs through DONE. `output_sha256` hashes comma-separated decimal output IDs with no newline. Check output differences before interpreting speed. Short outputs, reused prompt tokens and invalid timings invalidate the measured series. Keep the raw rows. The runner has only been tested with a CPU protocol fixture.

## Earlier HTTP series

[historical.jsonl](historical.jsonl) contains selected numeric fields from the [reported local build](https://github.com/Niko1221/Strata/issues/10432). `--legacy` with `--depth 0` replays the old order and cap over the pipe. The earlier transport was streaming HTTP, so its `http_ttft_s` measures time to first nonempty content in seconds. Engine decode covered 95 intervals. One 256-token warm-up, then three cycles of 512 → 4096 → 8192, 96 output IDs, zero prompt reuse and retained expert LRU.

That modified build used two 16 GB V100 SXM2 GPUs, NV6, PCIe Gen3 ×8 each, a 20/20 split, 12 CPU threads, BF16 KV, 262144 context, 32768 initial KV, 4096/1024 chunk/mixer, 0.5 GiB configured reserve with extra vision headroom, projector loaded, promotion 3, profile off, cold-expert EP, graphs on and MTP off. The old service results do not predict stock throughput.

For a separate matched comparison against **active FP32 WY**, see the [opt-in SM70 patch and numerical check](https://github.com/suc2005/Strata/blob/954b2d83017fd934dea22815cb4eb57f8e8a41a1/bench/nemochonk-v100/WY16.md).
