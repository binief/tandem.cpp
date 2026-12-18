# tandem.cpp

tandem.cpp is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs MoE models much larger than your
GPU, and larger than your RAM too. The most-used experts sit in a VRAM cache, the CPU computes a share of the misses, and the
rest are read from RAM or the SSD. **It works with any MoE model llama.cpp supports**, for one user at a time: measured on
Qwen3.8-Flash-Next, Qwen4-35B-A3B, DeepSeek-V4.1-Flash, gpt-oss-120b, GLM-4.5-Air and Qwen3.6-35B-A3B, from 22 GB to over 300 GB
of weights.

It is an independent project, not affiliated with ggml-org. Based on llama.cpp `0a069810e` (2026-12-05); llama.cpp's own README is
[docs/llama.cpp-README.md](docs/llama.cpp-README.md). Version **v0.7.3** (2026-12-18). Changes: [CHANGELOG.md](CHANGELOG.md).

## Speed and quality at a glance

Decode tok/s, one user, greedy, cold start, first run. The other engine is measured the same day, on the same PC, with the same
file and its own recommended settings; "Measured" gives the tandem.cpp release and the date of each row. KL against the original weights: see
[Which model file](#which-model-file) (the same file gives the same KL on Strata and on tandem.cpp: 0.0260 vs 0.0259).

| Model, file | PC | tandem.cpp | Other engine, same day | Measured |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL + MTP (36 GB) | RTX 5070 Ti 16 GB, 64 GB | **274.0** | Strata v0.2.30: 252.7 | v0.7.0, 2026-12-14 |
| Qwen4-35B-A3B UD-Q4_K_XL | RTX 3050 Laptop 4 GB, 32 GB, Windows | **12.4** | Strata v0.2.28: does not run | v0.6.0, 2026-12-09 |
| Qwen3.8-Flash-Next IQ3_S + MTP (78 GiB) | RTX 5090 32 GB, 128 GB RAM | 192.5 | Strata v0.2.22: **202.1** | v0.5.1, 2026-11-27 |
| Qwen3.8-Flash-Next IQ3_S + MTP | RTX 5070 Ti 16 GB, 64 GB | 76.5 | Strata v0.2.22: **86.3** | v0.5.1, 2026-11-27 |
| Qwen3.8-Flash-Next IQ3_S + MTP | RTX 5070 Ti 16 GB, **32 GB** | **50.9** | Strata v0.2.28: 30.6 | v0.6.0, 2026-12-09 |
| Qwen3.8-Flash-Next IQ4_XS + MTP (91 GiB) | RTX 5070 Ti 16 GB, 64 GB | 46.0 | | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-XS (102 GiB of experts) | RTX 5090 32 GB, 128 GB | **60.4** | Maya v1.1.81: 39.1, with DSpark 55.9 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-S (157 GiB of experts) | RTX 5090 32 GB, 128 GB | **28.8** | Maya v1.1.81: 20.8, with DSpark 23.9 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash Maya-S | RTX 5070 Ti 16 GB, **64 GB** | **9.2** | Maya v1.1.81: 4.7, with DSpark 4.6 | v0.5.1, 2026-11-27 |
| DeepSeek-V4.1-Flash IQ2_XS (139 GiB of experts) | RTX 5070 Ti 16 GB, 64 GB | 13.3 | | v0.5.1, 2026-11-27 |

v0.7.0 decodes within −2% to +4% of v0.6.x on every older row we re-checked (Qwen3.8 IQ3_S at 64 GB, DeepSeek-V4.1 IQ2_XS at
64 GB, Qwen3.8 IQ3_S and Maya-XS on the 5090, Qwen3.8 IQ3_S on an RX 7900 XTX), so the older rows stand.

When the model fits in RAM, Strata is faster on Qwen3.8 (5–13%). On Qwen4-35B tandem.cpp is now 8% faster, but Strata starts
16k-token prompts sooner (2.8 vs 3.3 s). Once the model doesn't fit, tandem.cpp is faster, on long prompts too: 15.7k tokens
take 16–21 s on the Qwen3.8 32 GB row (Strata v0.2.28: 45–46 s). On the Maya-S 128 GB row, Maya is faster on long prompts
(21 s vs 14 s).
CPUs: i5-14600KF (5090 rows), i5-12400F (5070 Ti rows), i7-1360P (laptop). Full tables, prompt times and older comparisons with llama.cpp:
[docs/results.md](docs/results.md).

### Qwen4-35B-A3B by card and RAM

One PC (i5-12400F, DDR4, PCIe 4.0 NVMe, RTX 5070 Ti), booted with 64, 32 or 16 GB of RAM. "8 GB" is the same card with
memory held so that 7.8 GB is free, as on an idle 8 GB card. A real 8 GB card (RTX 5050 / 5060 / 5070 laptop) has a smaller
GPU and slower memory, so expect lower numbers there, on every engine. unsloth UD-Q4_K_XL (36 GB) with MTP, one user, greedy,
cold start; same file on every engine, each with its own recommended settings; measured 2026-12-14.

| Card + RAM | tandem.cpp v0.7.0 | Strata v0.2.30 | First token, 16k prompt |
|---|---|---|---|
| 16 GB + 64 GB | **274** | 253 | 3.3 / **2.8** s |
| 16 GB + 32 GB | **274** | 251 | 3.4 / **2.9** s |
| 16 GB + 16 GB | **266** | 111 | 11.6 / **4–7** s |
| 8 GB + 32 GB | **123** | 120 | (not measured) |
| 8 GB + 16 GB | **85** | 20 | **8.6** / 24 s (6k) |

Decode tok/s. Strata uses its default settings (8-bit KV). tandem.cpp is faster on every row: by 2–9% when the model fits
in RAM, and by 2.4–4.3× when it doesn't. On the 16 GB card, Strata's first token is faster on long prompts
(first token: tandem.cpp / Strata).

If you downloaded the Qwen4 MTP head before Dec 7, download it again. The launcher warns you if you have the old one.

For a big card serving many concurrent streams, use [Tandem-vLLM](https://github.com/ewhacc/tandem) instead.

## What's new in v0.7.0 (2026-12-14)

- **Qwen4-35B is faster than Strata v0.2.30 on every card and RAM size we tested:** 274 tok/s on a 16 GB card with 64 GB
  (Strata 253), 266 with 16 GB of RAM (Strata 111), 85 on an 8 GB card with 16 GB (Strata 20). It uses Qwen's Dec 7 MTP head;
  download it again if yours is older (the launcher warns you).
- **Faster decode when part of the model runs on the CPU:** the GPU keeps the most-used experts. 8 GB card + 32 GB: +20%.
- **Long prompts start sooner when RAM is tight:** 16k tokens on a 16 GB card + 16 GB RAM, 22.6 → 11.6 s.
- Older models stay within −2% to +4% of v0.6.1.

Full list and earlier releases: [CHANGELOG.md](CHANGELOG.md).

## Build

```
git clone https://github.com/ewhacc/tandem.cpp && cd tandem.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server tandem-server
```

Tested with CUDA 13.0–13.4 on Ubuntu 22.04 and 24.04, sm_89 (RTX 4090, RTX 6000 Ada) and sm_120 (RTX PRO 6000 Blackwell).
On Windows they build with MSVC 2022 + CUDA 13 from a Visual Studio developer prompt; add `-G Ninja` to the first cmake
command so the binary lands in `build\bin` (tested on one laptop, sm_86).

### AMD GPUs (ROCm)

tandem.cpp builds with HIP. We use the same code as on CUDA; kernel work is done once in that shared code and measured on an RX 7900 XTX too:

```
git clone https://github.com/ewhacc/tandem.cpp && cd tandem.cpp
cmake -B build -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server tandem-server
```

Set `GPU_TARGETS` to your card (gfx1100 = RX 7900 series). `-DGGML_HIP_GRAPHS=ON` matters: without graphs every layer's kernels are
launched one by one. `tandem-run.py` supports NVIDIA only; on AMD run `tandem-server` (it names the GPU itself).

AMD numbers (one RX 7900 XTX) are in [docs/results.md](docs/results.md#amd-rocm-2026-11-15).

## Quick start

```
# build first (see Build above)
python3 tandem-run.py --model qwen4-35b          # or: qwen3.8, gpt-oss-120b, or --model /path/to/any-moe.gguf
build/bin/tandem-server -m model.gguf -md draft.gguf   # any GPU, AMD too; -md if you have an MTP head or EAGLE3 draft
```

- **`tandem-run.py`** (Linux + NVIDIA, one file, Python 3 standard library) downloads the built-in models with their MTP head /
  EAGLE3 draft (it shows the `hf download` commands and sizes and asks first; `--yes` accepts, files go to `--models-dir`,
  default `~/tandem-models`), measures the best draft count on the first start, then runs `tandem-server` (below), which picks
  the rest of the flags and prints each with a one-line reason. It finds the server on your `PATH`, in `$TANDEM_SERVER`, or at
  `--server-bin`.
- **`tandem-server`** is llama-server with tandem.cpp's defaults. It reads the model file and your GPU, RAM and cores, and adds
  the flags: the expert cache when the model does not fit in VRAM, the MTP head or EAGLE3 draft and how
  many tokens to draft, a 16k context, one slot. It takes every llama-server flag, and a flag you give replaces its default.
  `--tandem-plan` prints what it would add and why, with the same command for `llama-server`, and exits. Same speed as
  the launcher's flags on Qwen4-35B (RTX 5070 Ti, RX 7900 XTX), Qwen3.8 and gpt-oss-120b (RTX 5090).
- **`llama-server`** has all of tandem.cpp's code but llama.cpp's defaults: you choose every flag.

Both serve the OpenAI-compatible API at `http://127.0.0.1:8080/v1`. If the model fits in VRAM, both leave the expert cache out,
because plain llama.cpp is faster there. The launcher's plan, `--dry-run`, calibration, and every flag:
[docs/tuning.md](docs/tuning.md).

## Long prompts with little RAM

When the experts that do not fit in VRAM are also more than your RAM, every prompt batch would read most of them from the SSD
again. tandem.cpp then runs the whole prompt through the model one layer at a time instead, so each expert is read about once
per prompt. It turns itself on in that case only (the log says `layer-major prompts`) and gives the same output.
`LLAMA_LAYER_MAJOR=0` turns it off.

## Which model file

Pick by RAM. Quality is the KL divergence of the next-token distribution against the original weights (Qwen3.8: the FP8 release; DeepSeek-V4.1: the official checkpoint), teacher-forced over about 8.6k tokens of greedy answers to 36 prompts; lower is better. Decode speed: tandem.cpp v0.5.0 (128 GB column: v0.4.0 except Maya-S), cold start, greedy, Qwen3.8 with the MTP head below.

| Model | File | Size | KL | Top-1 agreement | RTX 5090 + 128 GB | RTX 5070 Ti + 64 GB | Pick |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | bartowski [Q4_K_M](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | 111 GiB | **0.0173** | 95.4% | 102 tok/s | — | best quality, 128 GB+ |
| Qwen3.8-Flash-Next | bartowski [IQ4_XS](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | 91 GiB | 0.0216 | 95.3% | 144 tok/s | 50 tok/s | balance; 128 GB, or 64 GB for better quality than IQ3_S |
| Qwen3.8-Flash-Next | ISTA [IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 78 GiB | 0.0259 | 94.8% | 191 tok/s | **74 tok/s** | fastest; the pick for 64 GB and 32 GB PCs |
| DeepSeek-V4.1-Flash | ISTA [IQ2_XS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 139 GiB of experts | 0.1495 | 88.1% | 26–33 tok/s | 13 tok/s | balance; the pick for 64 GB |
| DeepSeek-V4.1-Flash | Maya [Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) | 157 GiB of experts | **0.1017** | 89.9% | 29 tok/s | 9.4 tok/s | best quality, 128 GB+ (Maya's engine: 23 tok/s) |
| DeepSeek-V4.1-Flash | Maya [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) | 102 GiB of experts | 0.2504 | 84.7% | 61 tok/s | — | fastest on 128 GB, lowest quality (Maya's engine: 40 tok/s) |

- On 64 GB, IQ4_XS no longer fits in RAM (part of it is read from the SSD): 50 tok/s against IQ3_S's 74, with lower KL. IQ3_S for speed, IQ4_XS for quality.
- Maya's DeepSeek-V4.1 quants run on tandem.cpp after a one-time conversion ([details](docs/results.md#deepseek-v41-maya-s-and-maya-xs-the-same-weights-on-both-engines)), which with `--link` writes about 210 GB beside Maya's files (the first shard and the joined Engram table). Maya-S's experts are larger than 128 GB of RAM, so both engines read part of every token from the SSD; on 64 GB it runs at 9.4 tok/s where IQ2_XS runs at 13.1 in the same session. IQ2_XS on 128 GB is a range: its experts just miss fitting in the page cache, so its speed depends on what the SSD has to re-read (two runs in one session: 31.6 and 25.5).
- Qwen3.8 below 3 bits loses too much (IQ2_XS: KL 0.126, 89.0%); DeepSeek-V4.1, a much larger model, holds up at 2 bits.
- Bartowski's Q4_K_M keeps the expert down-projections at 5–8 bits (5.3 bits per expert weight on average), which is where most of its lead comes from; IQ4_XS is 4.25.
- A better DeepSeek-V4.1 quant is coming: VQ2 + FP4, the main quant of [Tandem-vLLM](https://github.com/ewhacc/tandem), already on Hugging Face for that engine. Its GGUF comes out together with Tandem-vLLM's support for both the original DeepSeek-V4.1 and VQ2.
- The same MTP head works with all three Qwen3.8 files. For the bartowski files: `hf download bartowski/Qwen3.8-Flash-Next-GGUF --include 'Qwen3.8-Flash-Next-IQ4_XS/*' --local-dir models` (or `Q4_K_M`), then pass the first shard to `-m`.

Qwen4-35B-A3B (36 GB with its 11 GB n-gram table, which is read on demand): quality is KL against ggml-org's Q8_0 (not the
original weights), wikitext-2, 32 × 512 tokens; speed on the RTX 5070 Ti + 64 GB with unsloth's Q8_0 MTP head.

| File | Size | KL vs Q8_0 | Same top token | RTX 5070 Ti + 64 GB | Pick |
|---|---|---|---|---|---|
| unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 36.2 GB | **0.042** | 92.1% | 219 tok/s | the pick: most of Q5/Q6's quality |
| unsloth [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 32.0 GB | 0.063 | 90.4% | **241 tok/s** | fastest |

`python3 tandem-run.py --model qwen4-35b` (or `qwen4-35b-iq4xs`) downloads and runs either with its head. By hand:

```
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-Q4_K_XL/*' --local-dir models
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models
tandem-server -m models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -md models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

Recent Qwen4 GGUFs also contain an MTP layer of their own; the separate head drafts faster in tandem.cpp, so the launcher
still fetches it (`--draft gguf` uses the built-in layer).

On a card under 6 GB both leave the MTP head out unless you ask for it. On 4 GB it does not pay: unsloth's Q8_0 head runs out
of memory, and a smaller Q4_0 head ran at 48.2 tok/s against 52.7 without it (its VRAM does more as expert cache). On a card
with a little more room, try `-md` with tandem-server (it then keeps the head's experts in RAM) or `--draft` with the launcher.

Qwen3.8-Flash-Next (IQ3_S, 78 GiB, two files) with its MTP head (Q4_K, a separate GGUF):

```
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include 'IQ3_S/*' --local-dir models
hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K --include '*.gguf' --local-dir models
tandem-server -m models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf -md models/qwen38-mtp-outq4_K-expsq4_K.gguf
```

The head ([ewhacc/qwen38-mtp-outq4_K-expsq4_K](https://huggingface.co/ewhacc/qwen38-mtp-outq4_K-expsq4_K), Qwen Community
License 1.0) was made with `convert_hf_to_gguf.py --mtp` on the original checkpoint, with its output and expert tensors at Q4_K:
1.8 instead of 3.6 GiB of VRAM at the same acceptance ([how](docs/tuning.md#the-same-with-llama-server)).

gpt-oss-120b (59 GiB) with its EAGLE3 draft:

```
hf download ggml-org/gpt-oss-120b-GGUF gpt-oss-120b-MXFP4.gguf eagle3-gpt-oss-120b-Q8_0.gguf --local-dir models
tandem-server -m models/gpt-oss-120b-MXFP4.gguf -md models/eagle3-gpt-oss-120b-Q8_0.gguf
```

EAGLE3 helps on 10+ core CPUs and slows things down on a 6-core one; tandem-server leaves it out below 10 cores unless you
give `-md`.

The full llama-server commands these stand for, and every flag: [docs/tuning.md](docs/tuning.md).

## Limits

- Greedy output is not repeatable run to run with an expert cache: which experts are cached, and which misses the CPU computes, depends on timing, and the CPU and GPU round differently. Accuracy is unchanged. Fixed shares for decode and prompts (e.g. `LLAMA_MOE_CPU=0.2 LLAMA_MOE_PREFILL_CPU=0`) make it repeatable.
- Built for one user at a time. Concurrent requests work (tested at 2 and 4, accuracy unchanged) but gain less, and with a small cache several requests together can be slower in total than one.
- Multi-GPU: only `-sm layer` (the default) works with the cache; checked for correctness on 2 GPUs, not tuned for speed.
- Layer streaming for long prompts needs one GPU, CUDA's virtual memory management, and every expert outside VRAM in pinned RAM; with CUDA older than 13 its copies go one by one, which is slower (it still works).
- Linux first: Windows builds and runs (one laptop tested), but `tandem-run.py` and the fast SSD read path for models much
  larger than RAM are Linux only so far (on Windows those misses go through the OS page cache). Tuned and tested on NVIDIA (CUDA). AMD (ROCm) works and gets the shared kernel work, but it has had less tuning and was tested on one RX 7900 XTX ([build](#amd-gpus-rocm)); it does not borrow cache VRAM for prompts (no VMM in ROCm builds), so its cache is a little smaller.
- Qwen3.8 GGUFs converted with a current llama.cpp may be a little slower than the ISTA files we measured (one fusion does not apply to their layout).
- Known issues, to be fixed:
  - models much larger than RAM (read from the SSD) depend on the drive (see the gaming-PC rows for a PCIe 4.0 drive);
  - DeepSeek-V4.1 with `-lm none` loads very slowly (its 103 GiB Engram tables are copied page by page); run it without `-lm none`;
  - a model whose experts are a little larger than RAM (DeepSeek-V4.1 IQ2_XS, 139 GiB, on 128 GB) runs from the page cache, and
    long prompts read the SSD again on every batch (15.7k tokens: ~57 s on the RTX 5090 PC; Maya-XS, which fits, 16.5 s).

## Licence

MIT, see [LICENSE](LICENSE). tandem.cpp is a fork of llama.cpp, which is MIT-licensed by the ggml authors.
If you use ideas from tandem.cpp in your own project, a link back is appreciated.
