# <img src="docs/icons/chip.svg" width="24" height="24" align="absmiddle" alt=""/> rdna4-amd-infer: Local LLM Inference on the AMD Radeon RX 9070 XT (RDNA4 / gfx1201)

**Inkling-2-Mini 26B IQ3_XXS / Saluki-27B Qwen3.8 IQ2-mix using a 16 GB RX 9070 XT, No ROCm install.** Inkling-2-Mini 26B decodes at up to **221 tok/s** and Saluki-27B (Qwen3.8) at **163 tok/s**, behind an OpenAI-compatible API.

[**Live dashboard**](https://saloqt.github.io/rdna4-amd-infer/) · [Fast defaults](#fast-defaults-16-gb-vram) · [Watch the demo](#live-demo) · [Quick start](#quick-start-windows--linux) · [Benchmarks](#rx-9070-xt-benchmarks) · [FAQ](#faq)

  <a href="https://saloqt.github.io/rdna4-amd-infer/">
    <img src="docs/hero-scoreboard.svg" alt="RX 9070 XT 16GB Matched Live Benchmarks: Inkling-2-Mini 26B IQ3_XXS 221.3 tok/s snake decode and 5,396 tok/s 24.1K OMP prefill; Saluki-27B Qwen3.8 IQ2-mix 162.9 tok/s snake decode and 1,349 tok/s 19.8K OMP prefill" width="100%"/>
  </a>
</p>


## What you get

- **Fast decode and prefill:** Inkling-2-Mini `IQ3_XXS` 221.3 tok/s decode and 5,396 tok/s prefill on a 24.1K-token prompt; Saluki-27B `IQ2-mix` 162.9 tok/s and 1,349 tok/s on 19.8K.
- **4.5-6.7x faster than stock llama.cpp** on Inkling-2-Mini `IQ3_XXS`: 102 vs 23 tok/s plain decode, 221 vs 33 tok/s with DSpark, 5,396 vs 983 tok/s cold prefill ([comparison](#inkling-2-mini-vs-llamacpp)).
- **Long context in 16 GB VRAM:** up to **256K filled context** with DSpark speculative decoding on Inkling-2-Mini (107.5 tok/s live at 261K tokens); 128K on Saluki-27B.
- **Image input with zero extra VRAM:** RDNA4 WMMA vision encodes an image in 29-76 ms.
- **Drop-in server:** `ie-serve` speaks the OpenAI API (`/v1/chat/completions`, streaming, tool calls) and works with Open WebUI, OpenCode, OMP, Cline and the OpenAI SDKs.
- **Windows-native:** builds with user-space ROCm wheels on the normal Adrenalin driver. Linux ROCm works too.
- **315 custom `gfx1201` kernels** (218 Inkling-2-Mini, 81 Saluki-27B, 16 vision) on top of Han Wang's [`hanw/amd.c`](https://github.com/hanw/amd.c) ([credit and license note](#credit-and-license)).

## Fast defaults (16 GB VRAM)

Pick the context profile that matches the session length you actually need. Larger contexts trade VRAM for host-RAM expert streaming or KV quantization, so running the 256K profile for short prompts is slower than 96K.

| Model / context | Command (from repo root) | What it sets | Why use it |
|---|---|---|---|
| **Inkling-2-Mini 96K** *(default)* | `powershell -File engine\serve-inkling2.ps1` | `f16` KV, `--chunk 1024`, `--draft 5` (`pmin 0.6`), `IE_DS_SPLIT=1`, 2-tier shortlist, `--think-temp 1.0`, `--top-k 20`, `--dry-multiplier 0.8` | **Fastest everyday setup.** All 24 physical layers stay in VRAM (no PCIe streaming), leaving ~3.7-3.9 GB free: ~221-320 tok/s decode and ~5,400-6,100 tok/s cold prefill. |
| **Inkling-2-Mini 128K** | `powershell -File engine\serve-inkling2.ps1 -Ctx 131072 -GlobKv q4rot -DsGlobWin 8192 -MoeCacheSlots auto` | 8 global KV layers `q4rot` (40 SWA stay `f16`), 8K DSpark global window, `H38` auto SLRU MoE cache, `--draft 5` | Fits 128K filled context with ~2 GiB DXGI headroom (~90 tok/s live at 130K) by backing the 12 outer MoE layers in host RAM behind a VRAM cache. |
| **Inkling-2-Mini 256K** | `powershell -File engine\serve-inkling2.ps1 -Ctx 262144` | Auto-enables `q4rot` global KV, 8K DSpark window, `IE_DS_ROPE_OTF=1`, `H38` auto SLRU MoE cache, `--draft 7` (`pmin 0.45`), DXGI-guarded `--chunk 1024` | Fits 256K filled context + DSpark inside 16 GB WDDM (+1.7-2.1 GiB reserve, 0 swap; ~107-156 tok/s decode, ~1.1-2.5K tok/s prefill). Slower than 96K on short prompts because outer-layer MoE misses stream over PCIe (and low VRAM clamps `--chunk` to 512). |
| **Saluki-27B 128K** *(default)* | `powershell -File engine\serve-saluki.ps1` | `q8` KV (4.85 GB at 128K), `--draft 7` (`pmin 0.4`), `IE_MTP_EMBED=1`, `cache\prompt` disk cache, `--think-temp 0.6`, `--dry-multiplier 0.8` | `q8` KV avoids the long-session loops seen on `-Kv q4` while cutting KV VRAM 60% vs `f16`; `IE_MTP_EMBED=1` reads Q8_0 embeddings from the MTP file (+18.5% greedy speed). Add `-OpenCodeThinking` (and `-OpenCodeAdapter` for the pi LoRA) for coding agents. |
| **Ternary Bonsai 2.5 27B 32K** *(default)* | `powershell -File engine\serve-bonsai.ps1` | `q8` KV, `--draft 0`, `--think-temp 1.0`, `--temp 0.7`, `--top-k 20`, `--top-p 0.95` | `Q2_0` Hadamard-folded weights leave ~8.5 GB VRAM free with `q8` KV (no speculative head). |

Keep these on for Inkling-2-Mini speed and stability:
- **Requantize `output.weight` to `Q4_K` and use a `Q4_K` DSpark drafter:** Step 2 (`inkling2_requant.py` -> `*-fast.gguf`) does more than save 231 MB VRAM: the 2-tier vocabulary shortlist and zero-sync `Q4_K` split head require `output.weight` to be `Q4_K`, and the fused DSpark layer kernels require `Q4_K` drafter weights (`inkling2_dspark_convert.py` default). Using `Q8_0` for either skips those fast paths.
- **Keep sampling on (`temperature > 0`) for normal use and DSpark benchmarks:** At `temperature=0`, `ie-serve` turns off the DRY loop penalty (`--dry-multiplier`) and drops DSpark from probabilistic rejection sampling (`use_ds_prob`) to strict greedy exact-token matching, which hurts draft acceptance (especially when pairing a fine-tune like `Uncensored` with a base-trained drafter) and allows repetition loops. Leave the launcher's sampling defaults alone (`--tool-temp 0` only applies to non-thinking tool calls).

## Live demo

Unedited 1x recording of Inkling-2-Mini on one RX 9070 XT, rendering a live 3D Rubik's Cube while the same GPU captures the video: **3,882 tokens in 35.6 s (109 tok/s)**.

<p align="center">
  <a href="https://github.com/SaloQT/rdna4-amd-infer/releases/download/media-demo/inkling2-live-demo-1080p.mp4">
    <img src="docs/inkling2-live-demo.webp" alt="Real-time 1x speed live demo of Inkling-2-Mini 26B IQ3_XXS running on AMD Radeon RX 9070 XT 16GB via ie-serve and Open WebUI generating a 3D Rubik's Cube" width="100%"/>
  </a>
  <br/>
  <sub><i>Click for the full 1080p 30 fps MP4 (8.6 MB).</i></sub>
</p>

## Quick start (Windows & Linux)

### Windows (No System ROCm Install)
Needs Git Bash, MinGW `gcc`/`g++`, Python 3.12, and user-space ROCm wheels in a venv named `.rocm-venv` at the repo root (`python -m venv .rocm-venv`, then install with that venv's `pip`):
```bash
pip install rocm-sdk-core rocm-sdk-libraries rocm-sdk-device-gfx1201
```
On a PC with an integrated GPU, `scripts/env-rocm.ps1` looks for the gfx1201 device; set `IE_HIP_DEVICE=N` to pick the GPU by hand.

```bash
# 1. Build host engine + all 315 custom gfx1201 kernels (0 Inkling-2/vision spills)
cd engine && sh build-win.sh

# 2. Recommended: shrink Inkling-2 output.weight Q8_0 -> Q4_K (-231 MB VRAM; enables DSpark shortlist + Q4_K split head)
#    --ggml-dir: folder of a llama.cpp release (has ggml-base.dll)
python ../scripts/inkling2_requant.py \
  ../models/Inkling-2-Mini-Uncensored-IQ3_XXS.gguf \
  --plan '^output\.weight$=Q4_K' \
  --ggml-dir /path/to/llama-bNNNNN-bin-win-vulkan-x64 \
  --out ../models/Inkling-2-Mini-Uncensored-IQ3_XXS-fast.gguf

# 2b. Optional: DSpark drafter from mtp.safetensors + config.json of thinkingmachines/Inkling-2-Mini
python ../scripts/inkling2_dspark_convert.py \
  /path/to/mtp.safetensors /path/to/config.json \
  ../models/DSpark/Inkling-2-Mini-DSpark-Q4_K.gguf \
  --ggml-dir /path/to/llama-bNNNNN-bin-win-vulkan-x64

# 3. Serve OpenAI-compatible API at http://127.0.0.1:8090/v1
powershell -File serve-inkling2.ps1              # Inkling-2-Mini (96K f16 KV + DSpark + shortlist)
powershell -File serve-inkling2.ps1 -Ctx 262144  # Inkling-2-Mini (256K q4rot global KV + DSpark)
powershell -File serve-saluki.ps1                # Saluki-27B (128K q8 KV + MTP7)
powershell -File serve-bonsai.ps1                # Ternary Bonsai 2.5 27B (32K q8 KV)
```

### Linux (ROCm + AMD clang 22 or newer)
```bash
cd engine && make                # GPU_CC=/path/to/clang if the AMD clang is not called clang
./build/ie-serve ../models/MODEL.gguf \
  --backend gpu --hsaco build/ie_kernels.hsaco --port 8090
```
`ie-serve` links libpng and libjpeg for image input (`libpng-dev` + `libjpeg-dev` on Debian/Ubuntu, `libpng` + `libjpeg-turbo` on Arch).

Model weights are not included. For Inkling-2-Mini, put [`Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (or the [plain one](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)) in `models/` and pass it with `-Model`, or save it as `models/Inkling-2-Mini-Uncensored-IQ3_XXS.gguf`, the name `serve-inkling2.ps1` and step 2 above look for. llama.cpp-converted and this repo's GGUF layouts both load ([details](engine/SERVE.md#inkling-2-mini-gguf-layouts)). Long-context and vision options are in the [technical notes](docs/technical-notes.md).

For Ternary Bonsai 2.5 27B, save [`Ternary-Bonsai-2.5-27B-Q2_0.gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) as `models/Ternary-Bonsai-2.5-27B-Q2_0.gguf`, the name `serve-bonsai.ps1` looks for (`-Model` for another path). Details: [`engine/SERVE.md`](engine/SERVE.md#ternary-bonsai-25-27b-q2_0).

## <img src="docs/icons/gauge.svg" width="20" height="20" align="absmiddle" alt=""/> RX 9070 XT benchmarks

All numbers are true host wall clock on one RX 9070 XT 16 GB (Windows 11 WDDM). Baselines (`v0`, `Early`, `R0`, `R00`) are our own earlier `amd-infer` builds; the llama.cpp rows are stock `ggml-org/llama.cpp` releases. Click any chart to enlarge.

### Progress over 89 optimization rounds

<p align="center">
  <a href="https://saloqt.github.io/rdna4-amd-infer/">
    <img src="docs/progress-chart.svg" alt="AMD Radeon RX 9070 XT RDNA4 Inkling-2-Mini 26B IQ3_XXS R00-R89 Optimization Benchmarks" width="100%"/>
  </a>
  <br/>
  <sub><i>Click chart to open the full-screen interactive 89-round telemetry dashboard (R00-R89)</i></sub>
</p>

### Inkling-2-Mini (26B `IQ3_XXS` MoE with DSpark)

<p align="center">
  <a href="docs/inkling2-benchmarks.svg">
    <img src="docs/inkling2-benchmarks.svg" alt="Inkling-2-Mini 26B IQ3_XXS GGUF Benchmarks on AMD RX 9070 XT 16GB Windows WDDM" width="100%"/>
  </a>
</p>

<details>
<summary><img src="docs/icons/table.svg" width="14" height="14" align="absmiddle" alt=""/> <b>Raw Inkling-2-Mini (`IQ3_XXS`) Numbers Table (R00-R89)</b></summary>

| Metric | First Impl (`v0` / Early) | Prior (`R00`) | **Promoted (`R51 - R89`)** | Gain |
|---|---:|---:|---:|---:|
| **Matched Snake HTML (med)** | - | - | **221.3 tok/s** (`1,956` tok, `mtp 4.51`) | **+16.9%** vs R37 |
| **Matched OMP Prefill (24.1K)** | - | - | **5,396 tok/s** (`4.46 s` TTFT, `0` cached) | 24.1K real OMP |
| **Matched OMP Decode (24-40K)** | - | - | **206.3 tok/s** avg (`221.4` file write) | `50ms` warm TTFT |
| **4K Cold Prefill (`chunk=1024`)** | 1,118 tok/s *(v0)* | 4,644 tok/s (`882 ms`) | **6,135 tok/s** (`668 ms`) | **5.49x** vs v0 (`+32.1%` R00) |
| **16K Cold Prefill (`chunk=1024`)** | - | 4,368 tok/s (`3.75 s`) | **5,716 tok/s** (`2.87 s`; `5,721` R50) | **+30.9%** vs R00 |
| **Plain `T=1` Decode** | 90.5 tok/s | 109.2 tok/s | **127.3 tok/s** (`7.65 ms` GPU, R89; `126.6` R51) | **+40.6%** (`+16.6%` R00) |
| **DSpark Short Code (233)** | ~230 tok/s | 281.5 tok/s | **320.0 tok/s** (`1.01 ms` draft, `19.9 ms` ver, R89; `319.3` R51) | **+13.7%** vs R00 |
| **DSpark 16K Decode** | - | 138.6 tok/s | **170.7 tok/s** (`170.5` R89, `17.5 ms` T=8) | **+23.2%** (`-25.0%` ver) |
| **Live `ie-serve` Chat** | 118.2 tok/s | 146.7 tok/s | **169.5 tok/s** sampled (R30) *(greedy **191.2**, R51)* | **+43.4%** (`+14.7%` greedy) |
| **Prefix-Hit TTFT** | - | 2,113 ms (`14` tok) | **226 ms** (`8,192` tok cached) | **9.35x faster** |
| **CPU Sampling + DRY** | ~0.44 ms/step | 0.399 ms/step | **0.005 ms/step** (`0.006` R51) | **80x faster** |
| **Launches / Step** | 2,222 | 1,574 | **585** (`753` R52, `0.453 ms` issue) | **-73.7%** (`-62.8%` R00) |
| **SWA Disk Cache & Resume (`20K` Q4rot)** | 357.5 MB (`2.03 s`) | 181.3 MB (`1.11 s`) | **`-40.4%` cold / `-61.1%` prewarm** (`275 -> 164 / 107 ms`, `IoRing` + H2D pipe) | **1.68x - 2.57x faster** |
| **256K Prompt BPE (`261.6K` tok)** | - | `16.93 ms` (1T) | **`3.87 ms`** (4T stack BPE + seg cache, bit-exact) | **4.37x faster** |

The three `Matched` rows: `ie-serve` from `main` on 2026-11-30 (DSpark Q4_K, 5 drafts) driven by the real `omp -p "make a snake game in html"` client with low-effort thinking, three fresh sessions in an empty folder. Decode is the median of the three first file writes, prefill is the first request of the first session, and the 24-40K row averages 17 requests; the two requests in which the model re-emits the file it just wrote (`367` tok/s, `mtp 7.9`, the text is already in the context) are left out.

</details>

**256K filled context, Inkling-2-Mini (vs the R52 baseline):**

| Metric | R52 | R89 | Gain |
|---|---:|---:|---:|
| Cold fill of 261,632 tokens | 227 s | **106 s** | 2.14x faster |
| Time to first token (`inc256`) | 600-630 ms | **229 ms** | 2.75x faster |
| Live `ie-serve` decode with DSpark | 54.5 tok/s | **107.5 tok/s** greedy / **137.0** sampled | up to 2.51x |
| Free VRAM headroom (DXGI reserve) | +870 MiB | **+1,731 to +2,089 MiB** | 2.7-3.3x above the 640 MiB gate |

Full 256K table, vision encoder numbers and the kernel-level "why it is fast" write-up: [docs/technical-notes.md](docs/technical-notes.md).

### Inkling-2-Mini vs llama.cpp

Stock [llama.cpp](https://github.com/ggml-org/llama.cpp) release `b12847` (the Windows Vulkan and ROCm zips, unmodified), driven by the `omp -p "make a snake game in html"` client from the `Matched` rows above: three fresh sessions, a 24-26K-token agent prompt, low-effort thinking.

| Setup | Plain decode | With DSpark | Cold prefill (24-26K prompt) |
|---|---:|---:|---:|
| **`amd-infer`** | **102.1 tok/s** | **221.3 tok/s** (5 drafts) | **5,396 tok/s** (4.5 s) |
| llama.cpp `b12847` Vulkan | 22.7 tok/s | 33.1 tok/s (3 drafts), 32.4 (5 drafts) | 983 tok/s (26.2 s) |
| llama.cpp `b12847` ROCm (HIP) | 23.1 tok/s | - | 402 tok/s (63.8 s) |
| **`amd-infer` vs llama.cpp Vulkan** | **4.5x** | **6.7x** | **5.5x** |

Decode is the median of the three first file writes (the first request of a session that outputs at least 1,500 tokens). Cold prefill is the first request of the first session, with nothing cached; later sessions in one server reuse the prefix. When the model re-emits the file it just wrote, `amd-infer` reaches 368 tok/s and llama.cpp with DSpark 38-43 tok/s.

Setup details:
- `amd-infer`: `ie-serve` from `main` with `Inkling-2-Mini-Uncensored-IQ3_XXS-fast.gguf`, 96K f16 KV, the repo's DSpark drafter (`--dspark`, 5 drafts) or no drafting.
- llama.cpp: `llama-server -c 40960 -ngl 99 -fa on -ctk f16 -ctv f16 -np 1 --jinja` with AtomicChat's `Inkling-2-Mini-AD-IQ3_XXS.gguf`. DSpark rows add `-md dspark-Inkling-2-Mini-BF16-mainline.gguf --spec-type draft-dspark --spec-draft-n-max 3|5 -ngld 99` with the drafter from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). The ROCm build runs with the ROCm SDK from `.rocm-venv` on `PATH`.
- The agent prompt is 24.1K tokens for `amd-infer` and 25.7K for llama.cpp.
- Per-row medians and the individual runs are in [docs/llamacpp-comparison.json](docs/llamacpp-comparison.json). `llama-bench -p` is not used: it feeds random tokens, which route an MoE to nearly every expert, and measures about 300 tok/s on this model against about 1,000 tok/s on a real prompt.

### Saluki-27B (`Qwen3.8 IQ2-mix`, 128K, 16 GB)

<p align="center">
  <a href="docs/saluki-benchmarks.svg">
    <img src="docs/saluki-benchmarks.svg" alt="Saluki-27B Qwen3.8-27B IQ2-mix 128K Context Benchmarks on AMD RX 9070 XT 16GB: R0, R11 and current main" width="100%"/>
  </a>
</p>

<details>
<summary><img src="docs/icons/table.svg" width="14" height="14" align="absmiddle" alt=""/> <b>Raw Saluki-27B (`IQ2-mix`) Numbers Table</b></summary>

| Metric | First Impl (`R0`) | Promoted (`R11`) | **Now (`main`)** | Gain (newest vs `R0`) |
|---|---:|---:|---:|---:|
| **Matched Snake HTML (med)** | - | **142.1 tok/s** (`1,866` tok, `mtp 5.14`) | **162.9 tok/s** (`2,638` tok, `mtp 5.49`) | **+14.6%** vs `R11` |
| **Matched OMP Prefill** | - | **1,134 tok/s** (23.8K prompt, `21.0 s` w/ ckpts; **1,242** clean) | **1,349 tok/s** (19.8K prompt, `14.7 s`) | **+19.0%** vs `R11` w/ ckpts |
| **Matched OMP Decode (24-40K)** | - | **109.7 tok/s** avg (**166.0** file write) | **127.1 tok/s** avg (**163.9** file write) | **+15.9%** avg decode |
| **4.3K Cold Prefill** | 707 tok/s (`6.10 s`) | 1,177 tok/s (`3.67 s`) | **1,426 tok/s (`3.11 s`)** | **+101.7% · -49.0% TTFT** |
| **23.3K Cold Prefill** | 685 tok/s (`33.4 s`) | 1,242 tok/s (`18.8 s`) | **1,385 tok/s (`16.6 s`)** | **+102.2% · -50.2% TTFT** |
| **Sustained Decode** | 98.7 tok/s | **113.8 tok/s** *(peak **167.9** @ `mtp 5.79`)* | **133.9 tok/s** *(peak **163.8** @ `mtp 5.43`)* | **+35.7%** |
| **Warm 23K TTFT** | 377 ms | 258-286 ms (`23,234 / 23,312` cached) | **130 ms** (`23,083 / 23,147` cached) | **-65.5%** |
| **Disk Restart (26.7K)** | 22.9 s cold | 0.61 s *(157 MB state + KV blocks)* | **0.36 s** (`26,623 / 26,624` cached; `19.3 s` cold) | **64x faster** |
| **Rank-32 LoRA Decode** | 46-57 tok/s | **87-108 tok/s** (`IE_LORA_WAVE32=1`) | **120-185 tok/s** (`2` requests) | **~2.9x faster** |
| **128K KV Cache** | 12.10 GB (FP16) | 4.85 GB (Q8) | **4.85 GB** (`4,848,615,432` B at load) | **-60% KV VRAM** |

`Now`: `ie-serve` from `main` on 2026-11-30, production profile (128K, q8 KV, MTP7).
- Cold prefill, TTFT and disk restart: cold disk cache, documentation-text prompts of 4,442 / 23,084 / 26,624 tokens (the sizes of the `R0` / `R11` OpenCode / OMP prompts).
- `Matched` rows: the real `omp -p "make a snake game in html"` client with the agent profile (low-effort thinking, 512-token reasoning budget), three fresh sessions in an empty folder, 52 requests. Snake is the median of the three file writes, prefill is the first request of the first session (19,821 tokens, `0` cached), and the 24-40K row covers 38 requests.
- Sustained decode and LoRA rows: live `opencode run` and `omp -p` requests with the same profile and today's client prompts (OpenCode 9.4K tokens, OMP 18.9K tokens); sustained decode is 11 requests (1,074 tokens).
- Those cold agent prompts prefill at 1,330 tok/s (OpenCode, 9,368 tokens, `7.04 s`) and 1,345 tok/s (OMP, 18,918 tokens, `14.07 s`); warm turns take 104-191 ms, a new OMP session after a restart `0.63 s` (18,841 of 19,064 tokens from disk).

[`scripts/render_saluki_chart.py`](scripts/render_saluki_chart.py) draws the chart from [`docs/saluki-ledger.json`](docs/saluki-ledger.json).

</details>

### Ternary Bonsai 2.5 27B (`Q2_0`, 16 GB)

The 7.7 GB `Q2_0` file (ternary weights, Hadamard-folded) is read as 2-bit blocks on the CPU and the GPU: the GEMV kernels take the 72-byte super-blocks directly, and `ie_hadq` rotates each activation (signs, then a block-wise Walsh-Hadamard transform) before its Q8 quantization.

| Metric | Value |
|---|---:|
| Plain `T=1` decode, `ie-run` | **71.2 tok/s** (`14.05 ms` GPU, 519 GB/s) |
| Live `ie-serve` decode (65-token prompt) | **65-66 tok/s** greedy and sampled |
| Prefill, 120 tokens (`ie-run`) / 65 tokens (`ie-serve`) | **276 / 246 tok/s** |
| VRAM free after load | **8.5 GB** of 17.1 GB (q8 KV, 4096 context) |
| Top-1 vs llama.cpp `b11669` (CPU, 12 prompt positions) | **12 / 12** |
| GPU vs CPU logits (same positions) | top-1 **12 / 12**, largest logit difference 0.10, mean KL 5.5e-5 |

One RX 9070 XT on 2026-11-30, `IE_KV_Q8=1`, no drafts. Prefill runs the 8-token GEMV kernel, so the weights are read once per 8 prompt tokens.

## Go deeper

- [Interactive dashboard](https://saloqt.github.io/rdna4-amd-infer/): hover tooltips, frontier lines, 256K charts and a filterable ledger for every round (`R00-R89`)
- [Technical notes](docs/technical-notes.md): 256K long context, zero-VRAM vision, why each kernel is fast
- [Kernel masks and rollback switches](docs/kernel-controls.md): turn any promoted kernel off with an environment variable
- [Research summary](docs/research-summary.md) and [round ledger](docs/40round-ledger.json)

## <img src="docs/icons/folder.svg" width="20" height="20" align="absmiddle" alt=""/> Repository structure

| Path | Contents |
|---|---|
| [`engine/src/`](engine/src) | C11 engine: GGUF v3, HIP loader, arena planner, DSpark/MTP, disk cache, HTTP server, vision |
| [`engine/kernels/`](engine/kernels) | Custom `gfx1201` kernels: 218 Inkling-2, 81 Saluki-27B, 16 vision (10 WMMA) |
| [`engine/core/`](engine/core) & [`engine/laws/`](engine/laws) | Formally verified indexing/quantization core from [`hanw/amd.c`](https://github.com/hanw/amd.c) |
| [`engine/tools/`](engine/tools) & [`engine/tests/`](engine/tests) | Build scripts, `objdump` spill checks, CPU, DRY, shortlist, vision and cache tests |
| [`engine/serve-inkling2.ps1`](engine/serve-inkling2.ps1) · [`engine/serve-saluki.ps1`](engine/serve-saluki.ps1) · [`engine/serve-bonsai.ps1`](engine/serve-bonsai.ps1) | Server launchers with the tuned defaults |
| [`data/inkling2-shortlist/`](data/inkling2-shortlist) | Portable DSpark vocabulary shortlists (112 KB + 240 KB) |
| [`scripts/`](scripts) | Requantizer, shortlist builder, benchmark harness, dashboard and chart generators |
| [`docs/`](docs) | GitHub Pages dashboard, round ledger, charts, research notes |

## FAQ

<details>
<summary><b>Do I need a system ROCm install on Windows?</b></summary>

No. `engine/build-win.sh` compiles the `gfx1201` kernels with user-space `rocm-sdk` Python wheels (`amdclang`, `ld.lld`, `hipblas.dll`) on top of the standard Adrenalin driver.
</details>

<details>
<summary><b>How do 26B-27B models and 256K context fit in 16 GB?</b></summary>

At 64K-96K context Inkling-2-Mini leaves 3.7-3.9 GB of VRAM free. For 256K, `-Ctx 262144` stores the 8 global KV layers as `Q4_0` with a Hadamard rotation (2,304 MiB), rings DSpark's KV, and keeps rarely used MoE layers in host RAM behind a VRAM expert cache. Saluki-27B uses a `q8` KV cache for 128K. Details: [technical notes](docs/technical-notes.md).
</details>

<details>
<summary><b>Does it work with Open WebUI, OpenCode, OMP, Cline or the OpenAI SDK?</b></summary>

Yes. `ie-serve` exposes `/v1/chat/completions` and `/v1/models` with streaming, reasoning effort (`--effort`), tool calling (`--tool-temp 0`), image input and a loop penalty (DRY) that pauses inside tool calls.
</details>

<details>
<summary><b>Which GPUs are supported?</b></summary>

The custom kernels target the RDNA4 `gfx1201` (Radeon RX 9070 XT / RX 9070) with native `wave32` and WMMA. The base HIP kernels can be built for other `amdgcn` targets with `GPU_ARCH=...` in `engine/Makefile`.
</details>

<details>
<summary><b>What is upstream and what was added here?</b></summary>

The C11 engine, verified core, Lean laws, base `gfx1201` kernels and `ie-serve` come from [`hanw/amd.c`](https://github.com/hanw/amd.c). This repo adds the Windows 11 WDDM port, raw `IQ1_S`/`IQ1_M`/`IQ2_*`/`IQ3_XXS`/`Q2_K`/`Q2_0` loaders, Hadamard-rotated weights (Ternary Bonsai), the 315 custom kernels, DSpark with the vocabulary shortlist, 256K long context and zero-VRAM vision.
</details>

<details>
<summary><img src="docs/icons/book.svg" width="14" height="14" align="absmiddle" alt=""/> <b>Research Papers & Open-Source Repos Behind These Kernels</b></summary>

Full round-by-round citations are clickable inside the [Interactive Dashboard](https://saloqt.github.io/rdna4-amd-infer/) and [docs/research-summary.md](docs/research-summary.md):
- **Base Engine:** [`hanw/amd.c`](https://github.com/hanw/amd.c) (Han Wang's from-scratch C11 `gfx1201` inference engine & formally verified core)
- **ROCm & RDNA4 Kernels:** `ROCm/aiter` (`fmha_gfx1201`), `ROCm/composable_kernel`, AMD RDNA4 WMMA GEMM blogs, `ROCm/clr`
- **Inference Engines:** `vllm-project/vllm`, `sgl-project/sglang` (RadixAttention, Inkling-2-Mini loop fusion), `ggml-org/llama.cpp` (PR #9702, PR #32065, `iq3s_grid.h`), `flashinfer-ai/flashinfer`, `turboderp-org/exllamav3`, `Dao-AILab/causal-conv1d`, `LMCache/LMCache`
- **Speculative Decoding & MoE Papers:** DSpark (`arXiv:2607.05147`), Leviathan et al. (`arXiv:2211.17192`), FR-Spec (`arXiv:2502.14856`), MicroSpec (`arXiv:2605.26444`), SAM Decoding (`arXiv:2411.10666`), ForeSpark (`arXiv:2611.13442`), EAGLE-2 (`arXiv:2406.16858`), SonicMoE (`arXiv:2512.14080`), FlashInfer (`arXiv:2501.01005`), Mirage MPK (`arXiv:2512.22219`)

</details>

## Credit and license

The base C11 runtime, formally verified core (`engine/core/ie_core.h`), base `gfx1201` kernels and `ie-serve` architecture come from Han Wang's [`hanw/amd.c`](https://github.com/hanw/amd.c), and `engine/src/iq3s_grid.h` carries ggml's MIT header. Upstream has no `LICENSE` file, so this repository does not apply a separate open-source license over that code. If upstream adds a license or asks for changes or removal, this repo will follow.

---

<sub>Built on Windows 11 with an AMD Radeon RX 9070 XT (`gfx1201`) on top of [`hanw/amd.c`](https://github.com/hanw/amd.c).</sub>
