<h1 align="center">inference-skills</h1>

<p align="center">
  An agent skill that increases self-hosted LLM GPU throughput and live decode speed<br>
  while holding TTFT, streaming smoothness, and quality bars.
</p>

<p align="center">
  <img src="docs/throughput-waterfall.png" alt="6,174 to 20,448 tok/s on 8xB300s. Chained waterfall from Base GPUs 6,174, Prefill tune +6,531, Drafter +954, SGLang + FP4 +3,208, 1-node PD +3,581, to Full stack 20,448 tok/s." width="820">
</p>

<p align="center"><sub>3.31x 8x B300 throughput progression from applying this method to one production serving fleet. Read <a href="#what-the-numbers-mean">what the numbers mean</a> before quoting them.</sub></p>

## What it is

[`inference-tune`](skills/inference-tune/SKILL.md) is a skill for a coding agent. It audits real GPU serving engines by their actual scheduler and cache bottlenecks (not `nvidia-smi` utilization), walks the highest-leverage levers in order—prefill/decode scheduling, custom speculative drafters with scale-locked MXFP4 QAT, engine/kernel/HBM placement upgrades, cache-aware routing, and single-node PD disaggregation without RDMA—and gates every step on quality checks, matched-concurrency sweeps, and stratified live twin canaries.

It is plain instructions in one file. There is nothing to build or run.

## Install

Copy the skill folder into your agent's skills directory.

```bash
git clone https://github.com/kbdevs/inference-skills.git
mkdir -p ~/.claude/skills && cp -R inference-skills/skills/* ~/.claude/skills/
```

For Codex:

```bash
mkdir -p ~/.codex/skills && cp -R inference-skills/skills/inference-tune ~/.codex/skills/
```

For one repo only, copy `skills/inference-tune` into that repo's `.claude/skills/` or `.agents/skills/` directory instead. Check your agent's docs if it keeps skills somewhere else.

## Try it on your serving stack

Paste this into your coding agent. It reads only; nothing changes until you say so.

```text
Use the inference-tune skill. Audit our LLM serving configs and telemetry in read-only mode:
1. Inspect our engine configs, launch flags, router/gateway code, and any prior tuning notes. Compute our current uncached prefill ceiling and check whether DP attention matches TP size and whether routing is prefix-cache-aware.
2. List the baseline metrics we should capture across light, medium, and peak streams/GPU (aggregate tok/s/GPU, per-user decode p10/p50/p90, TTFT p50/p95, inter-token gap95, prefix cache hit rate, speculative accept length, warm restart time, and error rate).
3. Rank the highest-leverage candidates across prefill/decode scheduling, engine/kernel flags, GPU memory placement, single-node 4P/4D PD disaggregation over TCP loopback, speculative drafter training/K tuning, and host hygiene.
4. Define the exact quality gate, matched-concurrency sweep, and stratified live twin-canary plan before any fleet rollout.
Report first. Do not edit configs, claim GPUs, or touch production nodes until I say so.
```

## What it covers

- **The right counters & noise floor.** Ignores misleading `nvidia-smi` SM%, reads engine queue/pass/cache/accept counters, matches sweeps by `streams/GPU` on real prompt shapes with warmup discarded and fresh seeds, verifies env vars actually reached the engine, and measures baseline spread before calling a win.
- **Prefill/decode scheduling.** Computes the uncached prefill ceiling, tunes `prefill-decode-interval` and `chunked-prefill-size` (with matching per-rank MoE token caps) to hold margin on both TTFT `p95` and decode `p10`.
- **Engine releases, kernels & HBM placement.** Isolates engine upgrades before layering kernel flags (such as FP4 indexers), tests experimental kernels under real concurrency to catch crashes/OOMs, and moves CPU huge-page lookup tables onto spare GPU HBM to cut restart times 2–3x and smooth `gap95`.
- **DP attention, cache-aware routing & RDMA-free 1-node PD.** Keeps `--attn-dp-size == --tp-size` on wide TP MoE/MLA layouts (avoiding 25–70% throughput collapses and eval failures), adds cache-aware DP routing (`+15–25 pp` prefix hits), and splits an 8-GPU node into `4P/4D` over local TCP loopback (`Mooncake` + `sgl-router`) inside one failure domain with zero RDMA or cross-node firewall changes.
- **Speculative decoding & MXFP4 QAT.** Trains drafters on verified real production traces, locks per-block scales during MXFP4 QAT so a single weight crossing a binade edge does not double the E8M0 scale across all 32 weights in its block (`1,090 -> 0` scale flips), watches forward-KL collapse on deep draft slots (`k=4, 5`), and gates draft length `K` at peak concurrency (`128+` streams) rather than low load.
- **Host hygiene & proof discipline.** A/Bs OS tweaks instead of assuming them (catching EPYC `performance` governor losing `3–11%` to `schedutil`), enforces page-cache eviction (`POSIX_FADV_DONTNEED`) and persistent `CUDA_CACHE_PATH`, requires quality gates before speed counts, and promotes only after stratified live twin canaries and one-node-at-a-time off-peak rolls.

## Live production per-user decode

<p align="center">
  <img src="docs/live-decode-bars.png" alt="140 to 250 tok/s per user on 8xB300s. Before vs After live production per-user decode speed: p10 (tail) 98 to 190 (+93%), p50 (median) 140 to 250 (+79%), p90 (fast) 223 to 398 (+78%)." width="820">
</p>

## What the numbers mean

Both charts come from applying this method to one team's 8x B300 MoE + speculative-decoding serving fleet. Treat them as examples of the method, not universal hardware benchmarks.

- **Throughput waterfall (top, `6,174 -> 20,448 tok/s`, `3.31x`):** Chained 8x B300 aggregate output throughput starting from the day-1 baseline (`29.4 calls/s * 210 output tokens = 6,174 tok/s`), multiplying each consecutive controlled step sequentially without double-counting overlapping gains. Because the stack evolved across engine generations and benchmark replays, treat the waterfall as a chained progression across verified stages rather than a single day-1 vs. final simultaneous run.
- **Live decode bar chart (above, `140 -> 250 tok/s` p50):** Direct before-and-after live production server-side per-user decode speed on an 8x B300 node under real evening traffic (`0` errors) after rolling the full stack live.
- **Honest tradeoff on 1-node TCP PD:** Splitting `4P/4D` over local TCP loopback cut peak replay tail TTFT `p95` from `5.13 s` to `1.94 s` (`-62%`), cut inter-token `gap95` from `101.4 ms` to `34.0 ms` (`3.0x` smoother), raised prefix cache hit rate from `70.1%` to `89.8%`, and dropped warm restarts from `386 s` to `112 s`, while adding ~`200–350 ms` to median TTFT (`p50`) for the local KV transfer hop—a strong net win on time-to-50-tokens and time-to-completion.

| Stage | Measurement basis | Controlled delta | Chained 8x B300 tok/s | Notes |
| --- | --- | ---: | ---: | --- |
| Base GPUs | Day-1 default TP2 (`interval=16`, `16k` chunk, shipped drafter) | `1.00x` | `6,174` | `29.4 calls/s` at TTFT/decode bars (`210` out tok/call) |
| + Prefill tune | `interval=6`, `32k` chunk, raised MoE per-rank token cap | `+105.8%` | `12,705` (`+6,531`) | `60.5 calls/s` at the same latency bars |
| + Custom drafter | Production-trace drafter (`K=5`), controlled TP4 replay | `+7.51%` | `13,659` (`+954`) | Live twin canary: `+13.9%` median decode (`129 -> 147 tok/s`), `-11.3%` TTFT `p95` |
| + SGLang 1.0 + FP4 | SGLang 1.0 + FP4 indexer at `32 streams/GPU` replay | `+23.49%` | `16,867` (`+3,208`) | `1,259.9 -> 1,555.8 tok/s/GPU`, `0` errors, 100% quality pass |
| + 1-node PD + Engram | `4P/4D` TCP loopback + GPU Engram + Rust `sgl-router` (`32/GPU`) | `+21.23%` | `20,448` (`+3,581`) | `1,555.8 -> 1,886.1 tok/s/GPU` (`15,089 tok/s` raw peak replay), `386s -> 112s` restart |

| Live 8x B300 decode (evening prod) | Before | After | Delta |
| --- | ---: | ---: | ---: |
| `p10` (tail) | `98 tok/s` | `190 tok/s` | `+93%` |
| `p50` (median) | `140 tok/s` | `250 tok/s` | `+79%` |
| `p90` (fast) | `223 tok/s` | `398 tok/s` | `+78%` |

## Layout

```text
skills/
  inference-tune/
    SKILL.md
docs/                     # charts used in this README
```

## License

[MIT](LICENSE)
