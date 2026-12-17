---
name: inference-tune
description: Increase self-hosted LLM GPU throughput and per-user decode speed while holding TTFT, streaming smoothness, and quality bars. Audits prefill/decode scheduling, prefix caching, kernel/memory placement, DP-attention routing, single-node PD disaggregation, speculative drafter QAT, and host settings using matched concurrency sweeps, quality gates, and live twin canaries.
---

# Tune GPU inference

Increase the user's target inference metric (aggregate throughput, per-user
decode speed, tail TTFT, or restart time) without degrading output quality,
tail latency SLOs, or failure rate. Read the repository's serving configs,
router/gateway code, and prior experiment logs before touching a node.

## Start read-only

For an audit, read serving release configs, engine images and flags, router and
gateway code, telemetry dashboards/counters, and any "what we tried" log first.
Report the baseline, bottlenecks, and ranked candidate changes before editing
configs, claiming GPUs, running load sweeps, or rolling nodes. Never edit a
live serving release file in place; write each candidate as a new immutable
config beside the current release and keep the previous config intact for
rollback.

## Establish the baseline

Measure the serving engine on its real bottleneck, not on misleading utilization
charts:

- **Do not use `nvidia-smi` GPU utilization as a capacity signal.** SM
  utilization often reads 96–100% from a third of true capacity upward. Read the
  engine's own counters instead (`cuda_graph_passes`, `realtime_tokens`,
  `num_queue_reqs`, `queue_time`, prefix cache hit rate, speculative accept
  length) alongside end-to-end request latencies.
- **Judge every change against both latency and speed bars at once.** Prefill
  and decode compete for GPU time; every tuning knob shifts work between them.
  Record together: aggregate `tok/s/GPU`, per-user decode `p10 / p50 / p90`,
  TTFT `p50 / p95`, inter-token streaming jitter (`gap95`), prefix cache hit
  rate, speculative accept length, error rate, and cold/warm restart time.
- **Match benchmarks by `streams/GPU` and real prompt shape.** Replay sanitized
  production traces or shape-matched multi-turn workloads (prompt length
  distribution, prefix cache share, tool rounds, output length) across light,
  medium, and peak concurrency (for example `4`, `16`, and `32 streams/GPU`).
  Discard 1–3 minutes of warmup so first-use JIT/kernel compilation does not
  pollute TTFT. Change the random seed after every run so KV cache leftovers do
  not inflate the second pass.
- **Quantify baseline noise first.** Run repeat baselines to measure natural
  spread; a single trial only proves effects larger than `max(3%, 1.5x baseline
  spread)`. Remember that GPU serving engines are non-deterministic even at
  temperature 0—evaluate determinism as a rate against a same-config rerun, not
  exact string identity.
- **Verify every knob actually took effect.** Environment variables and
  experimental flags often emit no startup log line, making "applied with no
  effect" look identical to "ignored." Confirm in engine startup/runtime
  introspection that the flag reached the worker before scoring a trial.

## Optimize in order of leverage

Work through the largest structural ceilings first, testing one variable at a
time where possible:

### Prefill/decode scheduling and chunk sizing
- **Compute the uncached prefill ceiling.** For chunked-prefill engines that
  interleave prefill and decode, uncached prompt capacity scales roughly as
  `attention_ranks * chunked_prefill_size * decode_rounds_per_sec /
  prefill_decode_interval`. If prompts queue and TTFT climbs while decode speed
  has plenty of headroom, lower `prefill-decode-interval` and raise
  `chunked-prefill-size` (raising any per-rank MoE token cap such as
  `MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` to cover the larger chunk).
- **Leave margin on both bars.** Pushing interval too low starves decode speed
  at peak load; pushing it too high triggers queue timeouts when traffic spikes.
  Pick the knee that holds margin on both TTFT `p95` and decode `p10`.

### Engine releases, kernels, and memory placement
- **Isolate the engine upgrade first.** Benchmark a newer engine image with
  unchanged flags before enabling new kernels or topology shifts, and audit
  breaking CLI renames (for example `--enable-dp-attention` moving to
  `--attn-dp-size`).
- **Gate experimental kernels at real concurrency.** Kernels like FP4 attention
  or indexer paths can deliver 20%+ throughput wins, while experimental MoE or
  attention backends can pass single-stream quality checks and crash or OOM at
  `16+` concurrent streams. Never qualify a kernel flag on a single-request
  smoke test alone.
- **Move CPU lookup tables to GPU HBM when free VRAM allows.** Placing
  auxiliary lookup tables (such as GPU-side `peer_read` Engram tables) in spare
  HBM avoids hundreds of gigabytes of CPU huge-page faulting at boot, cuts
  restart times 2–3x, and reduces tail inter-token stalls (`gap95`).
- **Measure prefix-cache survival before adding cache tiers.** Check real
  multi-turn prompt stability before enabling aggressive slot eviction or host
  hierarchical KV caches. Verify actual host-cache hit share against host RAM
  and backup bandwidth—a sub-1% host hit share rarely pays for hundreds of GiB
  of host RAM.

### Parallelism, cache-aware routing, and single-node PD disaggregation
- **Keep data-parallel attention matched to tensor parallelism on MoE/MLA
  models (`--attn-dp-size == --tp-size`).** Dropping DP attention on wide TP
  (`TP4`/`TP8`) duplicates KV reads across ranks and can collapse aggregate
  throughput by 25–70%, spike errors, and degrade eval quality.
- **Front DP and disaggregated workers with cache-aware routing.** Use a
  cache-aware, DP-aware router (such as `sgl-router --policy cache_aware
  --dp-aware`) so repeated conversation prefixes land on warm KV ranks, and
  verify prefix cache hit rate jumps (often `+15` to `+25` percentage points)
  alongside lower tail TTFT. Keep worker ports cleanly spaced and check for
  metrics-publisher flags that conflict on disaggregated prefill workers.
- **Use single-node Prefill/Decode disaggregation before building multi-node
  RDMA.** On an 8-GPU node, splitting `4P / 4D` (for example `1xDEP4` prefill +
  `1xDEP4` decode) over local TCP loopback (`Mooncake` TCP loopback) with a
  local cache-aware router eliminates prefill/decode interference inside one
  node's failure domain—with zero RDMA hardware or cross-node firewall changes.
  Account explicitly for the tradeoff: local TCP KV transfer can add modest
  median TTFT (`p50`) while slashing tail TTFT (`p95`), streaming jitter
  (`gap95`), and time-to-completion while lifting throughput and live decode
  speed dramatically.

### Speculative decoding and domain-specific drafters
- **Train drafters on real production traffic traces.** Generic shipped
  drafters often underperform on real multi-turn chat, tool-calling, and
  reasoning distributions. Capture aligned top-K target traces with strict
  checksum and alignment verification, and gate improvements on held-out
  production replays.
- **Lock block scales during MXFP4 / block-quantized QAT.** In block-scaled FP4
  formats (such as E2M1 weights sharing one E8M0 power-of-two scale per 32
  weights), a single weight nudging past a binade boundary (`+/-6 * 2^h`)
  doubles the scale for all 32 weights in its block, halving resolution and
  causing an immediate acceptance cliff. Lock per-block scales during QAT so
  weights update inside existing binades with zero scale flips and zero export
  quantization loss.
- **Watch forward-KL collapse on deep draft slots.** Strong mode-covering
  forward KL (`KL(p_target || q_draft)`) with slow positional decay can
  overwhelm survival-weighted acceptance at deeper draft slots (`k=4, 5`) and
  erode single-turn instant and general-domain acceptance. Tune KL weight as a
  single-variable A/B and inspect per-position acceptance (`alpha_1..alpha_K`).
- **Gate draft block size (`K`) at peak concurrency.** A larger `K` (such as
  `K=6` vs `K=5`) can win at 16 streams and regress decode `p10` and TTFT `p95`
  at 128+ streams.
- **Evaluate across slices, not one score.** Gate every candidate drafter on
  production replay, held-out prompts, single-turn instant, multi-turn mixes,
  reasoning efforts, and general-domain prompts so gains on long thinking turns
  do not silently degrade short ordinary turns.

### Host, OS, and operational hygiene
- **A/B every OS "optimization" instead of assuming it helps.** Forcing the CPU
  `performance` governor can lose 3–11% throughput to `schedutil` on high-core
  EPYC hosts by limiting single-core turbo headroom. Tuning `MALLOC_ARENA_MAX`
  can raise physical RSS; turning off `numa_balancing` can be a no-op.
- **Fix verified host overhead.** On dual-socket nodes with cross-socket memory
  spills, verify NUMA pinning (containers need `CAP_SYS_NICE` for hard
  `numactl --membind`). Persist `CUDA_CACHE_PATH` to eliminate cold PTX JIT
  stalls across restarts. Evict large training or trace-capture files from the
  OS page cache (`POSIX_FADV_DONTNEED`) before starting serving engines or
  returning leased GPUs.
- **Maintain a "what we tried" ledger.** Record every tested flag, layout,
  kernel, and drafter—including rejected, broken, and no-effect runs—along with
  the exact condition under which it should be re-tested ("again when...").

## Prove the change

- **Quality gate before speed counts.** Any change to precision, kernels,
  engine image, or weights must pass quality checks (math, tool calls,
  long-context recall, reasoning structure, and perplexity/loss) before its
  speed numbers count.
- **A benchmark win earns a live twin canary, never a fleet rollout.**
  Synthetic and replay mixes almost always differ from live prompt lengths,
  cache ratios, and output lengths. Deploy the candidate to one engine or
  half-node beside its untouched twin under real traffic.
- **Stratify twin readouts and avoid warm-up traps.** Sticky routing and
  helper traffic can skew prompt and output sizes between twins. Run a
  pre-canary A/A check, stratify live A/B comparisons by request class, prompt
  shape, and in-flight concurrency, and ignore the first minutes after restart
  (router probes, helper bursts, and reset adaptive gateway limits).
- **Roll one node at a time, off-peak.** Restarting a second node while another
  is draining degrades tail decode across remaining nodes. Drain and shut down
  in reverse dependency order (`gateway -> router -> engine`), verify zero
  upstream errors and clean restart counts, and require explicit owner approval
  before changing live production serving.

## Deliver

Report the root bottleneck, the exact config/code change, quality gate results,
and a before/after evidence table with units, `streams/GPU`, workload shape,
sample counts, error counts, and tradeoffs. Keep controlled sweeps, chained
multi-stage totals, live twin canaries, and fleet post-rollout numbers visibly
separate.

For public posts or charts, use measured comparisons with zero baselines,
direct labels, and clear hardware and unit labels. Strip all internal host
names, task or PR IDs, private model tags, vendor names, fleet sizes, daily
volumes, and credentials before publishing.
