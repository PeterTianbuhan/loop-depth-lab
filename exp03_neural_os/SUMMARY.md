# Experiment 03 summary: Neural OS Scheduler

## Setup

- Model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, `torch.float16`, T4, attention implementation `sdpa` with explicit additive 4D masks for custom decoding.
- Total generated-token cap per question: `B=768`; sampling `temperature=0.6`, `top_p=0.95`; dataset seed `42`.
- Countdown answers are checked by a safe AST validator requiring each number exactly once; logic answers require exact integer equality.
- Unit tests passed before the run: 4D mask prefill diff `0`, cached-step diff `0`, KV batch-vs-solo diff `0.0175781`.

## Core results

| Method | Overall | Countdown | Logic | Mean generated tokens | IRQ events |
|---|---:|---:|---:|---:|---:|
| `single_cot_greedy` | 15/80 (18.8%) | 2.5% | 35.0% | 731.3 | 0 |
| `single_cot` | 19/80 (23.8%) | 15.0% | 32.5% | 730.5 | 0 |
| `majority_vote_3` | 2/80 (2.5%) | 2.5% | 2.5% | 768.0 | 0 |
| `neural_os_no_irq` | 18/80 (22.5%) | 7.5% | 37.5% | 627.9 | 0 |
| `neural_os` | 19/80 (23.8%) | 7.5% | 40.0% | 621.8 | 18 |

## Gain decomposition

- `KV isolation + explicit join()` versus independent 3-sample majority voting: **+20.0 percentage points**.
- `IRQ suspension + budget reallocation` versus Neural OS without IRQ: **+1.2 percentage points**.
- Full Neural OS versus ordinary single-line CoT: **+0.0 percentage points**.

## Implementation notes

- `.text` prefill is executed once per question. Forked threads reference the same read-only prefix tensors through `SharedPrefixCache`; each thread appends to physically independent local key/value tensors.
- `fork(K=3)` scans at most eight generation steps for the first high-entropy decision and selects the top-3 distinct next-token ids there. The absolute entropy threshold was reached on 32/80 questions; otherwise the scan stopped at its causal eighth-step fallback and `fork_threshold_hit=false` is recorded in `results.json`.
- Time slices are 32 generated tokens. IRQ fires on a 4-gram repeated three times or sustained high entropy with almost no numeric/operator progress; unused allocation is round-robin reassigned to surviving threads.
- `join()` concatenates prefix KV plus surviving thread-local KV frames. Thread keys keep the RoPE positions they had in their isolated virtual stacks; adjudication tokens start after `T_prefix + max_branch_len`. The custom additive 4D mask exposes all memory frames while preserving causality inside the adjudication/generation suffix.
