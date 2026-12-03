# Experiment 02: Blind Prefix Handoff

Retention is measured only on items answered correctly by the unmodified full forward baseline. `l*` is reported as the first scanned cutoff whose `pos_offset` retention falls below 90%; the last cutoff still at or above 90% is also shown.

## Qwen/Qwen2.5-1.5B-Instruct

### Task A
- Baseline accuracy: 60/60 = 100.0%
- l* (first below 90%): 12; last cutoff >=90%: 10
- Context tokens: min 280, max 295, mean 287.0
- l=0: pos_zero 100.0%, pos_offset 100.0%, tail5 0.0%
- l=2: pos_zero 100.0%, pos_offset 100.0%, tail5 0.0%
- l=14: pos_zero 43.3%, pos_offset 43.3%, tail5 0.0%
- l=28: pos_zero 0.0%, pos_offset 0.0%, tail5 0.0%

### Task B
- Baseline accuracy: 37/60 = 61.7%
- l* (first below 90%): 2; last cutoff >=90%: 1
- Context tokens: min 275, max 280, mean 278.0
- l=0: pos_zero 97.3%, pos_offset 97.3%, tail5 13.5%
- l=2: pos_zero 86.5%, pos_offset 86.5%, tail5 13.5%
- l=14: pos_zero 64.9%, pos_offset 64.9%, tail5 13.5%
- l=28: pos_zero 13.5%, pos_offset 13.5%, tail5 13.5%

## HuggingFaceTB/SmolLM2-1.7B-Instruct

### Task A
- Baseline accuracy: 60/60 = 100.0%
- l* (first below 90%): 12; last cutoff >=90%: 10
- Context tokens: min 291, max 307, mean 297.6
- l=0: pos_zero 100.0%, pos_offset 100.0%, tail5 0.0%
- l=2: pos_zero 95.0%, pos_offset 95.0%, tail5 0.0%
- l=6: pos_zero 93.3%, pos_offset 93.3%, tail5 0.0%
- l=12: pos_zero 86.7%, pos_offset 86.7%, tail5 0.0%
- l=24: pos_zero 0.0%, pos_offset 0.0%, tail5 0.0%

### Task B
- Baseline accuracy: 36/60 = 60.0%
- l* (first below 90%): 10; last cutoff >=90%: 8
- Context tokens: min 281, max 286, mean 284.0
- l=0: pos_zero 100.0%, pos_offset 100.0%, tail5 13.9%
- l=2: pos_zero 97.2%, pos_offset 97.2%, tail5 19.4%
- l=6: pos_zero 97.2%, pos_offset 97.2%, tail5 0.0%
- l=12: pos_zero 58.3%, pos_offset 58.3%, tail5 19.4%
- l=24: pos_zero 19.4%, pos_offset 19.4%, tail5 19.4%

## Observed control outcomes

- Qwen/Qwen2.5-1.5B-Instruct Task A: max |pos_zero-pos_offset| retention difference 1.7%; tail5 max retention 0.0%, final-layer tail5 retention 0.0%.
- Qwen/Qwen2.5-1.5B-Instruct Task B: max |pos_zero-pos_offset| retention difference 2.7%; tail5 max retention 13.5%, final-layer tail5 retention 13.5%.
- HuggingFaceTB/SmolLM2-1.7B-Instruct Task A: max |pos_zero-pos_offset| retention difference 0.0%; tail5 max retention 0.0%, final-layer tail5 retention 0.0%.
- HuggingFaceTB/SmolLM2-1.7B-Instruct Task B: max |pos_zero-pos_offset| retention difference 2.8%; tail5 max retention 19.4%, final-layer tail5 retention 19.4%.

## Qualitative observations

- `pos_zero` and `pos_offset` are nearly identical in both models. For a contiguous isolated query segment, a uniform RoPE position shift mostly cancels in relative-position attention; remaining differences are numerical/fp16 phase effects rather than a large semantic effect.
- `tail5` collapses to 0% throughout Task A and stays near the roughly one-in-four color-answer floor in Task B. The final five context positions do not act as a sufficient compressed summary; middle layers need access to a broad context shelf.
- Task A shows a sharp cliff after layer 10 in both models, while Task B degrades more gradually/noisily, especially for Qwen. Thus the measured boundary is task-dependent rather than a single model-wide layer.
- Validation compares the manual l=0 `pos_offset` path with a regular full forward pass; first-token agreement with complete greedy generation was 60/60 except for Qwen Task B (59/60). See `results.json` for argmax agreement and maximum logit difference.
- Difficulty tuning: Task B restates the affected state after the pre-conditional updates and conditional branch, but not after the final swap; the conditional uses a swap so final states never degenerate to one color.
