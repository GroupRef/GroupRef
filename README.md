# GroupRef-Eval

Official evaluation toolkit for **GroupRefBench** (*GroupRef: Benchmarking and Improving Identity-Faithful Video Generation with Multi-Person References*).

Given a generated video, an appearance-free indexed prompt, and ordered reference portraits, `groupref-eval` tracks participants without using the reference set, assigns the tracked participants to `@Image k` roles, and computes the nine GroupRefBench metrics.

## Metrics

| Group | Metrics |
| --- | --- |
| Identity & Composition | `Face`, `IDCov`, `Count`, `TempID`, `Garment` |
| Visual Quality | `IQ`, `Aes` |
| Instruction Following | `Action`, `Other` |

## Setup

Linux, Python 3.12, and a CUDA GPU are required.

```bash
bash scripts/install_gpu.sh
cp configs/models.example.json configs/models.json
```

Point `configs/models.json` at the local checkpoints. No weights are bundled or downloaded.

Prompt templates are not distributed. Place your own at:

```text
vlm/checklist_prompt.txt
vlm/combined_prompt.txt
vlm/runner/action_prompt.txt
vlm/runner/if_prompt.txt
```

## Inputs

See `examples/input.json` and `examples/checklist.json`. Paths are relative to the manifest. `references[i]` corresponds to `@Image i+1`; preserve prompt order.

```bash
groupref-eval validate-inputs inputs.json
```

## Run

```bash
export EVAL_API_URL=https://...
export EVAL_API_KEY=...
groupref-eval run inputs.json --models configs/models.json \
  --font /path/to/font.ttf --device cuda:0 --output results --allow-api
```

Use `--prepare-only` to compute the seven local metrics and render role-tagged keyframes without calling the judge. Use `--resume` to finish VLM scoring in the same output directory. For multi-GPU runs, expose one GPU per worker with `CUDA_VISIBLE_DEVICES` and use `--device cuda:0` inside each worker.

## Outputs

Each video writes `nine.json`. A run writes `records.json` (per-video metrics) and `aggregate.json` (model-level summaries including `Total`). Unavailable conditional measurements are `null` and excluded from their denominator.

## Layout

`evaluation/pipeline.py` runs the pipeline: detection, participant tracking and role assignment, local measurements, then VLM scoring. `evaluation/metrics.py` holds metric formulas. `vlm/` holds checklist extraction and judging.