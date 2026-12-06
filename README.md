# Team Dexterity — π0.5 for the 2026 BEHAVIOR Challenge

[![Model on HF](https://img.shields.io/badge/🤗%20model-pi05--behavior--2026--dexterity-yellow)](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity)
[![Results & videos](https://img.shields.io/badge/🤗%20results%20%26%20videos-b1k2026--rollout--videos-yellow)](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Weights: Gemma terms](https://img.shields.io/badge/weights-Gemma%20Terms%20of%20Use-orange)](LICENSE_GEMMA.txt)
[![checks](https://github.com/VivekChandra1324/behavior-2026-dexterity/actions/workflows/checks.yml/badge.svg)](https://github.com/VivekChandra1324/behavior-2026-dexterity/actions/workflows/checks.yml)
[![Technical report](https://img.shields.io/badge/report-PDF-red)](report/report.pdf)

Code, a step-by-step guide and a [technical report](report/report.pdf) to fine-tune **π0.5** ([openpi](https://github.com/Physical-Intelligence/openpi), JAX)
on the official demonstrations of the **[2026 BEHAVIOR Challenge](https://behavior.stanford.edu/challenge/index.html)**:
100 long-horizon household tasks performed by a Galaxea R1 Pro robot in the OmniGibson simulator. It is written to
run on *your* hardware — paths, number of GPUs and batch size are settings — and was tested end to end from a fresh
clone on 2× H100.

**Result — self-evaluated overall score 0.339** on the public test set with the official evaluator: 853 rollouts,
154 full successes, 79 of 100 tasks scoring. Per-task table: [docs/RESULTS.md](docs/RESULTS.md). On the
[official leaderboard](https://huggingface.co/spaces/behavior-1k/2026-challenge-leaderboard) the entry is listed as
self-reported (Q 0.339, success rate 0.154, counting the 147 instances not run as failures).

<p align="center">
  <img src="docs/media/rollout-dishes.gif" width="448" alt="Simulated R1 Pro robot carrying dirty dishes to a kitchen sink: two wrist-camera views on the left, the head-camera view on the right">
  <br>
  <sub><b>Simulation, self-evaluation.</b> <code>putting_dirty_dishes_in_sink</code>, instance 305: full success in 251.5 s of
  simulated time, shown at 24× speed. Left: wrist cameras; right: head camera.
  <a href="https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/blob/main/videos/putting_dirty_dishes_in_sink_305_0.mp4">Full video</a> ·
  <a href="https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/tree/main/videos">all 853 rollouts</a></sub>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/task-scores-dark.png">
  <img src="docs/media/task-scores-light.png" alt="Bar chart of the 100 task scores sorted from 0.85 down to 0; 79 tasks score above 0; mean 0.339; short, medium and long tasks are spread throughout">
</picture>

## Contents

* [Release](#release) · [Requirements](#requirements) · [Quick start](#quick-start) · [What we did](#what-we-did)
* [Exact versions](#exact-versions) · [Repository layout](#repository-layout) · [Using our trained model](#using-our-trained-model) · [FAQ](#faq)
* [License](#license) · [Acknowledgements](#acknowledgements) · [Citation](#citation)
* Full guide: **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** — every step, timings, sizing for your GPUs,
  multi-machine training, what mattered, troubleshooting.

## Release

| what | where |
|---|---|
| Training **and serving** code + guide | this repository |
| Technical report | [report/report.pdf](report/report.pdf) (LaTeX source: `report/report.tex`) |
| Trained model, step 135,199 (12.4 GB, orbax) | 🤗 [VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity) |
| Ready-to-run policy server (all 100 tasks, one 24 GB GPU) | [`ghcr.io/vivekchandra1324/b1k-pi05-policy:135199`](https://github.com/users/VivekChandra1324/packages/container/package/b1k-pi05-policy) (as submitted) · `:135199-terms` (the same image plus the Gemma Terms of Use, NOTICE and licence under `/licenses/b1k-pi05-policy/`) |
| Self-evaluation: 853 result JSONs + evaluation README | 🤗 [submission.zip](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/resolve/main/submission.zip) · [README](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/blob/main/README.md) |
| All 853 rollout videos | 🤗 [VivekChandra/b1k2026-rollout-videos/videos](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/tree/main/videos) |

Related: [challenge website](https://behavior.stanford.edu/challenge/index.html) ·
[leaderboard](https://behavior-1k-2026-challenge-leaderboard.hf.space) ·
[official dataset](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos) ·
[BEHAVIOR-1K / OmniGibson](https://github.com/StanfordVL/BEHAVIOR-1K) · [openpi](https://github.com/Physical-Intelligence/openpi)

## Requirements

| | |
|---|---|
| GPUs | **at least 2× 80 GB** (tested on 2× H100 with our full configuration); we trained on 8× H100. One 80 GB GPU works only with the EMA copy turned off. Details: [guide §5](docs/TRAINING_GUIDE.md#5-size-the-run-for-your-gpus) |
| RAM | ~192 GB per machine (the 2-GPU test peaked at 147 GB) |
| Disk | ~2 TB: dataset 1.2 TB + 224 copy 0.57 TB + ~190 GB of caches in `$WORK/cache` + ~25 GB per checkpoint (the 1.1 TB of original videos can be deleted after step 3). Nothing large is written to `$HOME` |
| Software | Linux, NVIDIA driver for CUDA 12, git, ffmpeg with libx265, Python ≥ 3.9, [uv](https://docs.astral.sh/uv/), the `hf` CLI |
| Accounts | none — the dataset, base weights and this repository are public |

## Quick start

```bash
# 0. prerequisites (details: guide §0)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install "huggingface_hub[cli,hf_xet]"                  # plus git and ffmpeg (with libx265) from your OS
export WORK=/path/to/a/large/disk/b1k && mkdir -p $WORK/data    # everything lives under $WORK
export UV_CACHE_DIR=$WORK/cache/uv                              # keeps uv's ~13 GB package cache off $HOME

# 1. code: openpi (BEHAVIOR fork) at the pinned commit + our changes
cd $WORK && git clone https://github.com/VivekChandra1324/behavior-2026-dexterity.git && cd behavior-2026-dexterity
bash scripts/setup_openpi.sh $WORK/openpi-b1k
(cd $WORK/openpi-b1k && GIT_LFS_SKIP_SMUDGE=1 uv sync && uv run python -c "import jax; print(jax.devices())")

# 2. data (1.2 TB) and 3. the 224x224 training copy without B-frames (8-12 h on ~48 cores)
bash scripts/download_dataset.sh $WORK/data/2026-challenge-demos
python3 scripts/transcode_rgb224.py --src $WORK/data/2026-challenge-demos --dst $WORK/data/2026-challenge-rgb224 --workers 48
python3 scripts/verify_rgb224.py   --src $WORK/data/2026-challenge-demos --dst $WORK/data/2026-challenge-rgb224   # must report 0 problems

# 4. normalisation statistics + stage table (~1 h 40 min)
bash scripts/prepare_assets.sh $WORK/openpi-b1k

# 5. set your GPU count / batch in configs/train.env (guide §5), then 6. train -- re-run the same command to resume
bash scripts/train.sh $WORK/openpi-b1k
```

For 2 GPUs, set in `configs/train.env`: `BATCH_SIZE=64`, `FSDP_DEVICES=2`, `PEAK_LR=1.8e-5`, `NUM_WORKERS=8` and a
`TOTAL_STEPS` that fits your time budget.

## What we did

* **Model:** π0.5 (PaliGemma vision-language backbone + flow-matching action expert, 3.35 B parameters), fine-tuned
  from `pi05_base` on all 100 tasks at once. Inputs: three RGB cameras at 224×224 + proprioception; no depth.
  The language prompt is the task's snake_case name (e.g. `turning_on_radio`).
* **Data:** the official 20,000 demonstrations, re-encoded to 224×224 RGB **without B-frames** — the change that
  made the data loader fast enough to feed the GPUs (25 → 82 samples/s).
* **Recipe** (each choice measured against an alternative — see the guide §7): 15 flow-matching samples per example,
  quantile-normalised state and z-scored actions, task sampling ∝ frames^0.5, an auxiliary temporal-stage head,
  vision tower trained, warmup-stable-decay schedule with peak LR 6.4e-5.
* **Scale:** global batch 832 on 8× H100 for 135,200 steps (112.5 M samples ≈ 0.53 epochs, ~2,400 H100-hours).
* **Inference** (in the Docker image): replanning every 20 steps from a compressed 26-step action chunk, and a
  per-task gripper re-open rule derived from the demonstrations.

## Exact versions

Everything the result depends on, pinned:

| component | version |
|---|---|
| openpi (BEHAVIOR fork `wensi-ai/openpi`, branch `behavior`) | commit `0cc8e355f7bac0976db1cc3139b1ff0379feea60` ([openpi/BASE_COMMIT](openpi/BASE_COMMIT)) + [our overlay](openpi/CHANGES.md) |
| dataset `behavior-1k/2026-challenge-demos` | revision `4f50b44796641a4d526a19d9aeadc8aa51e2f2c2` (pinned in `scripts/download_dataset.sh`) |
| base weights | `gs://openpi-assets/checkpoints/pi05_base/params` (Physical Intelligence) |
| trained model `VivekChandra/pi05-behavior-2026-dexterity` | revision `2b977b566a0da8febeb5629b8ea17ee7ea23eebd`, checkpoint step 135,199 |
| policy server image | `ghcr.io/vivekchandra1324/b1k-pi05-policy:135199` = `sha256:8b1a29bbc7821a5e8536776e7532cb8a342c2473e5321c4dd0b4eec79d29260c` |
| evaluator | BEHAVIOR-1K v3.9.3 (exact command in the [evaluation README](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/blob/main/README.md)) |

**Tests.** CI runs fast static checks (shell and Python syntax, JSON, citation metadata). The policy-wrapper unit tests
(`openpi/overlay/src/openpi/shared/eval_b1k_wrapper_test.py`) need the full openpi environment (JAX, PyTorch) and are
run after setup: `cd $WORK/openpi-b1k && uv run pytest src/openpi/shared/eval_b1k_wrapper_test.py`.

## Repository layout

```
configs/train.env               exact configuration of our final run, every switch explained
scripts/setup_openpi.sh         openpi (BEHAVIOR fork) at the pinned commit + our overlay
scripts/download_dataset.sh     official dataset from Hugging Face (RGB + low-dim; depth optional)
scripts/transcode_rgb224.py     build the 224x224, B-frame-free training dataset
scripts/verify_rgb224.py        check it before training
scripts/prepare_assets.sh       normalisation statistics + stage table, where train.sh expects them
scripts/compute_norm_stats.py   (used by prepare_assets.sh) statistics without decoding video
scripts/compute_stage_table.py  (used by prepare_assets.sh) per-task stage counts for the stage head
scripts/train.sh                train, or resume from the newest checkpoint
scripts/serve.sh                serve a checkpoint to the evaluator with our inference settings (= the Docker image)
scripts/derive_gripper_table.py rebuild serving/gripper_table.json from the demonstrations
scripts/plot_task_scores.py     the per-task score chart above, from report/task_scores.csv
serving/                        serve.env (model switches, as trained) + gripper_table.json (gripper re-open rule)
report/                         technical report (PDF + LaTeX source)
openpi/overlay/                 our modified openpi files    openpi/CHANGES.md   what changed and why
docs/TRAINING_GUIDE.md          the step-by-step guide       docs/RESULTS.md     per-task results
docs/media/                     README rollout GIF and score chart
```

## Using our trained model

* **Policy server (simplest):** `docker run --gpus all -p 8000:8000 ghcr.io/vivekchandra1324/b1k-pi05-policy:135199`
  serves all 100 tasks over the BEHAVIOR WebSocket policy protocol on port 8000, offline, on one 24 GB GPU. Evaluate
  it with the official evaluator from [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) (see the
  [evaluation README](https://huggingface.co/datasets/VivekChandra/b1k2026-rollout-videos/blob/main/README.md) for
  the exact command we used).
* **From source (same code and settings as the image):** set up openpi as in Quick start step 1, download the
  weights with `hf download VivekChandra/pi05-behavior-2026-dexterity --local-dir $WORK/pi05-dexterity`, then
  `bash scripts/serve.sh $WORK/openpi-b1k $WORK/pi05-dexterity/checkpoint` (port 8000; one GPU, ~8.5 GB). Run the
  official evaluator with `--replay-action-chunk-size 20` (recommended; per-step requests are equally correct).
* **Weights:** [VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity)
  — orbax checkpoint (`checkpoint/params`, `checkpoint/assets`) for openpi's `pi05_b1k` config; the model card
  lists the settings that must match training. Also a good starting point for further fine-tuning.

## FAQ

**Can I train on fewer or smaller GPUs?** Yes, with a smaller batch and more steps — see the measured memory table
in [guide §5](docs/TRAINING_GUIDE.md#5-size-the-run-for-your-gpus). 2× 80 GB is the smallest setup we tested with
the full configuration; one 80 GB GPU needs `--ema-decay None`.

**How long does it take?** Our full run: ~11 days on 8× H100. Throughput scales roughly with GPU count, so plan
your sample budget (`TOTAL_STEPS × BATCH_SIZE`) to your time; we used 112.5 M samples (half an epoch).

**Do I need the depth videos?** No. π0.5 does not read them; skipping them saves 2.1 TB.

**Can I skip the 224×224 transcode?** You can, but training will be several times slower: the loader cannot keep
up with the GPUs on the original videos (B-frames, 10× the bytes). See [guide §3](docs/TRAINING_GUIDE.md#3-build-the-224224-training-dataset--do-not-skip-this).

**Training crashed / my job hit its time limit.** Run the same `train.sh` command again; it resumes from the newest
complete checkpoint.

**Something else is wrong.** Check [Troubleshooting](docs/TRAINING_GUIDE.md#troubleshooting), then open an
[issue](https://github.com/VivekChandra1324/behavior-2026-dexterity/issues) with your command, your
`configs/train.env` changes and the last lines of the log.

## License

* **Code:** [Apache-2.0](LICENSE). The files in `openpi/overlay` are modified from openpi (Apache-2.0) and carry a
  notice; changes are listed in [openpi/CHANGES.md](openpi/CHANGES.md). See [NOTICE](NOTICE).
* **Model weights:** π0.5's backbone is PaliGemma, a Gemma model, so our weights are a Gemma Model Derivative:
  Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (copy in
  [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt)), including the [prohibited use policy](https://ai.google.dev/gemma/prohibited_use_policy).
* **Data:** the BEHAVIOR Challenge dataset is distributed by its authors under its own license (MIT); it is not
  redistributed here.

## Acknowledgements

Built on [openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence, the BEHAVIOR fork
[`wensi-ai/openpi`](https://github.com/wensi-ai/openpi), [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K)
and the 2026 BEHAVIOR Challenge dataset by the Stanford Vision and Learning Lab. Several recipe choices follow the
published solutions of the 2025 BEHAVIOR Challenge.

## Citation

If you use this code or the model, please cite the technical report (GitHub's "Cite this repository" button
reads [CITATION.cff](CITATION.cff)):

```bibtex
@techreport{chandra2026dexterity,
  title       = {A Measured, Reproducible Recipe for Fine-Tuning $\pi_{0.5}$ on All 100 Tasks of the 2026 {BEHAVIOR} Challenge},
  author      = {Vivek Chandra},
  institution = {Team Dexterity, 2026 BEHAVIOR Challenge},
  year        = {2026},
  month       = nov,
  url         = {https://github.com/VivekChandra1324/behavior-2026-dexterity/blob/main/report/report.pdf}
}
```

Contact: chandravivek.1324@gmail.com, or open an
[issue](https://github.com/VivekChandra1324/behavior-2026-dexterity/issues).
