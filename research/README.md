# ANM — Adaptive N-gram Memory

**Version: 0.1.0 (Experimental Research Prototype)**

ANM is a CPU-native, continuously learning language modeling
system that integrates statistical language modeling with
DIGM-based dynamic memory management.

The objective is to investigate efficient online learning
under constrained memory and computational resources.

## Architecture

```text
Incoming Token Stream
          |
          v
  Online N-gram Predictor
          |
          +-- Modified Kneser-Ney Smoothing
          |
          +-- Adaptive Short-Term Cache
          |
          v
  Compact Statistical Memory
          |
          v
  DIGM CPU Memory Controller
          |
          v
  Budget-Constrained Retention
```

## Research Features

- Continuous online learning
- Adaptive context interpolation
- CPU-native DIGM integration
- Query-aware memory selection experiments
- Order-aware memory retention
- Compact integer-based memory representation
- Online Modified Kneser-Ney smoothing
- Adaptive cache interpolation
- Surprise-driven memory admission
- Confirmation-based memory updates
- Experimental associative memory recall

## Installation

Clone the two repositories into the same parent directory.

```bash
git clone https://github.com/SPrekshitha/creative-writing-prompter
git clone https://github.com/bhupalamjathin-svg/DIGM

cd creative-writing-prompter
git switch research/adaptive-ngram

git -C ../DIGM checkout "$(cat research/DIGM_COMMIT)"

python3 -m venv .venv
source .venv/bin/activate

pip install -r research/requirements.txt
```

## Datasets

```bash
mkdir -p research/data

curl -L \
https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt \
-o research/data/tinystories.txt

curl -L \
https://www.gutenberg.org/cache/epub/1228/pg1228.txt \
-o research/data/science.txt
```

## Run the Adaptive Hybrid Model

```bash
python research/fast_hybrid_benchmark.py adaptive 90000 3
```

## Run the Baselines

```bash
python research/strong_baselines.py mkn 0 3
python research/strong_baselines.py mkn_cache 0 3
```

## Run Associative Recall Experiments

```bash
python research/noise_recall.py confirmed 0.2 42 512
python research/noise_recall.py recall 0.2 42 512
```

## Preliminary Results

See [RESULTS.md](RESULTS.md) for experimental comparisons.

## Related Research

DIGM:
https://github.com/bhupalamjathin-svg/DIGM

## Research Status

Experimental prototype under active development.

Memory budgets currently constrain logical memory entries,
rather than enforcing a strict byte-level RAM limit.

Reported results are exploratory and require independent
replication, stronger baseline validation and held-out evaluation.
