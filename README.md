# Task Prefixes in Embedding Models: When Do They Actually Help?

Many embedding models ship with task-specific prefixes — "query:", "passage:", "Classify this:" — that supposedly guide the model toward task-appropriate representations. The intuition is straightforward: **asymmetric tasks** like retrieval, where queries and documents live in different semantic spaces, should benefit most from prefixes that signal role. Symmetric tasks like STS or clustering, where both inputs share the same space, should care less.

That hypothesis turned out to be wrong. The actual driver of prefix effectiveness is the model's **training protocol**, not the task's asymmetry level. This experiment documents how we got there.

## The Hypothesis

We categorized four NLP tasks by their input asymmetry:

| Level | Task | Reasoning |
|-------|------|-----------|
| HIGH | Retrieval | Queries and documents are fundamentally different |
| MEDIUM | Classification | Text maps to a label — mild asymmetry |
| LOW | STS | Both inputs are sentences being compared |
| LOW | Clustering | All inputs treated identically |

**Prediction:** prefix gains should track asymmetry — largest for retrieval, smallest for STS/clustering.

## Experimental Setup

### Models

| Model | Prefix Strategy | Key Detail |
|-------|----------------|------------|
| EmbeddingGemma-300M | `prompt_name` — built-in task prompts | Trained explicitly with task-specific prompts |
| multilingual-e5-large | `text_prepend` — "query:"/"passage:" prefixed to text | English prefixes, trained on English data |

### Tasks

| Task | PL-MTEB Dataset | Asymmetry | Primary Metric |
|------|----------------|-----------|----------------|
| Retrieval | SciFact-PL | HIGH | MRR, Recall@10, NDCG@10 |
| Classification | allegro-reviews | MEDIUM | Accuracy |
| STS | sickr-pl-sts | LOW | Spearman correlation |
| Clustering | 8tags-clustering | LOW | V-Measure |

### Conditions

Each task was evaluated under **correct prefix** vs **no prefix**. Retrieval additionally tested a **wrong prefix** condition (documents receive the query prefix) to probe whether any prefix signal beats no signal.

## Key Findings

### EmbeddingGemma: the hypothesis inverted

Prefix gains for EmbGemma ran in the *opposite* direction of our prediction:

| Task | Asymmetry | Improvement |
|------|-----------|-------------|
| Clustering | LOW | **+25.9%** |
| STS | LOW | **+11.1%** |
| Retrieval | HIGH | +6.0% |
| Classification | MEDIUM | +2.0% |

The symmetric, "shouldn't matter" tasks showed the largest improvements. The asymmetric task we expected to benefit most showed the least.

Even a **wrong prefix outperformed no prefix** in retrieval (MRR 0.621 vs 0.615) — suggesting that for a model trained with task prompts, *any* prefix activates a useful representation mode, regardless of correctness.

### E5-large: English prefixes on Polish data

multilingual-e5-large tells a different story. Its English prefixes ("query:", "passage:") applied to Polish text produced negligible or negative effects:

- Retrieval MRR *dropped* from 0.630 to 0.625 with prefixes
- STS improvement was +0.3% (noise-level)
- Classification: +1.8%
- Clustering: +4.5%

### The real pattern

Prefix effectiveness tracks **training protocol**, not task type:

- **EmbGemma** was trained with explicit task prompts. The model learned to use prefixes as meaningful signals — and it benefits across all tasks, even symmetric ones.
- **E5-large** was trained with English prefixes on English data. Applying those same prefixes to Polish text doesn't transfer — the model hasn't learned to leverage them cross-lingually.

## Limitations

This is a starting point, not a conclusion:

- **2 models** — we can't generalize to all embedding architectures
- **1 benchmark per task** — results may not hold across different datasets within the same task type
- **Polish only** — cross-lingual prefix behavior likely varies by language pair and model
- **No settings tuning** — default settings throughout

See `results.md` for full detailed metric tables.

## Project Structure

```
.env_example      Template for environment variables (HuggingFace token)
config.json       Configuration: models, datasets, asymmetry levels, chart settings
experiment.py     Main experiment runner — orchestrates all tasks and conditions
models.py         Model loading, unloading, and prefix-aware encoding
data_loader.py    Dataset loading for all four task types from HuggingFace
evaluation.py     Metric computation: retrieval, STS, classification, clustering
formatting.py     Generates the markdown results report from results.json
chart.py          Generates the comparison chart (grafika.png)
results.md        Full results tables with per-task breakdowns
requirements.txt  Python dependencies
```

## Getting Started

**Prerequisites:** Python 3.10+, CUDA-capable GPU recommended

```bash
pip install -r requirements.txt
cp .env_example .env
```

Enter your HuggingFace token in the `.env` file — it is required to download datasets and models from HuggingFace Hub. You can generate the token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

Run the full experiment:

```bash
python experiment.py
```

Generate the chart separately (requires `results.json` from a completed experiment run):

```bash
python chart.py
```

## Outputs

| File | Description |
|------|-------------|
| `results.json` | Raw experiment results (all metrics, all conditions) |
| `results.md` | Formatted markdown report with tables and summary |
| `chart.png` | Visual comparison chart of prefix gains across tasks |
