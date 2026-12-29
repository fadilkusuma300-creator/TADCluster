# TADCluster

**Identifying Discussion Phases in Technical Question Answering Communities Using Time-Adaptive Density Clustering**

## Overview

TADCluster is an unsupervised density-based clustering framework that identifies discussion phases in longitudinal technical question answering (QA) communities using only post text and publication timestamps. It requires no manual phase annotations, software release calendars, or encoder fine-tuning.

The pipeline cleanly decouples three stages:

1. **Semantic encoding and normalization:** Maps posts into 384-dimensional vectors with frozen `sentence-transformers/all-MiniLM-L6-v2`, projects them to 50 dimensions with UMAP, and normalizes semantic distances by the calibration maximum $M$ and time gaps by the community time scale $h$ (20th percentile of pairwise gaps).
2. **Local temporal neighborhood construction:** Estimates each post's local semantic scale $s_i$ from its fourth nearest neighbor inside a contemporaneous window ($|\Delta t| \le h/4$, $d_{ij} < r$), applies the tighter endpoint scale $s_{ij} = \min(s_i, s_j)$, and shrinks the neighborhood radius exponentially with a floor margin $\delta$:
   $$H_{ij}(z) = \min\!\left\{1,\, s_{ij} + \max(\delta, y^z)\right\}, \qquad H_0(z) = \sqrt{1 - \frac{5}{9}(1 - 2^{-z})^2}.$$
   Pairwise distances are processed in 256-row blocks to keep peak memory within tens of MiB rather than materializing a dense $n \times n$ matrix.
3. **Two-pass density extraction:** Extracts dense first-pass clusters ($\deg \ge 5$, component size $\ge 5$), removes all labeled vertices and their incident edges, recomputes residual degrees, and runs a second pass ($\deg \ge 4$, component size $\ge 5$) so cross-period bridge posts drop below threshold and cohesive emerging discussions form independent clusters.

Repository: https://github.com/fadilkusuma300-creator/TADCluster

## Repository Structure

- `tadcluster.py` — Sentence encoding, calibration-split UMAP and scale fitting, global joint distance, mutual-reachability separability criteria, chunked local temporal neighborhood graph construction, two-pass extraction, alternative extraction strategies (first-pass, global threshold reduction, 4-/5-truss, cut-vertex removal), ST-DBSCAN, DBSCAN, and HDBSCAN wrappers.
- `metrics.py` — c-TF-IDF topic descriptors, document-level NPMI, temporal dispersion (TDisp), B-Cubed precision/recall/F1, event-level small-event detection and large-event over-splitting/retention metrics, paired bootstrap confidence intervals, two-sided Wilcoxon signed-rank tests, and pairwise adjacency scoring.
- `analysis.py` — SO-Probe 24-pair cross-version question inventory, time-window sweep, inflection-time table ($t^* = h \ln \delta / \ln y$), and analytical stratified boundary model (including the 4-truss crossover at $\omega = 1/65$).
- `prepare_data.py` — Data builders for D1, D2, D3, News2013 (English splits with 256-token truncation), and SO-Probe target plus contemporaneous background posts.
- `run_experiments.py` — Unified CLI for main comparisons, distance-function comparisons, matched-granularity controls, time-scale comparisons, repeated time-stratified subsampling, News2013 document- and event-level evaluation, parameter sensitivity, SO-Probe, and boundary-model analysis.
- `config.yaml` — Model, neighborhood, extraction, calibration, sensitivity, benchmark, and random-seed configuration.
- `requirements.txt` — Pinned Python dependencies.

Raw datasets and generated outputs are not tracked in this repository.

## Datasets

| Corpus | Source | Construction |
| --- | --- | --- |
| D2 | Super User, Server Fault, Ask Ubuntu dumps | 300 questions per site from 2023-04-01 to 2023-10-01 UTC (900 posts, 118-day span) |
| D1 | Stack Overflow dump | 1,698 questions (2021–2022, score ≥ 5, comments ≥ 3; Java 425, Python 425, JavaScript 424, machine-learning 424; 724-day span) |
| D3 | Stack Overflow dump | Year-stratified 19,996 questions (3,333/year for 2017–2020, 3,332/year for 2021–2022; 1,825-day span) |
| News2013 | Priberam news-clustering | English dev split: 12,233 docs / 593 events; test split: 8,726 docs / 222 events (titles and bodies truncated to 256 tokens) |
| SO-Probe | Stack Overflow dump (Dec. 2024) | 24 pairs (12 separation, 12 recurrence) built from 27 public questions plus contemporaneous tagged (`python`, `numpy`, `pandas`) background posts within ±43 days |

Public data sources:
- Stack Exchange data dump: https://archive.org/details/stackexchange
- News2013 benchmark: https://github.com/Priberam/news-clustering

Prepared CSV schemas use `id,text,timestamp,source` (UTC ISO-8601 timestamps), plus `event_label` for News2013 and `role` (`target`/`background`) for SO-Probe.

## Environment Setup

A Linux environment with Python 3.11 is recommended (tested reference hardware: Ubuntu 22.04 LTS, CUDA 12.1, Intel Xeon CPU, 128 GB RAM, NVIDIA RTX A6000 48 GB GPU).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The encoder `sentence-transformers/all-MiniLM-L6-v2` is downloaded automatically by Sentence Transformers on first use.

## Usage

### 1. Prepare Directory Layout

```text
TADCluster/
├── data/
│   ├── raw/
│   │   ├── stackexchange/
│   │   │   ├── stackoverflow.com/   # Posts.xml, Comments.xml
│   │   │   ├── superuser.com/       # Posts.xml
│   │   │   ├── serverfault.com/     # Posts.xml
│   │   │   └── askubuntu.com/       # Posts.xml
│   │   └── news-clustering/
│   ├── D1.csv
│   ├── D2.csv
│   ├── D3.csv
│   ├── news2013_train.csv
│   ├── news2013_test.csv
│   └── so_probe_posts.csv
└── results/
```

### 2. Build Datasets

```bash
python prepare_data.py d2 \
  --superuser data/raw/stackexchange/superuser.com \
  --serverfault data/raw/stackexchange/serverfault.com \
  --askubuntu data/raw/stackexchange/askubuntu.com \
  --start 2023-04-01T00:00:00Z \
  --stop 2023-10-01T00:00:00Z \
  --output data/D2.csv

python prepare_data.py d1 \
  --stackoverflow data/raw/stackexchange/stackoverflow.com \
  --output data/D1.csv

python prepare_data.py d3 \
  --stackoverflow data/raw/stackexchange/stackoverflow.com \
  --output data/D3.csv

python prepare_data.py so-probe \
  --stackoverflow data/raw/stackexchange/stackoverflow.com \
  --half-window-days 43.0 \
  --output data/so_probe_posts.csv

git clone https://github.com/Priberam/news-clustering.git data/raw/news-clustering
(cd data/raw/news-clustering && bash download_data.sh)
python prepare_data.py news2013 \
  --dev data/raw/news-clustering/dataset/dataset.dev.json \
  --test data/raw/news-clustering/dataset/dataset.test.json \
  --max-tokens 256 \
  --output-dir data
```

### 3. Run Evaluations

```bash
python run_experiments.py \
  --config config.yaml \
  --data-dir data \
  --output-dir results \
  --only all
```

Supported `--only` targets:

- `main` — System-level comparison across D2, D1, and D3 (`HDBSCAN`, `BERTopic-HDBSCAN`, `FASTopic`, `ST-DBSCAN`, `TADCluster-DBSCAN`, `TADCluster-HDBSCAN`, `TADCluster-Global-2R`, `TADCluster-Local`).
- `distance` — Temporal penalty (`step`, `gaussian`, `exponential`) and fusion (`additive`, `rss`) comparisons.
- `matched` — Matched-granularity and matched-coverage pure-semantic HDBSCAN controls (Controls A and B).
- `half-life` — Fixed 30-day vs. 20th-percentile vs. semantic-neighbor time-scale comparison.
- `repeated` — 30 paired time-stratified subsamples with 10,000-resample bootstrap CIs and two-sided Wilcoxon tests.
- `news2013` — Document-level B-Cubed and event-level detection, over-splitting, and retention comparisons across extraction strategies.
- `sensitivity` — Single-parameter perturbations of $(y, \delta)$ and contemporaneous window width on News2013.
- `so-probe` — Direct pairwise adjacency evaluation and inflection-time analysis on SO-Probe.
- `boundary` — Analytical stratified boundary model evaluation (no raw dataset required).
- `all` — Runs the full pipeline sequentially and writes JSON outputs to `results/`.

To run only the self-contained analytical boundary model:

```bash
python run_experiments.py --config config.yaml --output-dir results --only boundary
```

## Calibration Protocol

- QA corpora (D2, D1, D3) use a time-stratified 20%/80% calibration–evaluation split (seed `42`). UMAP projections, normalization factor $M$, time scale $h$, $d_0$, and reference radius $r = 1.5 d_0$ are fitted strictly on the calibration split and applied unchanged to the evaluation split.
- `TADCluster-Local` uses a single shared parameter pair across all corpora ($y = 0.05$, $\delta = 0.02$, contemporaneous window $h/4$) without per-corpus grid search.
- Global variants select $\alpha \in \{0, 0.5, 0.7, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0\}$ on the calibration split by maximizing NPMI.
- On News2013, all unsupervised scales are calibrated on the development split; event labels are used exclusively for evaluation on the test split.

## Upstream Libraries

- Sentence Transformers: https://github.com/huggingface/sentence-transformers
- UMAP: https://github.com/lmcinnes/umap
- HDBSCAN: https://github.com/scikit-learn-contrib/hdbscan
- BERTopic: https://github.com/MaartenGr/BERTopic
- FASTopic: https://github.com/bobxwu/FASTopic
- TopMost: https://github.com/bobxwu/TopMost

## Citation

If you use this codebase in academic work, please cite:

- K. Li, P. Mo, Y. Yang, Y. Lu, and Y. Wen, "Identifying Discussion Phases in Technical Question Answering Communities Using Time-Adaptive Density Clustering."

## License

No separate open-source license is currently assigned. The source code is provided with the associated manuscript for academic evaluation and research use. Please contact the corresponding author regarding reuse or redistribution.
