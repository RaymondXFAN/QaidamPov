# QaidamPov

**Spatial leakage and label separability drive reported accuracy in proxy-label bare-ground
mapping: a spatially blind baseline outperforms a fine-tuned geospatial foundation model.**

Code, data-reconstruction pipeline, experiment suite and figure pipeline for the manuscript
*"Spatial leakage and label separability drive reported accuracy in proxy-label bare-ground
mapping"* (X. Pang, X. Fan, J. Li, L. Tang, Y. Zhu, L. Zhao), submitted to the *Arabian Journal
for Science and Engineering*.

Everything is rebuilt from **free, public** data — Sentinel-2 L2A through the AWS Earth Search
STAC API, and ESA WorldCover for the labels — so the benchmark can be regenerated from scratch
without credentials, and every number in the paper traces to a script in this repository.

---

## Contents

1. [What the study shows](#1-what-the-study-shows)
2. [Repository structure](#2-repository-structure)
3. [Requirements](#3-requirements)
4. [Installation](#4-installation)
5. [Path configuration](#5-path-configuration)
6. [Data](#6-data)
7. [Preflight — the five-minute check](#7-preflight--the-five-minute-check)
8. [Reproducing the experiments](#8-reproducing-the-experiments)
9. [Reproducing the figures](#9-reproducing-the-figures)
10. [Where each number comes from](#10-where-each-number-comes-from)
11. [Verification and audit](#11-verification-and-audit)
12. [Troubleshooting](#12-troubleshooting)
13. [Housekeeping](#13-housekeeping)
14. [Scope, licence, citation](#14-scope-licence-citation)
15. [Author contributions](#15-author-contributions)
16. [Acknowledgements](#16-acknowledgements)
17. [Use of AI assistance](#17-use-of-ai-assistance)
18. [Version history](#18-version-history)

---

## 1. What the study shows

Basin-scale salinization maps are usually validated on randomly split image patches. That
practice confounds three things: **how separable the proxy label is**, **how much of the score
comes from spatial leakage**, and **how much from the model**. The paper separates them on one
reproducible benchmark and reports the decomposition for five model families.

| Quantity | Value |
|---|---|
| Benchmark | 400 patches (128 × 128 px, 10 m), 18 MGRS tiles, 6 bands, Qaidam Basin |
| Proxy label | WorldCover class 60 (bare / sparse vegetation), 62 % prevalence |
| Constant classifier (floor) | IoU **0.625** |
| One band, one threshold (B04) | IoU **0.821** |
| Six-band linear model | IoU **0.890** |
| Spatially blind Random Forest | IoU **0.9267** patch-level / **0.8686** tile-level — best in the study |
| Fine-tuned Prithvi-EO-1.0 | IoU 0.8987 patch-level / 0.8205 tile-level |
| U-Net protocol gap (patch → tile) | **11.6 points** = 4.9 (duplicated patches) + 6.7 (same-tile neighbourhood) |
| Placebo-corrected duplication effect (U-Net) | **+1.71 pp** [0.75, 2.67], 8/8 seeds, p = 0.0078 |
| Family gradient of the duplication effect | 1.71 / 2.06 / 2.97 / 4.40 / 5.19 pp (U-Net, CNN, Prithvi, XGB, RF) |
| Matched arm C′ (splitting the 6.71 pp) | 6.54 pp spatial source vs 0.17 pp for the 42 extra patches |
| Multi-task gain (two labels, 8 seeds) | does not replicate; no cell survives α = 0.0125 |

Two protocols are reported side by side, because the difference between them *is* the finding:

| Protocol | Train / val / test | Test pixels | What it measures |
|---|---|---|---|
| `patch` | 280 / 60 / 60 (random over patches) | 983,040 | the conventional, leaky protocol |
| `tile` | 274 / 60 / 66 (tiles disjoint) | 1,081,344 | leakage-free protocol |

---

## 2. Repository structure

```
QaidamPov/
├── README.md                    this document (setup, data, reproduction, FAQ)
├── requirements.txt             pip dependencies
├── environment.yml              conda environment
├── CITATION.cff                 citation metadata
├── LICENSE                      MIT
├── supp/                        experiment suite
│   ├── common.py                models, data loading, metrics, statistics
│   ├── paired_stats.py          paired t / sign-flip permutation / bootstrap
│   ├── exp_a_multiseed_lambda.py    EXP-A  multi-seed × λ grid
│   ├── exp_b_export_raw_metrics.py  EXP-B  raw confusion matrices
│   ├── exp_c_unet_baseline.py       EXP-C  U-Net single / dual
│   ├── exp_d_spatial_split.py       EXP-D  tile-level split (audit / split / train)
│   ├── exp_e_diagnostic.py          EXP-E  difficulty-stratified diagnostic
│   ├── exp_f_classical_baselines.py EXP-F  Random Forest, XGBoost
│   ├── exp_g_prithvi_rerun.py       EXP-G  Prithvi-EO-1.0 + LoRA
│   ├── exp_h_paired_pixel_tests.py  EXP-H  paired pixel-level tests
│   ├── exp_i_change_head_loss.py    EXP-I  three change-head losses (9 runs)
│   ├── exp_j_split_report.py        EXP-J  split composition report
│   ├── exp_k_label_purity.py        EXP-K  separability ladder
│   ├── exp_m_clean_aux.py           EXP-M  geometry-based auxiliary label
│   ├── exp_n_paired_stats.py        EXP-N  paired statistics export
│   ├── exp_p_common_test.py         EXP-P  common evaluation set assembly
│   ├── exp_q_common_eval.py         EXP-Q  per-model evaluation on the common set
│   ├── exp_r_did.py                 EXP-R  placebo / difference-in-differences
│   ├── exp_t_leaveout.py            EXP-T  U-Net leave-out, disjoint seeds
│   ├── exp_u_ablation_all.py        EXP-U  controlled ablation, five families
│   ├── exp_v_matched_arm.py         EXP-V  sample-size-matched arm C′
│   ├── exp_x_table1_8seed.py        EXP-X  eight-seed top-up for Table I
│   ├── review_patch_tables.py       assembles manuscript tables from run JSON
│   ├── audit_paper_numbers.py       results vs manuscript, exits non-zero on mismatch
│   ├── selftest_p1_extra.py         26 data-free checks
│   ├── selftest_p2.py               18 data-free checks
│   └── run_*.sh                     batch drivers (gates, logs, idempotent)
├── rebuild/                     data reconstruction
│   ├── rb_common.py             STAC / WorldCover access, tiling helpers
│   ├── rebuild_dataset.py       builds data/processed_dual/*.npy
│   ├── selftest_rebuild.py      shape / dtype / prevalence / group checks
│   └── run_rebuild.sh           driver
├── figures/                     manuscript figures
│   ├── morandi_style.py, seacoral_style.py   vendored plotting styles
│   └── fig1_design_audit.py … fig6_aux_indices.py
└── scripts/
    ├── check_env.sh             environment, path, GPU and data sanity
    └── run_all.sh               gates + all stages, `status` and `summary`
```

Outputs land in `results/supplementary/<stage>/` as JSON plus a Markdown table; figures land in
`figures/_out/` as vector PDF and 600 dpi PNG. Nothing under `results/` is committed.

---

## 3. Requirements

| Item | Requirement |
|---|---|
| OS | Linux (tested: Ubuntu 20.04/22.04, AutoDL images) or Windows 10/11 |
| GPU | ≥ 12 GB VRAM for the deep models (tested on a single RTX 4090); CPU is enough for RF/XGB and all self-tests |
| Disk | ~5 GB (code + tensors + results); raw Sentinel-2 is streamed, never stored |
| Python | 3.10 (3.11 fine; avoid 3.12 for `rasterio` / `torch` wheel availability) |
| Network | once, to fetch Sentinel-2/WorldCover (rebuild) or the archived tensors (download), plus the Prithvi weights |
| Time | minutes for the pixel-wise baselines and the audit; hours for the eight-seed deep-model grid |

**Vocabulary, briefly.** `conda` manages isolated environments; `pip` installs Python packages;
a *terminal* / *command prompt* is the window where you type commands; `venv` is Python's
lighter alternative to `conda` — you need one of them, not both.

---

## 4. Installation

### 4.1 Linux / AutoDL (recommended for the full run)

Run in an SSH terminal, or the JupyterLab *Terminal* tab.

```bash
# 1) work on the data disk, not the system disk
cd /root/autodl-tmp

# 2) unpack the release (or git clone the repository)
tar -xzf QaidamPov_v1.0.0_*.tar.gz
cd QaidamPov

# 3) isolated environment
conda create -n qaidam python=3.10 -y
conda activate qaidam

# 4) PyTorch first — the CUDA build must match the driver (cu124 is the safe default)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 5) everything else
pip install -r requirements.txt
```

**Expected:** `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
prints e.g. `2.4.1+cu124 True`.

> AutoDL images ship a working PyTorch. If `import torch` already succeeds *before* step 4, skip
> step 4 — reinstalling torch on a pre-built image is the most common way to break it.

With conda instead of pip for the geospatial stack:

```bash
conda env create -f environment.yml && conda activate qaidam
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 4.2 Windows workstation

**Where:** *Anaconda Prompt* (Start menu → Anaconda3 → Anaconda Prompt). Not `cmd`, not
PowerShell, unless you have run `conda init`.

```bat
cd D:\work
tar -xzf QaidamPov_v1.0.0_*.tar.gz
cd QaidamPov
conda create -n qaidam python=3.10 -y
conda activate qaidam
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python supp\selftest_p2.py
```

* Use `python supp\exp_x.py` in `cmd` and `python supp/exp_x.py` in PowerShell / Git Bash; do not
  mix styles inside one command.
* Long runs: open a second Anaconda Prompt, activate, `cd` to the project, then
  `python -u supp\exp_u_ablation_all.py --family unet > logs\u.log 2>&1` and watch the log in an
  editor.
* If `pip install rasterio` fails (rebuild route only):
  `conda install -c conda-forge rasterio pystac-client shapely pyproj -y`.

**PyCharm instead of a terminal.** *File → Open* the **folder** `QaidamPov` (do not use *New
Project* — the code already exists), then *Settings → Project → Python Interpreter → Add →
Conda Environment → Existing → `qaidam`*. To run a script: right-click it → *Modify Run
Configuration* → set **Working directory** to the repository root and paste the flags into
**Parameters**. The working directory matters: the scripts import `common.py` from `supp/`.

---

## 5. Path configuration

Four variables, each optional, each overridable by a CLI flag on the script in question:

| Variable | Meaning | Default |
|---|---|---|
| `QAIDAM_ROOT` | repository root | two levels above `supp/` |
| `QAIDAM_DATA` | folder holding the `.npy` tensors | `$QAIDAM_ROOT/data/processed_dual` |
| `QAIDAM_RESULTS` | output folder | `$QAIDAM_ROOT/results/supplementary` |
| `PRITHVI_DIR` | folder holding `Prithvi_100M.pt` | `$QAIDAM_ROOT/models/prithvi-100M` |

```bash
export QAIDAM_ROOT=/root/autodl-tmp/QaidamPov
export QAIDAM_DATA=$QAIDAM_ROOT/data/processed_dual
export QAIDAM_RESULTS=$QAIDAM_ROOT/results/supplementary
export PRITHVI_DIR=$QAIDAM_ROOT/models/prithvi-100M
```

If you leave the tree where you unpacked it and put the tensors in `data/processed_dual`, **skip
this section** — the defaults are already right. `bash scripts/check_env.sh` prints the resolved
values; run it after any change.

---

## 6. Data

### 6.1 Sources

| Layer | Source | Access | Licence |
|---|---|---|---|
| Imagery | Sentinel-2 L2A surface reflectance | AWS Earth Search STAC `https://earth-search.aws.element84.com/v1`, collection `sentinel-2-l2a`, bands read as COGs via `/vsicurl` | Copernicus, free and open |
| Labels | ESA WorldCover v100 (2020), v200 (2021) | `https://esa-worldcover.s3.eu-central-1.amazonaws.com`, `/v100/2020/map/`, `/v200/2021/map/` | CC BY 4.0 |
| Cloud mask | Sentinel-2 scene classification (Sen2Cor) | inside the L2A product | Copernicus |

WorldCover tile names come from the **lower-left corner** of a 3° cell (e.g. `N36E093` covers
36–39° N, 93–96° E); `rebuild/rb_common.py` derives them from the MGRS tile, so you never type
them by hand.

### 6.2 Scene selection

One scene per MGRS tile: the lowest-cloud acquisition inside the 2020 growing season, subject to
a 15 % scene-level cloud-cover ceiling. The 18 tiles (Table A1 of the manuscript):

| Tile | Scene | Zone | Date |
|---|---|---|---|
| 45SYA | S2A_45SYA_20200929_1_L2A | 45N | 2020-09-29 |
| 45SYD | S2B_45SYD_20200825_1_L2A | 45N | 2020-08-25 |
| 46SBE | S2A_46SBE_20200929_1_L2A | 46N | 2020-09-29 |
| 46SBH | S2B_46SBH_20200825_1_L2A | 46N | 2020-08-25 |
| 46SCH | S2B_46SCH_20200825_1_L2A | 46N | 2020-08-25 |
| 46SDE | S2B_46SDE_20200819_1_L2A | 46N | 2020-08-19 |
| 46SDH | S2B_46SDH_20200901_1_L2A | 46N | 2020-09-01 |
| 46SEH | S2A_46SEH_20200725_1_L2A | 46N | 2020-07-25 |
| 46SFF | S2A_46SFF_20200725_1_L2A | 46N | 2020-07-25 |
| 46SFH | S2A_46SFH_20200725_1_L2A | 46N | 2020-07-25 |
| 46SGF | S2A_46SGF_20200930_1_L2A | 46N | 2020-09-30 |
| 46SGH | S2B_46SGH_20200915_1_L2A | 46N | 2020-09-15 |
| 47SKB | S2B_47SKB_20200925_1_L2A | 47N | 2020-09-25 |
| 47SLV | S2A_47SLV_20200917_1_L2A | 47N | 2020-09-17 |
| 47SMB | S2B_47SMB_20200915_1_L2A | 47N | 2020-09-15 |
| 47SMV | S2A_47SMV_20200917_1_L2A | 47N | 2020-09-17 |
| 47SNB | S2B_47SNB_20200922_1_L2A | 47N | 2020-09-22 |
| 47SNV | S2A_47SNV_20200917_1_L2A | 47N | 2020-09-17 |

### 6.3 Getting the tensors

**Route A — archived tensors (fast, recommended).**

```bash
mkdir -p data/processed_dual
tar -xzf QaidamSalineBench_data_v1.0.tar.gz -C data/processed_dual
python rebuild/selftest_rebuild.py --verify-only --data-dir data/processed_dual
```

Expected: shapes `(280,6,128,128)` / `(60,…)` / `(60,…)`, `float32`, class-60 prevalence
0.62 ± 0.005, and `patch_tiles.npy` with 400 integer group ids over 18 unique tiles.

**Route B — rebuild from public sources (slow, fully auditable).**

```bash
cd rebuild && bash run_rebuild.sh
```

Only the needed windows are streamed, so nothing large is cached. The pipeline writes
`data/processed_dual/`, `data_card.json`, and a per-patch provenance table (tile, scene,
row/col offset). Runtime is dominated by network I/O — tens of minutes to a few hours.

### 6.4 File schema

| File | Shape | dtype | Meaning |
|---|---|---|---|
| `{split}_x.npy` | (N, 6, 128, 128) | float32 | reflectance × 10⁴ |
| `{split}_y_static.npy` | (N, 128, 128) | int64 | binary saline proxy (0/1) |
| `{split}_y_change.npy` | (N, 128, 128) | int64 | four-class stability label (0–3) |
| `patch_tiles.npy` | (400,) | int64 | MGRS tile id per patch → group id for the tile-level split |

**Band order** (identical for every model; no index stack is given to the deep models):

| index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| band | B02 blue | B03 green | B04 red | B08 NIR | B11 SWIR1 | B12 SWIR2 |

**Geometry.** 128 × 128 px at 10 m = 1280 m footprint, stride 64 (adjacent patches overlap 50 %);
the 20 m SWIR bands are resampled to the 10 m grid.

**Labels.** Static: WorldCover class 60 (bare / sparse vegetation) binarised per pixel — a proxy
for saline ground, **not** a salinity measurement, prevalence 62 %. Stability: the cross-tab of
the 2020 v100 and 2021 v200 class-60 masks into stable non-saline / stable saline / expansion /
shrinkage. The 3.1 % apparent expansion is dominated by the v100 → v200 product difference, which
is why the four-class head is reported as a disclosure, not as a change-detection product.

### 6.5 Derived datasets used by the ablation

The controlled ablation does not use the static tensors: it uses a geometry-based auxiliary
label, which cannot inherit the WorldCover version difference. Build both folders once:

```bash
# four-class geometric label: fringe / shoulder / core / non-saline
python supp/exp_m_clean_aux.py --src-dir data/processed_dual --dst-dir data/data_geoaux

# tile-level counterpart, split by patch_tiles.npy
python supp/exp_d_spatial_split.py --mode split --data-dir data/data_geoaux \
    --groups data/processed_dual/patch_tiles.npy --out-dir data --tag data_grouped_geoaux
```

| Folder | Contents | Used by |
|---|---|---|
| `data/data_geoaux` | patch-level tensors, static label unchanged, change label replaced by the geometric four-class label | `exp_u`, `exp_v`, `exp_t` |
| `data/data_grouped_geoaux` | the same, re-split by tile (274/60/66) | `exp_u`, `exp_v`, `exp_t` |

`exp_u`, `exp_v` and `exp_t` look for these under `$QAIDAM_ROOT/data/` first, then under
`results/supplementary/`; override with `--patch-dir` / `--eval-dir`.

### 6.6 Prithvi weights

Only the foundation-model arms need them (`exp_g`, `exp_u --family prithvi`,
`exp_v --family prithvi`, `exp_x --what prithvi`).

```bash
export HF_ENDPOINT=https://hf-mirror.com     # must be set before python starts
pip install "huggingface_hub[cli]"
huggingface-cli download ibm-nasa-geospatial/Prithvi-EO-1.0-100M --local-dir models/prithvi-100M
ls models/prithvi-100M                        # -> Prithvi_100M.pt
```

Offline alternative: copy `Prithvi_100M.pt` over and point `--prithvi-dir` (or `PRITHVI_DIR`) at
its folder. Accepted names: `Prithvi_100M.pt`, `Prithvi_100M.pth`, `prithvi_100M.pt`,
`Prithvi_EO_1.0_100M.pt`.

If no checkpoint is found the code **does not crash**: it warns and falls back to a random `timm`
initialisation. Those numbers are not foundation-model results.

### 6.7 Data integrity checks

```bash
python rebuild/selftest_rebuild.py --verify-only      # shapes, dtypes, prevalence, groups
python supp/exp_j_split_report.py                     # tile composition of both splits
python supp/exp_k_label_purity.py --data-dir data/processed_dual --out-dir results/label_purity
```

The third recomputes the separability ladder (Fisher ratios, linear AUC, single-band thresholds)
that bounds every score in the paper — the cheapest check that the labels you rebuilt are the
labels the paper used.

### 6.8 Known limitations of the data

* **Proxy, not measurement.** Class 60 conflates salinity with dry bare ground; there is no
  conductivity data anywhere in this study, so positive predictive value is not estimable.
* **One season, one basin.** A single growing season (July–September 2020) in one endorheic basin;
  the 3° cells also cover marginal desert and alluvial-fan surfaces, where most of the non-saline
  class comes from.
* **Version drift.** v100 and v200 disagree on class 60 in a small but non-trivial fraction of
  pixels; any change product built from them inherits that.

---

## 7. Preflight — the five-minute check

Run in order; each gate fails loudly rather than silently.

```bash
bash scripts/check_env.sh                  # python, packages, paths, GPU, data
python supp/selftest_p1_extra.py           # expect: PASSED 26 | FAILED 0
python supp/selftest_p2.py                 # expect: PASSED 18 | FAILED 0
bash supp/run_supplementary.sh gate        # expect: "gate passed — data loads, model trains"
```

Gate 3 is the important one: it trains one configuration for two epochs on **your** tensors and
asserts that a per-run JSON and a Markdown table were written. If it passes, the expensive runs
will work.

---

## 8. Reproducing the experiments

Every stage is idempotent (a run whose output exists is skipped), writes to
`results/supplementary/<stage>/`, and logs to `supp/logs/`. Drivers accept `status` for a
non-blocking progress check.

### 8.1 Stage table

| # | Stage | Command | Writes | Needed by |
|---|---|---|---|---|
| 1 | Protocol grid | `bash supp/run_supplementary.sh expA` | `expA_multiseed_lambda/` | Tables I, V |
| 2 | Raw metrics | `bash supp/run_supplementary.sh expB` | `expB_raw_metrics/raw_metrics_all.json` | Table VI |
| 3 | U-Net baseline | `bash supp/run_supplementary.sh expC` | `expC_unet/runs/*.json` | Table I |
| 4 | Tile-level split | `bash supp/run_supplementary.sh expD split` | `expD_spatial/grouped_split.json` | Table II |
| 5 | Tile-level models | `bash supp/run_supplementary.sh expD train` | `expD_spatial/grouped_train_results.json` | Table II |
| 6 | Classical baselines | `python supp/exp_f_classical_baselines.py` | `expF_classical/classical_results.json` | Tables I–II |
| 7 | Prithvi + LoRA | `python supp/exp_g_prithvi_rerun.py --prithvi-dir models/prithvi-100M` | `expG_prithvi/prithvi_results.json` | Tables I–II, VI |
| 8 | Eight-seed top-up | `python supp/exp_x_table1_8seed.py --what both` | patches stages 3 and 7 | Tables I–II |
| 9 | Common evaluation set | `bash supp/run_common_test.sh` | `common_test/common_index.json` + masks | stages 10–14 |
| 10 | Placebo / DiD | `python supp/exp_r_did.py` | `expR_did/did.json` | Table IV |
| 11 | Ablation, five families | `bash supp/run_ablation_all.sh` | `expU_ablation/<family>/…` | Table III, Fig. 5 |
| 12 | Matched arm C′ | `bash supp/run_expV_W.sh matched` | `expV_matched/matched_summary.json` | Table IV, Fig. 4 |
| 13 | Replication | `bash supp/run_expV_W.sh replicate` | `expW_replicate/` | Table IV, Fig. 5 |
| 14 | Multi-task cells | `bash supp/run_p2.sh` | `expM_clean_aux/`, `expI_change_head/` | Table V, Fig. 6 |
| 15 | Audit | `python supp/audit_paper_numbers.py --root results/supplementary` | console verdict | — |

Indicative cost on one 24 GB GPU: stage 6 and 15 minutes; stages 1–5, 7, 8, 10–14 hours each.
Run the whole sequence detached — it executes the gates first and aborts on the first failure:

```bash
nohup bash scripts/run_all.sh > logs/boot.log 2>&1 &
bash scripts/run_all.sh status      # non-blocking
bash scripts/run_all.sh summary     # tables + audit
```

Resume from a stage with `bash scripts/run_all.sh from exp_u`; re-run finished stages with
`FORCE=1`.

### 8.2 Table by table

**Table I — static classification, patch-level split (280/60/60; 983,040 test pixels)**

```bash
bash supp/run_supplementary.sh expA
bash supp/run_supplementary.sh expC
python supp/exp_f_classical_baselines.py
python supp/exp_g_prithvi_rerun.py --prithvi-dir models/prithvi-100M
python supp/exp_x_table1_8seed.py --what both
python supp/review_patch_tables.py --inventory     # then build from the eight-seed runs
```

Check: `RF_raw` 0.9267 is the maximum; `Prithvi` at 0.8987 is the lowest of the six deep
configurations, and the two U-Nets are the strongest (0.9101 dual, 0.9104 single); every deep cell
is mean ± sd over eight seeds.

**Table II — same models, tile-level split (274/60/66; 1,081,344 test pixels)**

```bash
bash supp/run_supplementary.sh expD split
bash supp/run_supplementary.sh expD train
python supp/exp_f_classical_baselines.py --data-dir results/supplementary/expD_spatial/data_grouped
```

Check: `RF_idx` 0.8686 (best), `Prithvi (dual)` 0.8205 (top of the deep models), U-Net dual
0.8070, Δ column reproducing the 11.5-point U-Net difference.

**Table III — controlled ablation on the common evaluation set E**

```bash
bash supp/run_common_test.sh
bash supp/run_ablation_all.sh
python supp/exp_u_ablation_all.py --family all --compare   # or one family at a time
```

Check: arms A/B/C with A−B, B−C, DiD and share: 1.71 / 2.06 / 2.97 / 4.40 / 5.19 pp, 8/8 positive,
p = 0.0078.

**Table IV — placebo, DiD, matched arm, pooled estimate**

```bash
python supp/exp_r_did.py
bash supp/run_ablation_all.sh
bash supp/run_expV_W.sh matched
bash supp/run_expV_W.sh replicate
python supp/exp_t_leaveout.py          # optional U-Net leave-out -> pooled row
bash supp/run_expV_W.sh compare
```

Check: Δseen +5.40, Δunseen +3.68, DiD +1.71; C′ gives 6.54 vs 0.17; pooled 1.30 [0.69, 1.91].

**Table V — multi-task gains, four cells**

```bash
bash supp/run_p2.sh
```

Check: no cell survives the Bonferroni threshold α = 0.0125; the largest point estimate is the
CNN with the clean geometric label, +0.0087 [−0.0010, +0.0185]; the U-Net with the product label
reaches p = 0.044, still above threshold.

**Table VI — per-class precision / recall / F1**

```bash
bash supp/run_supplementary.sh expB
python supp/exp_i_change_head_loss.py --configs ce,focal_g2,focal_g2_bal
python supp/exp_g_prithvi_rerun.py --prithvi-dir models/prithvi-100M
```

Check: each block pools its runs by summing 4 × 4 confusion matrices, so support is a multiple of
983,040 px; macro-F1 0.525 (12 runs), 0.522 (9 runs), 0.571 (Prithvi, 8 runs).

### 8.3 What “reproduced” means here

| Tolerance | Cause |
|---|---|
| ±0.001 in IoU | rounding (JSON 4 decimals, manuscript 3) |
| ±0.2 pp between re-executions of one seed | CUDA non-determinism outside `cudnn.deterministic` |
| ±0.5 pp on an eight-seed mean | one 3.9-point excursion diluted over eight seeds |
| larger | different seed set, different data version, re-used output folder, or Prithvi without its checkpoint |

Seeds: eight per deep configuration (`42, 123, 2024, 7, 13, 99, 777, 2025`); replication uses the
disjoint set `1001–1008`. Pixel-wise baselines are deterministic given a fixed training-pixel
sample, so their replicates re-draw the sample, not the initialisation, and their intervals are
not comparable in width with those of the deep models.

---

## 9. Reproducing the figures

```bash
cd figures
python fig1_design_audit.py        # Fig. 1  sampling design + leakage audit
python fig2_separability_rank.py   # Fig. 2  separability ladder
python fig3_protocol_gap.py        # Fig. 3  decomposition of the protocol gap
python fig4_matched_arm.py         # Fig. 4  arm C′
python fig5_family_gradient.py     # Fig. 5  family gradient
python fig6_aux_indices.py         # Fig. 6  auxiliary head + index reversal
ls _out                            # vector PDF + 600 dpi PNG per figure
```

Each script also runs a programmatic check and prints `[check] FigN: … texts, … overlaps`; zero
overlaps means no clipping or label collision. The values drawn are the frozen snapshot reported
in the manuscript — §10 says where each comes from. If you change the data or the seeds, re-render
from the JSON instead of editing numbers by hand.

---

## 10. Where each number comes from

| Quantity | Value | File |
|---|---|---|
| Patches / tiles / bands | 400 / 18 / 6 | `data/processed_dual/data_card.json` |
| Test pixels, patch / tile split | 983,040 / 1,081,344 | `expB_raw_metrics/raw_metrics_all.json`, `expD_spatial/grouped_split.json` |
| Class-60 prevalence | 0.625 | `expB_raw_metrics/test_distribution.json` |
| Tiles straddling the patch split | 18 / 18 | `expJ_split/split_composition.json` |
| Evaluation set E | 66 = 48 `E_seen` + 18 `E_unseen` (10 early-stopping, 8 untouched) | `common_test/common_index.json` |
| Constant / one-band / linear / RF / U-Net (dual) | 0.625 / 0.821 / 0.890 / 0.9267 / 0.9101 | `label_purity/label_separability.json`, `expF_classical/`, `expC_unet/` |
| Fisher ratio (multivariate / B04 / B11 / B08) | 2.39 / 2.27 / 0.47 / 0.10 | `label_purity/label_separability.json` |
| Linear separability AUC | 0.982 | same |
| Table II best / Prithvi / U-Net dual | 0.8686 / 0.8205 / 0.8070 | `expF_classical/`, `expD_spatial/grouped_train_results.json` |
| Arms A/B/C, U-Net | 0.9231 / 0.8741 / 0.8070 | `expU_ablation/unet/` |
| DiD by family | 1.71 / 2.06 / 2.97 / 4.40 / 5.19 | `TABLE_ablation_all.md` |
| Δseen / Δunseen, U-Net | +5.40 / +3.68 | `expR_did/did.json` |
| Arm C′ split | 6.54 / 0.17 | `expV_matched/matched_summary.json` |
| Replication / pooled | +0.90 [−0.04, +1.85], 6/8 / +1.30 [0.69, 1.91] | `expT_leaveout/leaveout.json` |
| Multi-task cells | +0.0087, −0.0000, +0.0032, +0.0201 | `expM_clean_aux/`, `expA_multiseed_lambda/` |
| Table VI macro-F1 | 0.525 / 0.522 / 0.571 | `expB_raw_metrics/`, `expI_change_head/`, `expG_prithvi/` |

---

## 11. Verification and audit

```bash
bash scripts/check_env.sh
python supp/selftest_p1_extra.py            # 26 checks
python supp/selftest_p2.py                  # 18 checks
python supp/audit_paper_numbers.py --root results/supplementary
```

`audit_paper_numbers.py` compares nine scalars, the pooled confusion-matrix block and the
Table I–IV value sets against the manuscript and exits non-zero on a mismatch, printing the
missing strings. It is the last step of the pipeline and the quickest way to tell whether a
re-run is consistent with the paper. A failure after a successful run almost always means a
different seed set or a re-used results folder.

---

## 12. Troubleshooting

**Q1. `torch.cuda.is_available()` is False.** Wheel does not match the driver. Check
`nvidia-smi` (top right: `CUDA Version`) and reinstall the matching build, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu121`. On AutoDL prefer the
pre-installed torch.

**Q2. `ModuleNotFoundError: No module named 'common'`.** Wrong working directory. `cd supp/`, or
run `python supp/exp_x.py` from the repository root; the scripts put their own folder on
`sys.path`.

**Q3. `FileNotFoundError: .../train_x.npy`.** Tensors are not where the script looks. Run
`bash scripts/check_env.sh`, then pass `--data-dir` or export `QAIDAM_DATA`.

**Q4. Prithvi download fails.** Set the mirror **before** Python starts:
`export HF_ENDPOINT=https://hf-mirror.com`. Still failing: download elsewhere, copy
`Prithvi_100M.pt`, use `--prithvi-dir`.

**Q5. `CUDA out of memory`.** `--batch-size 4` (or 2). Batch size does not enter the reported
metric but does change run-to-run spread slightly, so keep it constant across compared arms.

**Q6. Numbers differ by ~0.001.** Rounding. Half a point or more means a different seed set, a
different data version, or a re-used output folder — delete that stage's folder and re-run.

**Q7. A stage “finishes” in seconds and writes nothing.** The drivers treat a missing output file
as failure (exit −2) and print the tail of the sub-job log. Read `supp/logs/<stage>.log`; the real
error is 10–20 lines above the end.

**Q8. `rasterio` / `pystac-client` will not install.** Only needed for the rebuild route. Use
conda-forge, or skip the rebuild and use the archived tensors.

**Q9. Windows: `'python' is not recognized`.** The environment is not active. Use *Anaconda
Prompt*, `conda activate qaidam`, then `python --version`.

**Q10. Ctrl+C left a half-written JSON.** Some stages write partial output. Delete
`results/supplementary/<stage>` and re-run; the ablation stages also accept `--force`.

**Q11. Where do I look first?** `supp/logs/`, then `results/supplementary/<stage>/`, then the
audit script. Those three cover almost every failure mode.

---

## 13. Housekeeping

* **Back up before shutdown:** `tar -czf QaidamPov_results_$(date +%m%d).tar.gz results/` and keep
  it off the instance.
* **AutoDL:** *Shutdown* keeps `/root/autodl-tmp` and stops GPU billing; *Release* wipes the disk —
  copy results off before releasing.
* **Do not** reinstall torch or upgrade numpy on a machine that already reproduces the paper; both
  have broken working environments more often than they have fixed anything.

---

## 14. Scope, licence, citation

**Scope.** One basin, one sensor, one growing season, one proxy label. The separability ladder and
the leakage decomposition are properties of *this* proxy in *this* landscape; they should be
re-measured, not assumed, elsewhere. No soil-conductivity data exist in this study, so no score
here is an accuracy claim about soil salinity.

**Licence.** Code MIT (`LICENSE`); derived labels and split definitions CC BY 4.0. Sentinel-2
imagery © Copernicus; ESA WorldCover © ESA WorldCover project (CC BY 4.0); Prithvi-EO-1.0-100M
© IBM/NASA (Apache-2.0).

**Citation.** See `CITATION.cff`; please cite the article together with the archived dataset.

---

## 15. Author contributions

Roles follow the CRediT taxonomy.

| Author | Role |
|---|---|
| Xuejiao Pang | Conceptualization, validation |
| Xiaohu Fan | Software, methodology, supervision |
| Jun Li | Formal analysis |
| Li Tang | Writing – review & editing |
| Yanyan Zhu | Writing – original draft, visualization |
| Lixia Zhao | Investigation, funding acquisition |

---

## 16. Acknowledgements

The authors acknowledge the Copernicus Data Space Ecosystem for the Sentinel-2 imagery and the
ESA WorldCover project for the land-cover product used to build the proxy label. The authors would
like to express sincere gratitude to the WHCP Low-Altitude Economy Research Team and the Digital
Twin Intelligent Commerce Engineering Research Center for their valuable support throughout this
research.

---

## 17. Use of AI assistance

The authors are non-native English speakers. AI assistants were used in two limited ways, and in
both cases the authors reviewed the output and take full responsibility for it.

* **Code.** Kimi K3 was used for debugging and for tidying parts of the experiment, figure and
  reconstruction scripts in this repository. Every script was executed on the released data, and
  its outputs were checked against the archived per-seed metrics before release.
* **Language.** DeepSeek V4 was used for translation and language polishing of the manuscript and
  of this README.

All scientific content, experimental design, statistical analysis and conclusions were produced,
checked and owned by the author team.

---

## 18. Version history

### v1.1.0 — 2026-12-13 (AJSE submission release)

* Title, author list and affiliation of the companion manuscript updated to the *Arabian Journal
  for Science and Engineering* submission; `CITATION.cff` brought in line (author list, version,
  release date).
* This README gained three sections required by the journal: author contributions (CRediT),
  acknowledgements, and a statement on the use of AI assistance.
* `supp/audit_paper_numbers.py`: expected values in the audit table now match to a decimal-place
  dependent tolerance instead of an exact string, so rounded values in the manuscript (0.47 for
  the B11 Fisher ratio, 0.899 for the eight-seed Prithvi mean) pass while wrong digits still fail.
  The constant-classifier row is now scored as its own entry.
* No change to any experimental script, dataset layout or reported number.

### v1.0.0 — 2026-12-05 (submission release)

* Experiment suite covering everything reported in the paper: `exp_u` (ablation across five
  families), `exp_v` (matched arm C′), `exp_t` (disjoint-seed replication), `exp_r`
  (placebo / DiD), `exp_x` (eight-seed top-up), `exp_i` (three losses), `exp_m` / `exp_k` (clean
  auxiliary label, label purity), plus `audit_paper_numbers.py`.
* All machine-specific defaults removed: paths resolve from `QAIDAM_ROOT`, `QAIDAM_DATA`,
  `QAIDAM_RESULTS`, `PRITHVI_DIR`, each falling back to the repository layout and each
  overridable by a CLI flag. The Prithvi search list no longer contains absolute server paths.
* Figure scripts renamed to the manuscript figure numbers, made import-path agnostic, and given a
  portable output folder (`figures/_out`); both plotting-style modules vendored.
* Documentation consolidated into this single file — installation, data, reproduction,
  provenance, verification, troubleshooting.
* Internal revision artefacts (`apply_tranche*.py`, manuscript drafts, `.bak_*`, duplicated
  scratch copies) are not part of the release; the scripts they patched are already in their
  final state here.

**Known issues.** The deep pipeline is not bit-reproducible (≈ 0.2 pp between re-executions at a
fixed seed; one re-execution moved 3.9 pp), so intervals quantify seed-to-seed variation only.
`exp_g` falls back to a random `timm` initialisation when no Prithvi checkpoint is present, and
such a run must not be reported as a foundation-model result.
