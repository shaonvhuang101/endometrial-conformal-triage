# Conformal prediction and selective risk control for histology-based molecular triage of endometrial carcinoma

Code, configurations, trained multiple-instance-learning (MIL) weights, model
predictions and numerical results for the study:

> **Conformal prediction and selective risk control for histology-based molecular
> triage of endometrial carcinoma: an empirical cross-cohort evaluation.**
> (under review; this is version 2.0 of the repository, see [CHANGELOG.md](CHANGELOG.md))

Endometrial-carcinoma molecular subtype (POLE / MMRd / p53abn / NSMP) is predicted
from H&E whole-slide images with a frozen patch encoder (ResNet-50, Phikon-v2 or UNI)
and gated-attention MIL. Two distribution-free abstention tools are then evaluated:

* **split-conformal prediction sets** (APS, LAC and class-conditional "Mondrian" APS),
  which guarantee that the set contains the true class with a chosen probability on
  exchangeable data, and
* **selection with guaranteed risk** (SGR; Geifman & El-Yaniv 2017), which bounds the
  error rate among the cases that are auto-classified.

Models are developed on TCGA-UCEC (468 cases) and applied unchanged to CPTAC-UCEC
(95 cases). The same analysis is repeated for binary MSI prediction in TCGA
colorectal cancer (543 cases).

**What the study found, in short.** Conformal sets reached their coverage target on
exchangeable data but were uninformative at the 90% level; coverage did not bound the
error among single-label predictions and did not transfer reliably to CPTAC; no useful
error bound could be certified for four-class auto-classification, and a bound of
15–20% could be certified only for the binary p53abn decision. No guarantee extends
to the external cohort.

Everything here runs on **public data only**.

## Data

No whole-slide images are redistributed. All inputs are public:

| Input | Source |
|---|---|
| TCGA-UCEC diagnostic H&E WSI (development, 468 cases) | GDC — https://portal.gdc.cancer.gov/projects/TCGA-UCEC |
| TCGA-COAD / TCGA-READ H&E WSI (second task, 543 cases) | https://portal.gdc.cancer.gov/projects/TCGA-COAD · https://portal.gdc.cancer.gov/projects/TCGA-READ |
| CPTAC-UCEC DICOM WSI (external, 95 cases) | NCI Imaging Data Commons, collection `cptac_ucec` — https://portal.imaging.datacommons.cancer.gov/explore/filters/?collection_id=cptac_ucec · TCIA https://doi.org/10.7937/K9/TCIA.2018.3R3JUISW |
| Molecular labels, TCGA-UCEC | cBioPortal `ucec_tcga_pan_can_atlas_2018` — https://www.cbioportal.org/study/summary?id=ucec_tcga_pan_can_atlas_2018 |
| Molecular labels, CPTAC-UCEC | cBioPortal `ucec_cptac_2020` — https://www.cbioportal.org/study/summary?id=ucec_cptac_2020 |
| Molecular labels, TCGA colorectal | cBioPortal `coadread_tcga_pan_can_atlas_2018` — https://www.cbioportal.org/study/summary?id=coadread_tcga_pan_can_atlas_2018 |
| UNI encoder weights | https://huggingface.co/MahmoodLab/UNI (access on request) |
| Phikon-v2 encoder weights | https://huggingface.co/owkin/phikon-v2 |
| ResNet-50 (ImageNet, `IMAGENET1K_V2`) | torchvision |

The slides used are pinned by the GDC file manifests in
[`data/manifests/`](data/manifests); the case-level labels are in
[`data/labels/`](data/labels) and can be rebuilt from cBioPortal with
`src/download/build_labels*.py`.

Cohort assembly: cBioPortal lists a molecular subtype for 507 TCGA-UCEC patients; 468
of them have a diagnostic slide in the GDC and form the modelled cohort (POLE 47,
MMRd 137, p53abn 146, NSMP 138). CPTAC-UCEC: 95 patients with a slide in the IDC and
a genomic subtype (POLE 7, MMRd 25, p53abn 20, NSMP 43).

Note on pretraining data: Phikon-v2 was pretrained (self-supervised) on a corpus that
includes TCGA-UCEC and CPTAC-UCEC slides; UNI was not. CPTAC-UCEC is therefore
external to the supervised training of every model here, but not independent of the
Phikon-v2 encoder.

Patch-level feature tensors (~100 GB) are not deposited; they are outputs of the
released code applied to the public slides.

## Repository layout

```
src/download/            GDC manifests/download; cBioPortal label construction
src/preprocess/          tissue segmentation, ~20x tiling, frozen-encoder features
src/stream_*.py          streaming feature extraction (download -> tile -> encode -> delete)
src/models/mil.py        ABMIL / TransMIL aggregators with multi-task heads
src/models/conformal.py  exact APS / LAC / Mondrian conformal sets; SGR selective-risk control
src/train.py             5-fold cross-validation (3 train / 1 early-stopping / 1 held-out fold)
src/train_final.py       final models: disjoint 60/20/20 train / early-stopping / calibration
                         split of TCGA, repeated over seeds, applied unchanged to CPTAC
src/train_crc.py         second task (colorectal MSI)
src/finetune.py          backbone fine-tuning arms (frozen / last two blocks / all blocks)
src/revision_analysis.py every conformal and selective-risk analysis -> results/revision_summary.json
src/stats_ci.py          bootstrap confidence intervals and paired comparisons
src/make_tables.py       supplementary tables -> results/tables/*.csv
src/make_figures.py      Figures 1-5, 7, 8 and Supplementary Fig. S1
src/make_fig6_overlay.py Figure 6 (attention overlay; downloads four public slides)
slurm/                   SLURM batch scripts used for the reported runs
config/config.yaml       central configuration
results/                 predictions, weights, numerical results, tables and figures
legacy_v1/               scripts and outputs of the first release that were superseded
```

`results/` holds the derived data underlying the article:

| File | Content |
|---|---|
| `oof_<encoder>_<mil>.npz` | pooled out-of-fold predictions on TCGA-UCEC (per-case probabilities and labels) |
| `oof_<encoder>_abmil_cw.npz`, `metrics_*_cw.json` | class-weighting sensitivity analysis |
| `final_<encoder>_<mil>_seed<k>.npz` | final model `k`: predictions on its TCGA calibration and validation cases and on the 95 CPTAC cases, with the case lists of its split |
| `model_<encoder>_<mil>.pt` | weights of the seed-0 final model |
| `oof_crc_<encoder>_abmil.npz` | second task, out-of-fold predictions |
| `finetune_phikon2_<arm>_seed<k>.json` | fine-tuning runs, including the number of trainable backbone parameters |
| `embedding_phikon2.npz` | 2-D coordinates (PCA, t-SNE) of the slide-mean Phikon-v2 features shown in Fig. 7a,b |
| `patch_counts.json`, `patch_counts_resnet_note.json` | patches per slide by cohort and encoder |
| `revision_summary.json` | every number quoted in the article |
| `stats_summary.*`, `stats_pairwise.*` | internal confidence intervals and paired encoder comparisons |
| `tables/*.csv` | Supplementary Tables |
| `figures/` | all figures (PNG and PDF) |

## Reproducing the analysis from the released predictions

```bash
mamba env create -f environment.yml      # environment "ec-wsi"
conda activate ec-wsi
./reproduce.sh                           # CPU only, about 10 minutes
```

`reproduce.sh` runs `src/revision_analysis.py`, `src/stats_ci.py`,
`src/make_tables.py` and `src/make_figures.py`.
It needs neither the slides nor the patch features, and it writes
`results/revision_summary.json`, the statistics files and the tables with identical
content on every run.

## Re-running the whole pipeline

```bash
# 1. labels from cBioPortal
python src/download/build_labels.py            # TCGA-UCEC
python src/download/build_labels_cptac.py      # CPTAC-UCEC
python src/download/build_labels_crc.py        # TCGA-COAD/READ

# 2. slides -> patch features (streaming; one slide at a time; GPU)
python src/stream_cohort.py --encoder phikon2      # TCGA (see slurm/stream.sbatch, stream_crc.sbatch)
python src/stream_cptac.py  --encoder phikon2      # CPTAC-UCEC (IDC DICOM)

# 3. internal cross-validation
python src/train.py --encoder phikon2 --mil abmil
python src/train.py --encoder phikon2 --mil abmil --class-weighting balanced --suffix _cw   # sensitivity

# 4. final models (disjoint train / early-stopping / calibration), 20 seeds, applied to CPTAC
python src/train_final.py --encoder phikon2 --mil abmil --seeds 0-19

# 5. second task and fine-tuning check
python src/train_crc.py --encoder phikon2
python src/finetune.py --arm frozen --seed 0       # arms: frozen | top2 | all

# 6. analysis, tables, figures
./reproduce.sh
```

Encoders: `resnet50`, `phikon2`, `uni`. Aggregators: `abmil`, `transmil`. The
`slurm/*.sbatch` scripts wrap steps 2–5; the reported runs used one NVIDIA L40S GPU.

Implementation notes that matter for interpreting the results:

* The subtype loss is an unweighted cross-entropy (`--class-weighting none`, the
  default). `--class-weighting balanced` applies inverse-frequency weights that take
  effect (sum reduction) and is used only for the sensitivity analysis.
* APS scores are computed in double precision with the final cumulative probability
  set to exactly 1; the top-ranked class is always included and no randomization is
  used.
* The calibration cases of a final model are used neither for training nor for
  checkpoint selection.

## Citation

See `CITATION.cff`. Please also cite the source data (TCGA via the GDC, CPTAC-UCEC via
IDC/TCIA, cBioPortal) and the encoders (UNI, Phikon-v2) according to their terms.

## Licence

MIT, see [LICENSE](LICENSE). Third-party model weights and the public cohorts remain
under their own licences and data-use terms.
