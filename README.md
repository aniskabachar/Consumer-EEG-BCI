# Consumer EEG BCI: Few-channel driver drowsiness detection

This project evaluates a five-channel EEG pipeline for classifying alert and drowsy driving sessions from SEED-VIG. The model combines a signal enhancement network, EEGNet-style convolutions, a bidirectional LSTM, and temporal attention. The paper's final result also averages three model variants and applies a causal 45-second moving average.

The final reported leave-one-session-out result is **83.40% accuracy**, **0.807 macro-F1**, and **0.8636 AUC** across 23 held-out sessions (18/23 sessions at or above 80% accuracy). These values are from the final ensemble in `results_ensemble.txt` and `paper/tables/main_results.tex`.

> SEED-VIG is controlled research data. This repository does not grant access to it. Apply to BCMI/SJTU, follow their license, and do not redistribute the dataset or derived dataset files.

## Requirements

- Python 3.10 or newer
- Dependencies listed in [`requirements.txt`](requirements.txt)
- A CUDA-capable GPU is optional; CPU inference and evaluation are supported. Full retraining is compute-intensive.
- A local copy of SEED-VIG is required to regenerate the processed inputs and results.

Create an environment and install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch's CUDA build may need to be installed separately for your CUDA version; see the [official PyTorch install selector](https://pytorch.org/get-started/locally/).

## Obtain SEED-VIG

1. Read the [SEED-VIG dataset page](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html).
2. Submit the [official SEED dataset application](https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form/) and complete the required license process.
3. After access is granted, place the raw `.mat` recordings under `SEED-VIG/Raw_Data/` and corresponding PERCLOS label files under `SEED-VIG/perclos_labels/`, preserving matching filenames.

The data are provided by the BCMI lab at Shanghai Jiao Tong University. The lab's license restricts use and redistribution; do not commit recordings, labels, or derived SEED-VIG data to this repository. `.gitignore` excludes dataset `.mat` files and generated processed arrays. Check `git status` before committing.

## Reproduce the main results

Commands below are run from the repository root. The tracked fold checkpoints are used so evaluation can be reproduced without retraining. You must first obtain the dataset and generate the three processed inputs. Preprocessing expects the raw recordings and PERCLOS files in the paths above.

### 1. Prepare the three input variants

```bash
# v2: 2-second windows, per-window normalization
python main.py preprocess --data_dir ./SEED-VIG --output_dir ./processed_data --norm epoch --window_seconds 2

# v3: 2-second windows, per-session normalization
python main.py preprocess --data_dir ./SEED-VIG --output_dir ./processed_data --norm subject --window_seconds 2

# v4: 4-second windows, per-window normalization
python main.py preprocess --data_dir ./SEED-VIG --output_dir ./processed_data --norm epoch --window_seconds 4
```

These commands create `processed_data/seed_vig_5ch_processed.npz`, `processed_data/seed_vig_5ch_subjnorm.npz`, and `processed_data/seed_vig_5ch_processed_win4s.npz` respectively.

### 2. Regenerate held-out fold probabilities

The repository includes 23 fold checkpoints for each variant in `processed_data/saved_models_v2/`, `saved_models_v3/`, and `saved_models_v4/`. Recompute the caches from the processed data:

```bash
python -m evaluation.postprocess --data_path ./processed_data/seed_vig_5ch_processed.npz --models_dir ./processed_data/saved_models_v2 --recompute
python -m evaluation.postprocess --data_path ./processed_data/seed_vig_5ch_subjnorm.npz --models_dir ./processed_data/saved_models_v3 --recompute
python -m evaluation.postprocess --data_path ./processed_data/seed_vig_5ch_processed_win4s.npz --models_dir ./processed_data/saved_models_v4 --recompute
```

### 3. Evaluate the final ensemble

```bash
python -m evaluation.ensemble --sets v2:1 v3:1 v4:2 --root ./processed_data --window 45
```

In the output, the `v2+v3+v4` row under `[45 s smoothing]` is the paper's final ensemble. The checked-in result is 0.8340 accuracy, 0.8070 macro-F1, and 0.8636 AUC. The output also shows raw (unsmoothed) results and the validation-selected ensemble result; those are different protocols/rows and should not be substituted for the fixed three-model result.

For the paper's minimal-CNN comparison, run:

```bash
python baseline_shallow_cnn.py --data_path ./processed_data/seed_vig_5ch_processed.npz --epochs 15
```

The paper reports 74.10% accuracy, 0.704 macro-F1, and 0.751 AUC for this baseline. The baseline script does not set a random seed, so a fresh training run may vary slightly; it also writes `baseline_roc_data.npz` in the repository root.

### Optional: retrain the fold models

To train fresh checkpoints instead of using the tracked ones, run the following for each processed variant. Training uses 23 held-out sessions, 3 validation sessions per fold, 40 epochs maximum, batch size 256, and patience 10. Save to a new directory so existing tracked checkpoints remain untouched.

```bash
python main.py train --data_path ./processed_data/seed_vig_5ch_processed.npz --save_dir ./processed_data/retrained_v2 --epochs 40 --batch_size 256 --n_val_subjects 3 --patience 10
python main.py train --data_path ./processed_data/seed_vig_5ch_subjnorm.npz --save_dir ./processed_data/retrained_v3 --epochs 40 --batch_size 256 --n_val_subjects 3 --patience 10
python main.py train --data_path ./processed_data/seed_vig_5ch_processed_win4s.npz --save_dir ./processed_data/retrained_v4 --epochs 40 --batch_size 256 --n_val_subjects 3 --patience 10
```

Retraining is stochastic and may not produce byte-identical checkpoints or identical metrics. The commands in the evaluation steps above use the published tracked checkpoints.

## Repository structure

| Path | Contents |
|---|---|
| `data_processing/` | SEED-VIG preprocessing and inspection utilities |
| `models/`, `evaluation/models/` | Model definitions used by training and evaluation |
| `training/` | Leave-one-session-out model training |
| `evaluation/` | Post-processing, ensemble evaluation, metrics, and plots |
| `deployment/`, `backend/`, `app.py` | Inference and demo/dashboard code |
| `processed_data/saved_models_v2/` through `saved_models_v4/` | Tracked fold checkpoints used for reported evaluation |
| `processed_data/*.npz` | Locally generated processed inputs; ignored by Git and not included |
| `paper/` | Paper source, tables, and figures; the compiled final PDF is not currently included |
| `results_ensemble.txt` | Recorded ensemble evaluation output |
| `SEED-VIG/` | Local, separately obtained dataset; not distributed here |

## Paper and citation

The manuscript supplied by the authors is [`paper/paper_final.docx`](paper/paper_final.docx). [`paper/neurovigi_paper_v2.tex`](paper/neurovigi_paper_v2.tex) is the editable TeX version with the same headline results. A compiled PDF is not included yet. To compile the TeX version, install the IEEEtran LaTeX class and required packages, then run from `paper/`:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error neurovigi_paper_v2.tex
pdflatex -interaction=nonstopmode -halt-on-error neurovigi_paper_v2.tex
```

**Software DOI badge placeholder:** replace this with the software DOI after creating the approved GitHub release. Do not use the paper DOI for the software badge.

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXXX)

Please cite the paper with its paper-record DOI:

> Aniska Bachar, Altamash Shaikh, and Deepthi Rapeti. “Few-Channel EEG Driver Drowsiness Detection with a Signal-Enhanced Deep Network, Causal Smoothing and Leak-Free Cross-Session Evaluation.” Manuscript, 2026. https://doi.org/10.5281/zenodo.25087045.

When using SEED-VIG, also cite its dataset paper:

> Wei-Long Zheng and Bao-Liang Lu. “A multimodal approach to estimating vigilance using EEG and forehead EOG.” *Journal of Neural Engineering*, 14(2), 026017, 2017. https://doi.org/10.1088/1741-2552/aa5a98.

## License

The code in this repository is released under the MIT License. The SEED-VIG dataset is subject to the BCMI/SJTU license and is not covered by this repository's license.
