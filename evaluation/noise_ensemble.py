"""Noise robustness of the final system (v2+v3+v4 ensemble + 45 s causal smoothing).

Inference only: each session is scored by its own held-out fold models. Noise is
added exactly as in evaluate.noise_robustness_test (level x dataset per-channel std
x standard Gaussian), independently to each model set's input.

Writes processed_data/noise_ensemble.json (aggregate accuracies only).
Usage:  python -m evaluation.noise_ensemble
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from evaluation import postprocess as pp
from evaluation.ensemble import to_1s_grid
from evaluation.models.bci_model import build_model

LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
SETS = {  # name: (data file, models dir, step seconds)
    'v2': ('seed_vig_5ch_processed.npz', 'saved_models_v2', 1.0),
    'v3': ('seed_vig_5ch_subjnorm.npz', 'saved_models_v3', 1.0),
    'v4': ('seed_vig_5ch_processed_win4s.npz', 'saved_models_v4', 2.0),
}
WINDOW = 45


def main(root='processed_data'):
    root = Path(root)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ref = np.load(root / SETS['v2'][0])
    labels, sids = ref['labels'], ref['subject_ids']
    subjects = np.unique(sids)
    probs = {lv: {} for lv in LEVELS}           # level -> name -> list per subject (1 s grid)
    for name, (fname, mdir, step) in SETS.items():
        d = np.load(root / fname)
        X_all, s_all = d['epochs'], d['subject_ids']
        std = X_all.std(axis=(0, 1), keepdims=True)
        for fold, s in enumerate(subjects):
            model = build_model(n_channels=5).to(device)
            model.load_state_dict(torch.load(root / mdir / f'fold_{fold + 1}_subject_{s}.pth',
                                             map_location=device, weights_only=True))
            model.eval()
            X = X_all[s_all == s]
            n_target = int((sids == s).sum())
            for lv in LEVELS:
                rng = np.random.default_rng(1000 * fold + int(lv * 100))
                Xn = X if lv == 0 else (X + lv * std * rng.standard_normal(X.shape)).astype(np.float32)
                with torch.no_grad():
                    p = pp.predict_proba(model, Xn, device)
                probs[lv].setdefault(name, []).append(to_1s_grid(p, step, n_target))
            print(f'{name} fold {fold + 1}/23 done', flush=True)
        del X_all, d

    pp.STEP_SECONDS = 1.0
    out = {'levels': list(LEVELS), 'snr_db_approx': [None, 26, 20, 14, 10, 6]}
    for label, names, window in (('final', ('v2', 'v3', 'v4'), WINDOW), ('ensemble_raw', ('v2', 'v3', 'v4'), 1),
                                 ('v2_smoothed', ('v2',), WINDOW)):
        accs, f1s = [], []
        for lv in LEVELS:
            Y, P = [], []
            for i, s in enumerate(subjects):
                p = np.mean([probs[lv][n][i] for n in names], axis=0)
                P.append(pp.causal_smooth(p, window)); Y.append(labels[sids == s])
            y, pred = np.concatenate(Y), np.concatenate(P) >= 0.5
            accs.append(round(float(accuracy_score(y, pred)), 4))
            f1s.append(round(float(f1_score(y, pred, average='macro')), 4))
        out[label] = {'acc': accs, 'f1': f1s}
        print(label, accs)
    (root / 'noise_ensemble.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
