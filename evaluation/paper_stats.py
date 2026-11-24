"""Every number and figure in paper/neurovigi_paper_v2.tex comes from this script.

Inputs (local only, not in git): processed_data/saved_models_*/fold_probs.npz,
baseline_roc_data.npz, processed_data/noise_ensemble.json.
Outputs: paper/figures/*.png and paper/paper_stats.json (aggregates only).

Usage:
  python -m evaluation.paper_stats              # metrics + figures
  python -m evaluation.paper_stats --latency    # also time inference (run with the GPU idle)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

from evaluation import postprocess as pp
from evaluation.ensemble import fold_probs, load_sets

ROOT, OUT = Path('processed_data'), Path('paper')
FIG = OUT / 'figures'
WIN = 45
SWEEP = (1, 5, 10, 15, 20, 30, 45, 60, 90, 120)
REPEAT_PERSON_FOLDS = (15, 16, 17, 18)   # sessions of persons 4 and 5 (two sessions each)
NOISE_SINGLE = {  # held-out accuracies from results_loso_v2/v3/v4.txt
    'v2': [76.46, 76.45, 76.36, 76.04, 75.27, 73.61],
    'v3': [77.33, 77.17, 76.97, 76.25, 75.27, 73.19],
    'v4': [77.92, 77.91, 77.84, 77.39, 76.58, 74.34],
}
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
C_FINAL, C_V2, C_BASE, C_V4, C_V3 = '#1b7837', '#2166ac', '#b2182b', '#5aae61', '#762a83'


def metrics(y, p, sids):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    per = [accuracy_score(y[sids == s], pred[sids == s]) for s in np.unique(sids)]
    return dict(acc=accuracy_score(y, pred), precision=tp / (tp + fp), recall=tp / (tp + fn),
                specificity=tn / (tn + fp), f1=f1_score(y, pred, average='macro'), auc=roc_auc_score(y, p),
                mean=float(np.mean(per)), std=float(np.std(per)), n80=int(np.sum(np.array(per) >= .8)),
                per=per, cm=[[int(tn), int(fp)], [int(fn), int(tp)]])


def series(sets, ref, names, window):
    """Concatenated held-out probabilities (1 s grid, session order) for a model combination."""
    labels, sids = ref['labels'], ref['subject_ids']
    pp.STEP_SECONDS = 1.0
    P = [pp.causal_smooth(fold_probs(sets, names, f, s, int((sids == s).sum())), window)
         for f, s in enumerate(np.unique(sids))]
    order = np.concatenate([np.where(sids == s)[0] for s in np.unique(sids)])
    return labels[order], np.concatenate(P), sids[order]


def latency(n=500):
    import torch
    from evaluation.models.bci_model import build_model
    res = {}
    for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
        models = [build_model(n_channels=5).to(dev).eval() for _ in range(3)]
        xs = [torch.randn(1, 5, 400, device=dev), torch.randn(1, 5, 400, device=dev),
              torch.randn(1, 5, 800, device=dev)]
        for label, idx in (('single', [0]), ('ensemble', [0, 1, 2])):
            ts = []
            with torch.no_grad():
                for i in range(n + 50):
                    if dev == 'cuda':
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for j in idx:
                        models[j](xs[j])
                    if dev == 'cuda':
                        torch.cuda.synchronize()
                    if i >= 50:
                        ts.append((time.perf_counter() - t0) * 1000)
            res[f'{dev}_{label}'] = (round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2))
    return res


def write_tables(out, M):
    """LaTeX table bodies included by paper/neurovigi_paper_v2.tex (no hand-copied numbers)."""
    T = OUT / 'tables'
    T.mkdir(exist_ok=True)
    rows = [('base', 'Minimal CNN baseline', 'raw'), ('v2_raw', 'Model v2 (2\\,s, per-window norm.)', 'raw'),
            ('v3_raw', 'Model v3 (2\\,s, per-session norm.)', 'raw'), ('v4_raw', 'Model v4 (4\\,s, per-window norm.)', 'raw'),
            ('ens_raw', 'Ensemble v2+v3+v4', 'raw'), None,
            ('v2_s', 'Model v2', f'{WIN}\\,s'), ('v3_s', 'Model v3', f'{WIN}\\,s'), ('v4_s', 'Model v4', f'{WIN}\\,s'),
            ('v2v3_s', 'Ensemble v2+v3', f'{WIN}\\,s'), ('final', '\\textbf{Ensemble v2+v3+v4 (final)}', f'{WIN}\\,s')]
    lines = []
    for r in rows:
        if r is None:
            lines.append('\\midrule'); continue
        k, name, sm = r
        d = M[k]
        cells = [f"{d['acc'] * 100:.2f}", f"{d['std'] * 100:.2f}", f"{d['precision']:.3f}", f"{d['recall']:.3f}",
                 f"{d['specificity']:.3f}", f"{d['f1']:.3f}", f"{d['auc']:.3f}", f"{d['n80']}/23"]
        if k == 'final':
            cells = [f'\\textbf{{{c}}}' for c in cells]
        lines.append(f"{name} & {sm} & " + ' & '.join(cells) + ' \\\\')
    (T / 'main_results.tex').write_text('\n'.join(lines) + '\n')

    lines = []
    for r in out['per_session']:
        auc = f"{r['auc']:.3f}" if r['auc'] is not None else '--'
        lines.append(f"{r['session']:02d} & {r['n']:,} & {r['alert']:,} / {r['drowsy']:,} & {r['raw_acc'] * 100:.1f} & "
                     f"{r['acc'] * 100:.1f} & {r['f1']:.3f} & {auc} \\\\")
    f = M['final']
    lines.append('\\midrule')
    lines.append(f"All & {sum(r['n'] for r in out['per_session']):,} & "
                 f"{sum(r['alert'] for r in out['per_session']):,} / {sum(r['drowsy'] for r in out['per_session']):,} & "
                 f"{M['v2_raw']['mean'] * 100:.1f} & {f['mean'] * 100:.1f} & {f['f1']:.3f} & {f['auc']:.3f} \\\\")
    (T / 'per_session.tex').write_text('\n'.join(lines) + '\n')

    ens = out['noise']['ensemble']
    snr = ['$\\infty$', '26', '20', '14', '10', '6']
    lines = []
    for i, g in enumerate([0, 5, 10, 20, 30, 50]):
        cells = [f"{g / 100:.2f}", snr[i]] + [f"{NOISE_SINGLE[k][i]:.2f}" for k in ('v2', 'v3', 'v4')]
        cells += [f"{ens[k]['acc'][i] * 100:.2f}" for k in ('ensemble_raw', 'v2_smoothed', 'final')] if ens else ['--'] * 3
        lines.append(' & '.join(cells) + ' \\\\')
    (T / 'noise.tex').write_text('\n'.join(lines) + '\n')

    lat = out.get('latency_ms')
    if lat:
        L = lambda k: f"{lat[k][0]:.1f} / {lat[k][1]:.1f}" if k in lat else '--'
        (T / 'latency.tex').write_text(
            f"Single model (v2, 2\\,s window) & {L('cuda_single')} & {L('cpu_single')} \\\\\n"
            f"Final ensemble (v2+v3+v4) & {L('cuda_ensemble')} & {L('cpu_ensemble')} \\\\\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latency', action='store_true')
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    sets = load_sets(['v2:1', 'v3:1', 'v4:2'], ROOT)
    ref = sets['v2'][0]
    out = {}

    # ── Held-out metrics for every configuration ──
    cfg = {'v2_raw': (('v2',), 1), 'v3_raw': (('v3',), 1), 'v4_raw': (('v4',), 1),
           'ens_raw': (('v2', 'v3', 'v4'), 1), 'v2_s': (('v2',), WIN), 'v3_s': (('v3',), WIN),
           'v4_s': (('v4',), WIN), 'v2v3_s': (('v2', 'v3'), WIN), 'final': (('v2', 'v3', 'v4'), WIN)}
    S, M = {}, {}
    for k, (names, w) in cfg.items():
        S[k] = series(sets, ref, names, w)
        M[k] = metrics(*S[k])
    y, _, sids = S['final']
    b = np.load('baseline_roc_data.npz')
    assert np.array_equal(b['y_true'], y), 'baseline order mismatch'
    S['base'] = (y, b['y_prob'], sids)
    M['base'] = metrics(*S['base'])
    out['metrics'] = {k: {m: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                          for m, v in d.items()} for k, d in M.items()}

    # ── Per-session table (final system) ──
    yf, pf, sf = S['final']
    rows = []
    for i, s in enumerate(np.unique(sf)):
        m = sf == s
        rows.append(dict(session=int(s) + 1, n=int(m.sum()), alert=int((yf[m] == 0).sum()),
                         drowsy=int((yf[m] == 1).sum()), acc=round(float(M['final']['per'][i]), 4),
                         raw_acc=round(float(M['v2_raw']['per'][i]), 4),
                         f1=round(float(f1_score(yf[m], pf[m] >= .5, average='macro')), 4),
                         auc=round(float(roc_auc_score(yf[m], pf[m])), 4) if len(set(yf[m])) == 2 else None))
    out['per_session'] = rows

    # ── Statistical tests (paired over the 23 sessions) ──
    out['wilcoxon'] = {}
    for a, c in (('final', 'base'), ('final', 'v2_raw'), ('final', 'v2_s'), ('v3_s', 'v2_s'), ('ens_raw', 'v2_raw')):
        st = wilcoxon(M[a]['per'], M[c]['per'])
        better = int(np.sum(np.array(M[a]['per']) > np.array(M[c]['per'])))
        out['wilcoxon'][f'{a}_vs_{c}'] = dict(p=float(st.pvalue), better=better)

    # ── Same-person check ──
    keep = [i for i in range(23) if i not in REPEAT_PERSON_FOLDS]
    out['repeat_person'] = dict(all=round(float(np.mean(M['final']['per'])), 4),
                                excl=round(float(np.mean(np.array(M['final']['per'])[keep])), 4))

    # ── Smoothing sweep ──
    out['sweep'] = {'window': list(SWEEP)}
    for k, names in (('final', ('v2', 'v3', 'v4')), ('v2', ('v2',))):
        acc, f1 = [], []
        for w in SWEEP:
            mm = metrics(*series(sets, ref, names, w))
            acc.append(round(float(mm['acc']), 4)); f1.append(round(float(mm['f1']), 4))
        out['sweep'][k] = dict(acc=acc, f1=f1)

    noise_path = ROOT / 'noise_ensemble.json'
    out['noise'] = dict(single=NOISE_SINGLE, ensemble=json.loads(noise_path.read_text()) if noise_path.exists() else None)
    if args.latency:
        out['latency_ms'] = latency()

    # ── Figures ──
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for k, lab, col, ls in (('final', 'Final system', C_FINAL, '-'), ('v2_raw', 'Single model (v2), raw', C_V2, '--'),
                            ('base', 'ShallowCNN baseline', C_BASE, ':')):
        fpr, tpr, _ = roc_curve(S[k][0], S[k][1])
        ax.plot(fpr, tpr, ls, color=col, lw=1.6, label=f"{lab} (AUC {M[k]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color='0.7', lw=.8)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc='lower right', fontsize=7, frameon=False)
    fig.savefig(FIG / 'fig_roc.png'); plt.close(fig)

    cm = np.array(M['final']['cm']); pct = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}\n({pct[i, j]:.1f}%)', ha='center', va='center',
                    color='white' if pct[i, j] > 60 else 'black', fontsize=9)
    ax.set_xticks([0, 1], ['Alert', 'Drowsy']); ax.set_yticks([0, 1], ['Alert', 'Drowsy'])
    ax.set(xlabel='Predicted', ylabel='True (PERCLOS)')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(FIG / 'fig_confusion.png'); plt.close(fig)

    acc_f = np.array(M['final']['per']) * 100; acc_r = np.array(M['v2_raw']['per']) * 100
    x = np.arange(1, 24)
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.bar(x, acc_f, color=[C_FINAL if a >= 80 else '#f4a582' if a >= 70 else C_BASE for a in acc_f], width=.7)
    ax.scatter(x, acc_r, marker='_', s=140, color='k', lw=1.4, zorder=3)
    ax.axhline(80, color='0.5', ls=':', lw=.8)
    ax.axhline(acc_f.mean(), color='k', ls='--', lw=.8)
    ax.text(23.5, acc_f.mean() + 1, f'mean {acc_f.mean():.1f}%', ha='left', fontsize=7)
    ax.set(xticks=x, xlabel='Held-out session', ylabel='Accuracy (%)', ylim=(50, 100), xlim=(.3, 25.8))
    ax.legend(handles=[Patch(color=C_FINAL, label='Final system, $\\geq$80%'),
                       Patch(color='#f4a582', label='70–80%'), Patch(color=C_BASE, label='<70%'),
                       Line2D([], [], color='k', marker='_', ls='', ms=10, mew=1.4, label='Single model (v2), raw')],
              fontsize=7, frameon=False, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0))
    fig.savefig(FIG / 'fig_per_session.png'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(SWEEP, np.array(out['sweep']['final']['acc']) * 100, 'o-', color=C_FINAL, ms=3, label='Ensemble (v2+v3+v4)')
    ax.plot(SWEEP, np.array(out['sweep']['v2']['acc']) * 100, 's--', color=C_V2, ms=3, label='Single model (v2)')
    ax.axvline(WIN, color='0.6', ls=':', lw=.8)
    ax.set(xlabel='Causal smoothing window (s)', ylabel='Accuracy (%)')
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    fig.savefig(FIG / 'fig_smoothing.png'); plt.close(fig)

    lv = [0, 5, 10, 20, 30, 50]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ens = out['noise']['ensemble']
    if ens:
        ax.plot(lv, np.array(ens['final']['acc']) * 100, 'o-', color=C_FINAL, ms=3, label='Final system')
    for k, col in (('v4', C_V4), ('v3', C_V3), ('v2', C_V2)):
        ax.plot(lv, NOISE_SINGLE[k], 's--', color=col, ms=3, lw=1, label=f'{k} raw')
    ax.set(xlabel='Added Gaussian noise $\\gamma$ (%)', ylabel='Accuracy (%)')
    ax.legend(fontsize=7, frameon=False, ncol=2, loc='lower left')
    fig.savefig(FIG / 'fig_noise.png'); plt.close(fig)

    # Example session: median-accuracy session of the final system
    i_med = int(np.argsort(acc_f)[len(acc_f) // 2])
    s_med = np.unique(sf)[i_med]; m = sf == s_med
    _, p_raw, _ = S['ens_raw']
    t = np.arange(m.sum()) / 60
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.fill_between(t, 0, yf[m], step='post', color=C_BASE, alpha=.13, lw=0, label='Drowsy (PERCLOS > 0.5)')
    ax.plot(t, p_raw[m], color='0.6', lw=.4, label='Ensemble, per window')
    ax.plot(t, pf[m], color=C_FINAL, lw=1.3, label=f'Ensemble, {WIN} s smoothed')
    ax.axhline(.5, color='k', ls=':', lw=.7)
    ax.set(xlabel='Time (min)', ylabel='P(drowsy)', ylim=(0, 1), xlim=(0, t[-1]))
    ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(0, 1.22))
    fig.savefig(FIG / 'fig_timeline.png'); plt.close(fig)
    out['timeline_session'] = int(s_med) + 1

    (OUT / 'paper_stats.json').write_text(json.dumps(out, indent=1, default=float))
    write_tables(out, M)
    for k in ('base', 'v2_raw', 'v3_raw', 'v4_raw', 'ens_raw', 'v2_s', 'v3_s', 'v4_s', 'v2v3_s', 'final'):
        d = M[k]
        print(f"{k:8s} acc {d['acc']:.4f} prec {d['precision']:.4f} rec {d['recall']:.4f} spec {d['specificity']:.4f} "
              f"f1 {d['f1']:.4f} auc {d['auc']:.4f} mean {d['mean']:.4f}±{d['std']:.4f} n80 {d['n80']}")
    print('wilcoxon', out['wilcoxon']); print('repeat', out['repeat_person'])
    print('sweep', out['sweep']); print('timeline session', out['timeline_session'])
    if args.latency:
        print('latency', out['latency_ms'])


if __name__ == '__main__':
    main()
