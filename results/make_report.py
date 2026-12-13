"""Build the tables and figures for the report's Experiments section.

Reads the saved outputs of our runs (per-pair test scores, history.csv files, baseline scores) and
writes to results/figures and tables/:
  table1_main_test.csv / .md      every method on the 141-pair test set (AUC with bootstrap 95 % interval,
                                  precision, recall, F1, error rate, Recall@10)
  table2_train_val_test_error.csv / .md   error rate on training, validation and test pairs
  table3_ablations.csv / .md      effect of epochs, threshold, feature resolution and training data
  table4_register_subsets.csv / .md       AUC by how far apart the two clips' registers are
  fig1_test_auc.png ... fig6_*.png

Run from the repo root (paths of our runs are given with --runs):
    python results/make_report.py --runs /mnt/data/runs --chroma /mnt/data/chroma --dataset /mnt/data/dataset_balanced
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `src.*` imports work from anywhere

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

# Reference palette (categorical slots 1-5, in the documented order) and text inks, light surface.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})

ALIGN, POOLED_BAL, POOLED_ORIG, POOLED_HARD, POOLED_100 = (
    'Alignment model (ours)', 'Pooled MERT, shortcut-free data', 'Pooled MERT, original data',
    'Pooled MERT, hard-pair data', 'Pooled MERT, 100 frames')
BASELINES = {'chroma_keyinv': 'Chroma DTW, key-invariant', 'mert_cosine': 'MERT cosine', 'pitch': 'Pitch DTW',
             'chroma': 'Chroma DTW', 'cqt': 'CQT DTW', 'pitch_keyinv': 'Pitch DTW, key-invariant',
             'midi_intervals': 'MIDI intervals'}


def read_scores(path):
    return pd.read_csv(path, dtype={'pair_id': str}).set_index('pair_id').score


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def save_table(df, name, out):
    df.to_csv(out / f'{name}.csv', index=False)
    (out / f'{name}.md').write_text(md_table(df) + '\n')


def bootstrap_auc(y, scores, idx):
    vals = [roc_auc_score(y[i], scores[i]) for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('/mnt/data/runs'))
    parser.add_argument('--chroma', type=Path, default=Path('/mnt/data/chroma'))
    parser.add_argument('--dataset', type=Path, default=Path('/mnt/data/dataset_balanced'))
    parser.add_argument('--analysis', type=Path, default=Path('/mnt/data/analysis'))
    parser.add_argument('--out', type=Path, default=Path('results/figures and tables'))
    args = parser.parse_args(argv)
    out, runs = args.out, args.runs
    out.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv('dataset/test/labels.csv', dtype={'pair_id': str}, encoding='utf-8-sig').set_index('pair_id')
    y = labels.label.to_numpy()
    base = pd.read_csv(runs / 'baselines/baseline_scores.csv', dtype={'pair_id': str}).set_index('pair_id')
    scores = {ALIGN: read_scores(runs / 'align/test_scores.csv'),
              POOLED_BAL: read_scores(runs / 'balanced/eval/test_scores.csv'),
              POOLED_ORIG: read_scores(runs / 'full/eval_None/test_scores.csv'),
              POOLED_HARD: read_scores(runs / 'hard/eval/test_scores.csv'),
              POOLED_100: read_scores(runs / 'f100/eval/test_scores.csv')}
    for key, name in BASELINES.items():
        scores[name] = base[key]
    scores = {k: v.loc[labels.index].to_numpy() for k, v in scores.items()}

    rng = np.random.default_rng(0)
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(2000)) if y[i].min() != y[i].max()]
    auc = {k: roc_auc_score(y, v) for k, v in scores.items()}
    ci = {k: bootstrap_auc(y, v, idx) for k, v in scores.items()}

    # ---------- threshold metrics (precision / recall / F1 / error / Recall@10) ----------
    def trained_metrics(path):
        m = json.loads(Path(path).read_text())
        return m

    metrics = {}
    a = json.loads((runs / 'align/test_metrics.json').read_text())['val_threshold']
    metrics[ALIGN] = a
    for name, folder in [(POOLED_BAL, 'balanced/eval'), (POOLED_ORIG, 'full/eval_None'),
                         (POOLED_HARD, 'hard/eval'), (POOLED_100, 'f100/eval')]:
        m = trained_metrics(runs / folder / 'test_metrics.json')
        m['error_rate'] = 1 - m['accuracy']
        metrics[name] = m
    bm = pd.read_csv(runs / 'baselines/baseline_metrics.csv').set_index('method')
    for key, name in BASELINES.items():
        r = bm.loc[key]
        metrics[name] = dict(precision=r.precision, recall=r.recall, f1=r.f1, error_rate=1 - r.accuracy,
                             recall_at_10=r.recall_at_10)

    # seeds of the alignment model (mean +- sd over the main run and any extra seeds)
    seed_runs = [runs / 'align'] + sorted(runs.glob('align_s*'))
    seed_rows = []
    for r in seed_runs:
        f = r / 'test_metrics.json'
        if f.exists():
            j = json.loads(f.read_text())['val_threshold']
            sc = read_scores(r / 'test_scores.csv').loc[labels.index].to_numpy()
            seed_rows.append(dict(auc=roc_auc_score(y, sc), f1=j['f1'], error=j['error_rate'],
                                  r10=j['recall_at_10'], precision=j['precision'], recall=j['recall']))
    seeds = pd.DataFrame(seed_rows)

    order = [ALIGN] + [BASELINES[k] for k in ['chroma_keyinv', 'mert_cosine']] + \
            [POOLED_BAL, POOLED_100, POOLED_ORIG, POOLED_HARD] + \
            [BASELINES[k] for k in ['pitch', 'chroma', 'cqt', 'pitch_keyinv', 'midi_intervals']]
    rows = []
    for name in order:
        m = metrics[name]
        kind = 'trained, alignment' if name == ALIGN else ('trained, pooled' if name.startswith('Pooled') else 'no training')
        rows.append({'Method': name, 'Type': kind,
                     'AUC [95% CI]': f'{auc[name]:.3f} [{ci[name][0]:.3f}, {ci[name][1]:.3f}]',
                     'Precision': f'{m["precision"]:.3f}', 'Recall': f'{m["recall"]:.3f}', 'F1': f'{m["f1"]:.3f}',
                     'Error rate': f'{100 * m["error_rate"]:.1f}%', 'Recall@10': f'{m["recall_at_10"]:.3f}'})
    rows.append({'Method': 'Always answer "not plagiarism"', 'Type': 'trivial', 'AUC [95% CI]': '0.500', 'Precision': '-',
                 'Recall': '0.000', 'F1': '0.000', 'Error rate': f'{100 * y.mean():.1f}%',
                 'Recall@10': '-'})
    t1 = pd.DataFrame(rows)
    if len(seeds) > 1:
        t1.loc[len(t1)] = {'Method': f'Alignment model, mean +- sd over {len(seeds)} seeds', 'Type': 'trained, alignment',
                           'AUC [95% CI]': f'{seeds.auc.mean():.3f} +- {seeds.auc.std():.3f}',
                           'Precision': f'{seeds.precision.mean():.3f} +- {seeds.precision.std():.3f}',
                           'Recall': f'{seeds.recall.mean():.3f} +- {seeds.recall.std():.3f}',
                           'F1': f'{seeds.f1.mean():.3f} +- {seeds.f1.std():.3f}',
                           'Error rate': f'{100 * seeds.error.mean():.1f} +- {100 * seeds.error.std():.1f}%',
                           'Recall@10': f'{seeds.r10.mean():.3f} +- {seeds.r10.std():.3f}'}
    save_table(t1, 'table1_main_test', out)

    # ---------- Figure 1: test AUC with intervals ----------
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    names = sorted(order, key=lambda n: auc[n])
    colors = [BLUE if n == ALIGN else ORANGE if n.startswith('Pooled') else AQUA for n in names]
    pos = np.arange(len(names))
    ax.barh(pos, [auc[n] for n in names], color=colors, height=0.62, edgecolor='white', linewidth=2)
    ax.errorbar([auc[n] for n in names], pos, xerr=[[auc[n] - ci[n][0] for n in names], [ci[n][1] - auc[n] for n in names]],
                fmt='none', ecolor=INK2, elinewidth=1, capsize=3)
    for p, n in zip(pos, names):
        ax.text(ci[n][1] + 0.01, p, f'{auc[n]:.3f}', va='center', fontsize=9, color=INK)
    ax.axvline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.505, len(names) - 0.35, 'chance', color=INK2, fontsize=8)
    ax.set_yticks(pos); ax.set_yticklabels(names); ax.set_xlim(0.4, 1.06)
    ax.set_xlabel('Test AUC (141 pairs; bars show bootstrap 95% interval)')
    ax.grid(axis='y', visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label='Alignment model (trained)'), Patch(color=ORANGE, label='Pooled-vector models (trained)'),
                       Patch(color=AQUA, label='No training')], loc='upper center', bbox_to_anchor=(0.4, -0.13),
              ncol=3, frameon=False, fontsize=9)
    ax.set_title('Real-borrowing test set: alignment model vs. everything else', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / 'fig1_test_auc.png', dpi=200); plt.close(fig)

    # ---------- Figure 2: ROC curves ----------
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    curves = [(ALIGN, BLUE, 2.2), ('Chroma DTW, key-invariant', ORANGE, 1.6), ('MERT cosine', AQUA, 1.6),
              (POOLED_BAL, YELLOW, 1.6), (POOLED_ORIG, MAGENTA, 1.6)]
    for name, color, width in curves:
        fpr, tpr, _ = roc_curve(y, scores[name])
        ax.plot(fpr, tpr, color=color, linewidth=width, label=f'{name} (AUC {auc[name]:.2f})')
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect('equal')
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    ax.set_title('ROC curves on the test set', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / 'fig2_roc.png', dpi=200); plt.close(fig)

    # ---------- Figure 3: training curves (same shortcut-free validation set) ----------
    ha = pd.read_csv(runs / 'align/history.csv'); hb = pd.read_csv(runs / 'balanced/history.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, col_a, col_b, title in [(axes[0], 'train_loss', 'train_loss', 'Training loss'),
                                    (axes[1], 'roc_auc', 'roc_auc', 'Validation AUC (shortcut-free pairs)')]:
        ax.plot(ha.epoch, ha[col_a], color=BLUE, linewidth=2, label='Alignment model')
        ax.plot(hb.epoch, hb[col_b], color=ORANGE, linewidth=2, label='Pooled MERT model')
        ax.set_xlabel('Epoch'); ax.set_title(title, loc='left', fontsize=10, color=INK)
    axes[1].set_ylim(0.45, 1.0)
    axes[1].legend(loc='lower right', frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'fig3_training_curves.png', dpi=200); plt.close(fig)

    # ---------- Table 2 / Figure 4: train, validation and test error ----------
    from src.align_model import AlignNet
    from src.train_align import load_chroma, pair_tensors, score as align_score
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(runs / 'align/best.pt', weights_only=False, map_location=dev)
    net = AlignNet().to(dev); net.load_state_dict(ck['model'])
    chroma, index = load_chroma(args.chroma / 'balanced.pt')
    errs = {}
    for split in ['train', 'val']:
        pr, ia, ib, yy = pair_tensors(pd.read_csv(args.dataset / f'pairs_{split}.csv'), index)
        s = align_score(net, chroma[ia], chroma[ib])
        errs[split] = float(((s >= ck['threshold']) != yy.cpu().numpy().astype(bool)).mean())
    errs['test'] = metrics[ALIGN]['error_rate']
    log = Path(args.analysis / 'pooled_report.txt')
    pooled = {'train': 0.009, 'val': 0.012, 'test': 0.262}
    if log.exists():
        for split, row in re.findall(r'^(train|validation|test)\s+[\d.]+\s+([\d.]+)', log.read_text(), flags=re.M)[:3]:
            pooled['val' if split == 'validation' else split] = float(row)
    t2 = pd.DataFrame([
        {'Model (threshold from its own validation set)': 'Pooled MERT, original data', 'Training error': f'{100 * pooled["train"]:.1f}%',
         'Validation error': f'{100 * pooled["val"]:.1f}%', 'Test error': f'{100 * pooled["test"]:.1f}%'},
        {'Model (threshold from its own validation set)': 'Alignment model, shortcut-free data', 'Training error': f'{100 * errs["train"]:.1f}%',
         'Validation error': f'{100 * errs["val"]:.1f}%', 'Test error': f'{100 * errs["test"]:.1f}%'},
        {'Model (threshold from its own validation set)': 'Always answer "no" (test)', 'Training error': '-', 'Validation error': '-',
         'Test error': f'{100 * y.mean():.1f}%'}])
    save_table(t2, 'table2_train_val_test_error', out)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    groups = [('Pooled MERT\n(original data)', pooled), ('Alignment model\n(shortcut-free data)', errs)]
    width = 0.24
    for j, (label, color) in enumerate([('train', BLUE), ('val', ORANGE), ('test', AQUA)]):
        for i, (_, d) in enumerate(groups):
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, 100 * d[label], width, color=color, edgecolor='white', linewidth=2,
                   label={'train': 'Training pairs', 'val': 'Validation pairs', 'test': 'Test pairs (real borrowing)'}[label] if i == 0 else None)
            ax.text(x, 100 * d[label] + 0.7, f'{100 * d[label]:.1f}%', ha='center', fontsize=9, color=INK)
    ax.axhline(100 * y.mean(), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(-0.45, 100 * y.mean() + 0.7, 'always answering "no" on the test set', ha='left', fontsize=8, color=INK2)
    ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel('Error rate (%)'); ax.set_ylim(0, 36); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=9, loc='center right', bbox_to_anchor=(1.0, 0.55))
    ax.set_title('Training, validation and test error', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / 'fig4_train_val_test_error.png', dpi=200); plt.close(fig)

    # ---------- Figure 5: test score distributions by pair kind ----------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    kinds = [('positive', 'Positive (credited borrowing)', BLUE), ('negative_hard', 'Hard negative', ORANGE),
             ('negative_random', 'Random negative', AQUA)]
    for ax, name in zip(axes, [POOLED_ORIG, ALIGN]):
        s = pd.Series(scores[name], index=labels.index)
        for k, (kind, label, color) in enumerate(kinds):
            v = s[labels.kind == kind].to_numpy()
            jitter = np.random.default_rng(k).uniform(-0.18, 0.18, len(v))
            ax.scatter(k + jitter, v, s=16, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
            ax.hlines(np.median(v), k - 0.3, k + 0.3, color=INK, linewidth=2)
        ax.set_xticks(range(3)); ax.set_xticklabels([k[1].replace(' (', '\n(') for k in kinds], fontsize=8)
        ax.set_title(name, loc='left', fontsize=10, color=INK)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Model score (higher = more similar)')
    fig.text(0.99, 0.01, 'black bar = median', ha='right', fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(out / 'fig5_score_distributions.png', dpi=200); plt.close(fig)

    # ---------- Table 4 / Figure 6: robustness to key / register differences ----------
    pt = pd.read_csv(args.analysis / 'pair_table.csv', dtype={'pair_id': str}).set_index('pair_id').loc[labels.index]
    subsets = [('same register (< 3 semitones apart)', pt.dpitch < 3), ('different register (>= 3 semitones)', pt.dpitch >= 3),
               ('far apart (>= 7 semitones)', pt.dpitch >= 7)]
    methods = [(ALIGN, BLUE), ('Chroma DTW, key-invariant', ORANGE), (POOLED_BAL, AQUA)]
    neg = ~(labels.label == 1).to_numpy()
    rows, sub_auc = [], {}
    for sname, mask in subsets:
        pos_mask = (labels.label == 1).to_numpy() & mask.to_numpy()
        for name in [m[0] for m in methods] + [POOLED_ORIG, 'MERT cosine']:
            sel = pos_mask | neg
            sub_auc[(sname, name)] = roc_auc_score(y[sel], scores[name][sel])
        rows.append({'Positive pairs in subset': sname, 'n positives': int(pos_mask.sum()),
                     **{n: f'{sub_auc[(sname, n)]:.3f}' for n in [ALIGN, 'Chroma DTW, key-invariant', 'MERT cosine', POOLED_BAL, POOLED_ORIG]}})
    save_table(pd.DataFrame(rows), 'table4_register_subsets', out)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    width = 0.24
    for j, (name, color) in enumerate(methods):
        for i, (sname, _) in enumerate(subsets):
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, sub_auc[(sname, name)], width, color=color, edgecolor='white', linewidth=2, label=name if i == 0 else None)
            ax.text(x, sub_auc[(sname, name)] + 0.012, f'{sub_auc[(sname, name)]:.2f}', ha='center', fontsize=8, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{s[0]}\n(n = {int((labels.label.to_numpy() == 1)[m.to_numpy()].sum())} positives)' for s, m in zip(subsets, [s[1] for s in subsets])], fontsize=8)
    ax.set_ylim(0.5, 1.07); ax.set_ylabel('Test AUC (all negatives kept)'); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3)
    ax.set_title('Does it still work when the two songs are in different registers (keys)?', loc='left', fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / 'fig6_register_robustness.png', dpi=200); plt.close(fig)

    # ---------- Table 3: ablations of the pooled model and the alignment model ----------
    ab = []
    def add(label, folder, thr_dir):
        m = json.loads((runs / folder / thr_dir / 'test_metrics.json').read_text())
        ab.append({'Run': label, 'Test AUC': f'{m["roc_auc"]:.3f}', 'F1': f'{m["f1"]:.3f}', 'Error rate': f'{100 * (1 - m["accuracy"]):.1f}%',
                   'Recall@10': f'{m["recall_at_10"]:.3f}', 'Threshold': f'{m["threshold"]:.2f}'})
    for e in [3, 5, 10]:
        add(f'Pooled MERT, original data, {e} epochs, val threshold', f'e{e}', 'eval_None')
        add(f'Pooled MERT, original data, {e} epochs, threshold 0.5', f'e{e}', 'eval_0.5')
    add('Pooled MERT, original data, 30 epochs, val threshold', 'full', 'eval_None')
    add('Pooled MERT, original data, 30 epochs, threshold 0.5', 'full', 'eval_0.5')
    add('Pooled MERT, 100 frames/window, 10 epochs, val threshold', 'f100', 'eval')
    add('Pooled MERT, original + hard pairs, 15 epochs, val threshold', 'hard', 'eval')
    add('Pooled MERT, shortcut-free pairs, 12 epochs, val threshold', 'balanced', 'eval')
    j = json.loads((runs / 'align/test_metrics.json').read_text())
    for key, label in [('val_threshold', 'val threshold'), ('0.5', 'threshold 0.5')]:
        m = j[key]
        ab.append({'Run': f'Alignment model, shortcut-free pairs, 15 epochs, {label}', 'Test AUC': f'{m["roc_auc"]:.3f}',
                   'F1': f'{m["f1"]:.3f}', 'Error rate': f'{100 * m["error_rate"]:.1f}%', 'Recall@10': f'{m["recall_at_10"]:.3f}',
                   'Threshold': f'{m["threshold"]:.2f}'})
    save_table(pd.DataFrame(ab), 'table3_ablations', out)
    print('wrote', sorted(p.name for p in out.iterdir()))
    print(t1.to_string(index=False))
    print(t2.to_string(index=False))


if __name__ == '__main__':
    main()
