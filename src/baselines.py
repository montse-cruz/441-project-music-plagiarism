"""Training-free baselines on our test set.

From the MelodySim paper (Lu et al. 2025, Sec. 5): DTW over
  chroma          librosa chroma_cqt, cosine cost
  pitch           pYIN pitch contour in semitones, absolute-difference cost
  cqt             constant-Q spectrogram in dB, cosine cost
The score of a pair is minus the average DTW cost along the best path.

Our additions:
  chroma_keyinv   chroma DTW, best of the 12 transpositions (key-invariant)
  pitch_keyinv    pitch DTW after subtracting each clip's median pitch
  midi_intervals  DTW on the pitch intervals of the MIDI melody (top line)
  mert_cosine     cosine similarity of untrained MERT features
                  (needs: python -m src.MRT_features --wav-dir wav
                   --out data/processed/features/test --hop 5)

Thresholds. The paper tunes each baseline's threshold on the evaluated data,
which inflates the numbers. We report ROC-AUC (needs no threshold) and get
precision / recall / F1 from 5-fold cross-validation: each fold is
classified with the F1-best threshold of the other four folds.

Run (from the repo root):
    python -m src.baselines                      # all 141 pairs
    python -m src.baselines --limit 10 --no-ranking   # quick try
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pretty_midi
import torch
from tqdm import tqdm

from src.metrics import binary_metrics, cv_threshold_predictions, recall_at_k

SR = 22050
HOP = 2048          # ~10.8 frames per second; plenty for a 20 s melody
METHODS = ['chroma', 'pitch', 'cqt', 'chroma_keyinv', 'pitch_keyinv', 'midi_intervals',
           'mert_cosine']


# ---------- per-clip features ----------

def audio_features(wav_path):
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)               # (12, T)
    cqt = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=SR, hop_length=HOP)))  # (84, T)
    f0, voiced, _ = librosa.pyin(y, sr=SR, hop_length=HOP, frame_length=4 * HOP,
                                 fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    pitch = librosa.hz_to_midi(f0[voiced & np.isfinite(f0)])                      # voiced frames only
    return dict(chroma=chroma, cqt=cqt, pitch=pitch)


def midi_intervals(midi_path):
    """Melody = highest note at each onset; returns semitone steps between notes."""
    notes = [n for inst in pretty_midi.PrettyMIDI(str(midi_path)).instruments
             if not inst.is_drum for n in inst.notes]
    top = {}
    for n in notes:
        onset = round(n.start, 2)
        top[onset] = max(top.get(onset, -1), n.pitch)
    pitches = np.array([top[t] for t in sorted(top)], dtype=float)
    return np.diff(pitches)


def mert_vectors(feature_path):
    """(windows, 768): average over layers and time of the cached MERT features."""
    if not feature_path.exists():
        return None
    return torch.load(feature_path, weights_only=True).float().mean(dim=(1, 2)).numpy()


# ---------- pair scores ----------

def cosine_cost(a, b):
    a = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=0, keepdims=True) + 1e-8)
    return 1.0 - a.T @ b


def dtw_score(cost):
    """Minus the average cost along the optimal DTW path (higher = more similar)."""
    if cost.size == 0:
        return np.nan
    D, path = librosa.sequence.dtw(C=cost, backtrack=True)
    return -D[-1, -1] / len(path)


def abs_cost(a, b):
    return np.abs(a[:, None] - b[None, :])


def score_pair(method, A, B):
    if method in ('chroma', 'cqt'):
        return dtw_score(cosine_cost(A[method], B[method]))
    if method == 'chroma_keyinv':
        return max(dtw_score(cosine_cost(A['chroma'], np.roll(B['chroma'], k, axis=0)))
                   for k in range(12))
    if method == 'pitch':
        return dtw_score(abs_cost(A['pitch'], B['pitch']))
    if method == 'pitch_keyinv':
        a, b = A['pitch'], B['pitch']
        if len(a) == 0 or len(b) == 0:
            return np.nan
        return dtw_score(abs_cost(a - np.median(a), b - np.median(b)))
    if method == 'midi_intervals':
        return dtw_score(abs_cost(A['intervals'], B['intervals']))
    if method == 'mert_cosine':
        a, b = A['mert'], B['mert']
        if a is None or b is None:
            return np.nan
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        return float((a @ b.T).max())          # best-matching window pair
    raise ValueError(method)


def load_clip(wav_root, test_dir, mert_dir, cache_dir, wav_rel, midi_rel):
    """All features of one clip; audio features are cached because pYIN is slow."""
    name = Path(wav_rel).stem
    cache = cache_dir / f'{name}.npz'
    if cache.exists():
        feats = dict(np.load(cache))
    else:
        feats = audio_features(wav_root / Path(wav_rel).name)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **feats)
    feats['intervals'] = midi_intervals(test_dir / midi_rel)
    feats['mert'] = mert_vectors(mert_dir / f'{name}.pt')
    return feats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--test-dir', type=Path, default=Path('dataset/test'))
    parser.add_argument('--wav-dir', type=Path, default=Path('wav'))
    parser.add_argument('--mert-features', type=Path, default=Path('data/processed/features/test'))
    parser.add_argument('--cache', type=Path, default=Path('data/processed/baseline_features'))
    parser.add_argument('--out', type=Path, default=Path('results/baselines'))
    parser.add_argument('--limit', type=int, help='only the first N pairs (quick try)')
    parser.add_argument('--no-ranking', action='store_true',
                        help='skip the all-vs-all comparison needed for Recall@10')
    parser.add_argument('--seed', type=int, default=441)
    args = parser.parse_args(argv)

    labels = pd.read_csv(args.test_dir / 'labels.csv', dtype={'pair_id': str}, encoding='utf-8-sig')
    if args.limit:
        labels = labels.head(args.limit)
    n = len(labels)
    load = lambda wav, midi: load_clip(args.wav_dir, args.test_dir, args.mert_features,
                                       args.cache, wav, midi)
    clips_a = [load(w, m) for w, m in tqdm(zip(labels.wav_a, labels.midi_a), total=n, desc='clips a')]
    clips_b = [load(w, m) for w, m in tqdm(zip(labels.wav_b, labels.midi_b), total=n, desc='clips b')]

    y = labels.label.to_numpy()
    positives = np.where(y == 1)[0]
    rows, pair_scores = [], {}
    for method in METHODS:
        if method == 'mert_cosine' and any(c['mert'] is None for c in clips_a + clips_b):
            print('mert_cosine: skipped (MERT test features missing; run src.MRT_features first)')
            continue
        if args.no_ranking:
            scores = np.array([score_pair(method, a, b) for a, b in zip(clips_a, clips_b)])
            matrix = None
        else:  # every new clip (b) vs every original clip (a); diagonal = the test pairs
            matrix = np.array([[score_pair(method, b, a) for a in clips_a]
                               for b in tqdm(clips_b, desc=method, leave=False)])
            scores = np.diag(matrix)
        scores = np.where(np.isnan(scores), np.nanmin(scores), scores)   # unusable clip -> least similar
        pred = cv_threshold_predictions(y, scores, folds=5, seed=args.seed)
        m = binary_metrics(y, pred.astype(float), 0.5)                   # P/R/F1/acc from CV predictions
        m['roc_auc'] = binary_metrics(y, scores, 0)['roc_auc']           # AUC from raw scores
        m['recall_at_10'] = (recall_at_k(np.nan_to_num(matrix[positives], nan=-np.inf), positives, 10)
                             if matrix is not None and n > 10 else np.nan)
        m.pop('threshold')
        rows.append(dict(method=method, **{k: float(v) for k, v in m.items()}))
        pair_scores[method] = scores
        print(f'{method:15s} AUC {m["roc_auc"]:.3f}  F1 {m["f1"]:.3f}  '
              f'P {m["precision"]:.3f}  R {m["recall"]:.3f}')

    # Reference: the test set's own sanity check (longest shared interval run).
    if 'shared_run_check' in labels:
        auc = binary_metrics(y, labels.shared_run_check.to_numpy(float), 0)['roc_auc']
        print(f'{"shared_run_check":15s} AUC {auc:.3f}  (reference column from labels.csv)')

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / 'baseline_metrics.csv', index=False)
    labels[['pair_id', 'label', 'kind']].assign(**pair_scores).to_csv(
        args.out / 'baseline_scores.csv', index=False)
    print(f'Saved to {args.out}')


if __name__ == '__main__':
    main()
