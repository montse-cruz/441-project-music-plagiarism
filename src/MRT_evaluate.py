"""Evaluate a trained checkpoint on our hand-made test set (dataset/test/).

For each test pair, both 20 s clips are split into overlapping 10 s windows
(features made with: python -m src.MRT_features --wav-dir wav
 --out data/processed/features/test --hop 5). Every window of clip A is scored
against every window of clip B and the clip score is the maximum.
Pairs whose features are missing are skipped (so you can try a few pairs first).

Reports, with the threshold chosen on VALIDATION during training:
  precision, recall, F1, accuracy, ROC-AUC
  Recall@10: for each positive pair, rank all 141 original clips against the
  new clip; is the true original in the top 10?

Run (from the repo root):
    python -m src.MRT_evaluate --checkpoint results/run/best.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.MRT_features import load_features
from src.metrics import binary_metrics, recall_at_k
from src.MRT_model import MelodySimilarityModel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--test-dir', type=Path, default=Path('dataset/test'))
    parser.add_argument('--features', type=Path, default=Path('data/processed/features/test'))
    parser.add_argument('--out', type=Path, help='defaults to the checkpoint folder')
    parser.add_argument('--threshold', type=float,
                        help='decision threshold; defaults to the one chosen on validation')
    args = parser.parse_args(argv)
    out = args.out or args.checkpoint.parent

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    model = MelodySimilarityModel()
    model.load_state_dict(ckpt['model'])
    model.eval()

    labels = pd.read_csv(args.test_dir / 'labels.csv', dtype={'pair_id': str}, encoding='utf-8-sig')

    def feat_path(wav):  # 'wav/001_a.wav' -> <features>/001_a.pt
        return args.features / Path(wav).relative_to('wav').with_suffix('.pt')

    def feats(wav):
        return load_features(feat_path(wav))

    have = [feat_path(a).exists() and feat_path(b).exists()
            for a, b in zip(labels.wav_a, labels.wav_b)]
    if not any(have):
        raise FileNotFoundError(f'No test features found in {args.features}')
    if not all(have):
        print(f'Note: features found for {sum(have)} of {len(labels)} pairs; evaluating only those.')
    labels = labels[have].reset_index(drop=True)

    clips_a = [feats(w) for w in labels.wav_a]
    clips_b = [feats(w) for w in labels.wav_b]

    # Full score matrix: every new clip (b) against every original clip (a).
    # The diagonal holds the actual test pairs; the rest is used for Recall@10.
    n = len(labels)
    with torch.no_grad():
        emb_a = [model.encoder(c) for c in clips_a]
        emb_b = [model.encoder(c) for c in clips_b]
        scores = np.zeros((n, n))
        for i, eb in enumerate(emb_b):
            for j, ea in enumerate(emb_a):
                m, k = len(eb), len(ea)
                logits = model.head(eb.repeat_interleave(k, 0), ea.repeat(m, 1))
                scores[i, j] = torch.sigmoid(logits).max().item()

    pair_scores = np.diag(scores)
    y = labels.label.to_numpy()
    threshold = args.threshold if args.threshold is not None else ckpt['threshold']
    metrics = binary_metrics(y, pair_scores, threshold)
    positives = np.where(y == 1)[0]
    # With 10 or fewer candidates every original is "in the top 10", so it is meaningless.
    metrics['recall_at_10'] = (recall_at_k(scores[positives], positives, k=10)
                               if n > 10 and len(positives) else float('nan'))
    metrics = {k: float(v) for k, v in metrics.items()}

    for kind in sorted(labels.kind.unique()):
        mask = (labels.kind == kind).to_numpy()
        metrics[f'mean_score_{kind}'] = float(pair_scores[mask].mean())

    out.mkdir(parents=True, exist_ok=True)
    labels.assign(score=pair_scores, predicted=(pair_scores >= threshold).astype(int))[
        ['pair_id', 'label', 'kind', 'original_title', 'new_title', 'score', 'predicted']
    ].to_csv(out / 'test_scores.csv', index=False)
    (out / 'test_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
