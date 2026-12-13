"""Train / validation / test error of a checkpoint, side by side.

The same model and the same decision threshold are applied to every set, so the numbers
are comparable. Error rate = 1 - accuracy = share of clip pairs classified wrongly.

  train       dataset/train_val/pairs_train.csv   (what the model learned from)
  validation  dataset/train_val/pairs_val.csv     (used to pick the epoch / threshold)
  extra       <extra-dataset>/pairs_{train,val}.csv, if given (borrowing-style pairs)
  test        dataset/test/labels.csv                     (hand-made real borrowing pairs)

Run (from the repo root):
    python -m src.MRT_report --checkpoint /mnt/data/runs/full/best.pt \\
        --features /mnt/data/features --test-features /mnt/data/features_test
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.metrics import binary_metrics
from src.MRT_model import MelodySimilarityModel
from src.MRT_train import FeatureStore, PairData, clip_logits


@torch.no_grad()
def score(model, pairs, store, device):
    data = PairData(pairs, store)
    labels, scores = [], []
    for xa, xb, y in DataLoader(data, 32):
        scores.append(torch.sigmoid(clip_logits(model, xa.to(device), xb.to(device))).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path('dataset/train_val'))
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--extra-dataset', type=Path)
    parser.add_argument('--test-dir', type=Path, default=Path('dataset/test'))
    parser.add_argument('--test-features', type=Path, required=True)
    parser.add_argument('--threshold', type=float, help='default: the one stored in the checkpoint')
    parser.add_argument('--cache-clips', type=int, default=2000)
    args = parser.parse_args(argv)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    model = MelodySimilarityModel().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    threshold = args.threshold if args.threshold is not None else ckpt['threshold']

    store = FeatureStore(args.features, args.cache_clips)
    sets = {'train': (pd.read_csv(args.dataset / 'pairs_train.csv'), store),
            'validation': (pd.read_csv(args.dataset / 'pairs_val.csv'), store)}
    if args.extra_dataset:
        sets['extra train'] = (pd.read_csv(args.extra_dataset / 'pairs_train.csv'), store)
        sets['extra validation'] = (pd.read_csv(args.extra_dataset / 'pairs_val.csv'), store)
    labels = pd.read_csv(args.test_dir / 'labels.csv', dtype={'pair_id': str}, encoding='utf-8-sig')
    test = pd.DataFrame(dict(clip_a=[Path(w).name for w in labels.wav_a],
                             clip_b=[Path(w).name for w in labels.wav_b], label=labels.label))
    sets['test'] = (test, FeatureStore(args.test_features, 1000))

    rows = {}
    for name, (pairs, feature_store) in sets.items():
        y, s = score(model, pairs, feature_store, device)
        m = {k: float(v) for k, v in binary_metrics(y, s, threshold).items()}
        m['error_rate'] = 1.0 - m['accuracy']
        m['pairs'] = int(len(y))
        rows[name] = m
    out = pd.DataFrame(rows).T[['pairs', 'error_rate', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
    print(f'checkpoint {args.checkpoint}  threshold {threshold:.3f}\n')
    print(out.to_string(float_format=lambda v: f'{v:.3f}'))
    (args.checkpoint.parent / 'report.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
