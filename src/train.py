"""Train the melody similarity model on cached MERT features.

Expects the dataset built by src/data.py (folder with triplets_train.csv and
pairs_validation.csv whose paths look like train/<song>/<version>/<n>.wav) and
the matching features from src/features.py (same paths, .pt instead of .wav).
Rows whose features are missing are skipped, so you can train on a subset.

Loss = BCE(pair head) + triplet_weight * triplet loss on the embeddings.
Each epoch, the negative of every triplet is re-drawn from a different song.
The checkpoint with the best validation ROC-AUC is kept, together with the
F1-optimal threshold chosen on validation (evaluate.py reuses it on test).

Run (from the repo root):
    python -m src.train --dataset data/processed/melodysim5 \\
        --features data/processed/features/train --epochs 30
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.features import load_features
from src.metrics import best_f1_threshold, binary_metrics
from src.model import MelodySimilarityModel


def song_of(path):
    """train/slakh_Track00001/version_0/0.wav -> slakh_Track00001"""
    return Path(path).parts[1]


class FeatureStore:
    """Maps a dataset WAV path to its cached feature window."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, wav):
        return self.root / Path(wav).with_suffix('.pt')

    def has(self, wav):
        return self.path(wav).exists()

    def __call__(self, wav):
        return load_features(self.path(wav))[0]          # training clips are 1 window


class TripletData(Dataset):
    def __init__(self, triplets, store, max_songs=None, seed=0):
        rows = triplets[[store.has(a) and store.has(p)
                         for a, p in zip(triplets.anchor, triplets.positive)]]
        songs = sorted(rows.song_id.unique())
        if max_songs:
            songs = random.Random(seed).sample(songs, min(max_songs, len(songs)))
            rows = rows[rows.song_id.isin(songs)]
        self.rows = rows.reset_index(drop=True)
        self.store = store
        # Pool of clips per song, used to draw fresh negatives every epoch.
        self.clips = {}
        for a, p, s in zip(self.rows.anchor, self.rows.positive, self.rows.song_id):
            self.clips.setdefault(s, set()).update([a, p])
        self.clips = {s: sorted(c) for s, c in self.clips.items()}
        self.songs = sorted(self.clips)
        if len(self.songs) < 2:
            raise ValueError('Need features for at least two different songs to train.')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        other = random.choice(self.songs)
        while other == row.song_id:
            other = random.choice(self.songs)
        negative = random.choice(self.clips[other])
        return self.store(row.anchor), self.store(row.positive), self.store(negative)


class PairData(Dataset):
    def __init__(self, pairs, store):
        keep = [store.has(a) and store.has(b) for a, b in zip(pairs.id_a, pairs.id_b)]
        self.rows = pairs[keep].reset_index(drop=True)
        self.store = store

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        return self.store(row.id_a), self.store(row.id_b), torch.tensor(float(row.label))


def run_validation(model, loader, device):
    model.eval()
    labels, scores = [], []
    with torch.no_grad():
        for xa, xb, y in loader:
            scores.append(torch.sigmoid(model(xa.to(device), xb.to(device))).cpu())
            labels.append(y)
    labels, scores = torch.cat(labels).numpy(), torch.cat(scores).numpy()
    return binary_metrics(labels, scores, best_f1_threshold(labels, scores))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='folder with the CSV indexes')
    parser.add_argument('--features', type=Path, required=True, help='cached MERT features')
    parser.add_argument('--out', type=Path, default=Path('results/run'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=0.5)
    parser.add_argument('--triplet-weight', type=float, default=1.0)
    parser.add_argument('--max-songs', type=int, help='train on a random subset of songs')
    parser.add_argument('--seed', type=int, default=441)
    args = parser.parse_args(argv)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    store = FeatureStore(args.features)
    train = TripletData(pd.read_csv(args.dataset / 'triplets_train.csv'), store,
                        args.max_songs, args.seed)
    val = PairData(pd.read_csv(args.dataset / 'pairs_validation.csv'), store)
    print(f'train: {len(train)} triplets from {len(train.songs)} songs | '
          f'validation: {len(val)} pairs | device: {device}')
    if len(val) == 0:
        raise ValueError('No validation pairs have features. Extract features for validation too.')
    train_loader = DataLoader(train, args.batch_size, shuffle=True, drop_last=len(train) > args.batch_size)
    val_loader = DataLoader(val, 256)

    model = MelodySimilarityModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    triplet_loss = torch.nn.TripletMarginLoss(margin=args.margin)

    args.out.mkdir(parents=True, exist_ok=True)
    history, best_auc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xa, xp, xn in tqdm(train_loader, desc=f'epoch {epoch}', leave=False):
            ea, ep, en = (model.encoder(x.to(device)) for x in (xa, xp, xn))
            logits = torch.cat([model.head(ea, ep), model.head(ea, en)])
            targets = torch.cat([torch.ones(len(ea)), torch.zeros(len(ea))]).to(device)
            loss = (F.binary_cross_entropy_with_logits(logits, targets)
                    + args.triplet_weight * triplet_loss(ea, ep, en))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ea)
        scheduler.step()

        val_metrics = run_validation(model, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=total / len(train), **val_metrics))
        print(f'epoch {epoch:3d}  loss {total / len(train):.4f}  val AUC {val_metrics["roc_auc"]:.3f}  '
              f'val F1 {val_metrics["f1"]:.3f}')
        if val_metrics['roc_auc'] > best_auc:
            best_auc = val_metrics['roc_auc']
            torch.save(dict(model=model.state_dict(), threshold=val_metrics['threshold'],
                            epoch=epoch, val=val_metrics, args=vars(args) | dict(
                                dataset=str(args.dataset), features=str(args.features),
                                out=str(args.out))),
                       args.out / 'best.pt')
        pd.DataFrame(history).to_csv(args.out / 'history.csv', index=False)

    weights = torch.softmax(model.encoder.layer_mix.logits, 0).tolist()
    (args.out / 'layer_weights.json').write_text(json.dumps(weights, indent=2))
    print(f'Best validation AUC {best_auc:.3f}. Checkpoint: {args.out / "best.pt"}')


if __name__ == '__main__':
    main()
