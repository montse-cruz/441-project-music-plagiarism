"""Train the melody similarity model on cached MERT features.

Expects the POP909 pair dataset (dataset/train_val: pairs_train.csv and
pairs_val.csv with columns clip_a, clip_b, label, song_a, song_b, ...; paths look
like clips/train/pop_412/original.wav) and the matching features from
src/features.py (<features>/train/pop_412/original.pt: the leading "clips/" is
dropped). Rows whose features are missing are skipped, so you can train on a subset.

Clips are 20 s, i.e. several 10 s MERT windows each.
  Training:   triplets are built from the label-1 pairs (anchor = clip_a, positive =
              clip_b, same window index in both); the negative is a random window of
              a clip from a different song, re-drawn every time.
  Validation: like the test set, a clip pair is scored as the best-matching pair of
              windows (max over all window pairs).

Loss = BCE(pair head) + triplet_weight * triplet loss on the embeddings.
The checkpoint with the best validation ROC-AUC is kept, together with the
F1-optimal threshold chosen on validation (evaluate.py reuses it on test).

Run (from the repo root):
    python -m src.train --dataset dataset/train_val \\
        --features /mnt/data/features --epochs 30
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


def song_groups(dataset):
    """song id -> group id. Different arrangements of the same composition share a group
    (listed in dataset_summary.json) so they are never used as each other's negatives."""
    groups = {}
    summary = Path(dataset) / 'dataset_summary.json'
    if summary.exists():
        for i, members in enumerate(json.loads(summary.read_text()).get('duplicate_arrangements_grouped', [])):
            groups.update({m: f'group{i}' for m in members})
    return groups


class FeatureStore:
    """Maps a dataset WAV path to its cached features and keeps loaded clips in RAM."""

    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def path(self, wav):
        parts = Path(wav).parts
        if parts[0] == 'clips':                              # 'clips/train/pop_1/x.wav' -> 'train/pop_1/x'
            parts = parts[1:]
        return self.root.joinpath(*parts).with_suffix('.pt')

    def has(self, wav):
        return wav in self.cache or self.path(wav).exists()

    def __call__(self, wav):
        """All windows of the clip: (num_windows, layers, frames, 768), float16."""
        if wav not in self.cache:
            self.cache[wav] = load_features(self.path(wav))
        return self.cache[wav]


class TripletData(Dataset):
    """(anchor, positive, negative) windows built from the label-1 pairs."""

    def __init__(self, pairs, store, groups=None, max_songs=None, seed=0):
        groups = groups or {}
        have = pairs.apply(lambda r: store.has(r.clip_a) and store.has(r.clip_b), axis=1)
        pairs = pairs[have]
        songs = sorted(set(pairs.song_a) | set(pairs.song_b))
        if max_songs:
            keep = set(random.Random(seed).sample(songs, min(max_songs, len(songs))))
            pairs = pairs[pairs.song_a.isin(keep) & pairs.song_b.isin(keep)]
        self.rows = pairs[pairs.label == 1].reset_index(drop=True)
        self.store = store
        # Pool of clips per song, used to draw fresh negatives.
        self.clips = {}
        for a, b, sa, sb in zip(pairs.clip_a, pairs.clip_b, pairs.song_a, pairs.song_b):
            self.clips.setdefault(sa, set()).add(a)
            self.clips.setdefault(sb, set()).add(b)
        self.clips = {s: sorted(c) for s, c in self.clips.items()}
        self.songs = sorted(self.clips)
        self.group = {s: groups.get(s, s) for s in self.songs}
        if len({self.group[s] for s in self.songs}) < 2:
            raise ValueError('Need features for at least two different songs to train.')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        a, p = self.store(row.clip_a), self.store(row.clip_b)
        w = random.randrange(min(len(a), len(p)))            # same window position in both
        other = random.choice(self.songs)
        while self.group[other] == self.group[row.song_a]:
            other = random.choice(self.songs)
        n = self.store(random.choice(self.clips[other]))
        return a[w], p[w], n[random.randrange(len(n))]


class PairData(Dataset):
    """Labelled clip pairs; each item holds ALL windows of both clips."""

    def __init__(self, pairs, store):
        keep = [store.has(a) and store.has(b) for a, b in zip(pairs.clip_a, pairs.clip_b)]
        self.rows = pairs[keep].reset_index(drop=True)
        self.store = store

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        return self.store(row.clip_a), self.store(row.clip_b), torch.tensor(float(row.label))


def clip_logits(model, xa, xb):
    """Clip-level logit = best window pair. xa, xb: (B, W, L, T, D) -> (B,)."""
    B, W = xa.shape[:2]
    ea = model.encoder(xa.flatten(0, 1)).view(B, W, -1)
    eb = model.encoder(xb.flatten(0, 1)).view(B, xb.shape[1], -1)
    n, m = ea.shape[1], eb.shape[1]
    logits = model.head(ea.unsqueeze(2).expand(B, n, m, -1).reshape(B * n * m, -1),
                        eb.unsqueeze(1).expand(B, n, m, -1).reshape(B * n * m, -1))
    return logits.view(B, n * m).max(dim=1).values


def run_validation(model, loader, device):
    model.eval()
    labels, scores = [], []
    with torch.no_grad():
        for xa, xb, y in loader:
            scores.append(torch.sigmoid(clip_logits(model, xa.to(device), xb.to(device))).cpu())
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
    train = TripletData(pd.read_csv(args.dataset / 'pairs_train.csv'), store,
                        song_groups(args.dataset), args.max_songs, args.seed)
    val = PairData(pd.read_csv(args.dataset / 'pairs_val.csv'), store)
    print(f'train: {len(train)} triplets from {len(train.songs)} songs | '
          f'validation: {len(val)} pairs | device: {device}')
    if len(val) == 0:
        raise ValueError('No validation pairs have features. Extract features for validation too.')
    train_loader = DataLoader(train, args.batch_size, shuffle=True, drop_last=len(train) > args.batch_size)
    val_loader = DataLoader(val, 32)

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
