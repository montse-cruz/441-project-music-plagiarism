"""Train and test the alignment-based model (src/align_model.py) entirely on the GPU.

All chroma features (src/chroma.py) are kept in GPU memory, so there is no data loading: every
step indexes the tensors directly. Training uses the labelled pairs of --dataset (BCE loss);
the epoch with the best validation ROC-AUC is kept, with the F1-optimal validation threshold.
At the end the checkpoint is scored on the hand-made test set (dataset/test/labels.csv): AUC,
precision / recall / F1 / error rate at the validation threshold and at 0.5, Recall@10.

Run (from the repo root):
    python -m src.chroma --wav-dir wav --out /mnt/data/chroma/test.pt
    python -m src.chroma --wav-dir /mnt/data/dataset_balanced/clips --out /mnt/data/chroma/balanced.pt
    python -m src.train_align --dataset /mnt/data/dataset_balanced --chroma /mnt/data/chroma/balanced.pt \\
        --test-chroma /mnt/data/chroma/test.pt --out /mnt/data/runs/align
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.align_model import AlignNet
from src.metrics import best_f1_threshold, binary_metrics, recall_at_k

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_chroma(path):
    data = torch.load(path, weights_only=False)
    return data['chroma'].to(DEVICE).float(), data['index']


def key_of(wav):
    """'clips/train/pop_1/bal_a0.wav' -> 'train/pop_1/bal_a0' (same as the feature folders)."""
    parts = Path(wav).parts
    if parts[0] == 'clips':
        parts = parts[1:]
    return Path(*parts).with_suffix('').as_posix()


def pair_tensors(pairs, index):
    keep = [key_of(a) in index and key_of(b) in index for a, b in zip(pairs.clip_a, pairs.clip_b)]
    pairs = pairs[keep].reset_index(drop=True)
    ia = torch.tensor([index[key_of(a)] for a in pairs.clip_a], device=DEVICE)
    ib = torch.tensor([index[key_of(b)] for b in pairs.clip_b], device=DEVICE)
    return pairs, ia, ib, torch.tensor(pairs.label.values, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def score(model, chroma_a, chroma_b, batch=128):
    model.eval()
    out = []
    for i in range(0, len(chroma_a), batch):
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(chroma_a[i:i + batch], chroma_b[i:i + batch]).float()))
    return torch.cat(out).cpu().numpy()


def evaluate_test(model, chroma, index, test_dir, threshold, out):
    labels = pd.read_csv(test_dir / 'labels.csv', dtype={'pair_id': str}, encoding='utf-8-sig')
    a = chroma[[index[f'{p}_a'] for p in labels.pair_id]]
    b = chroma[[index[f'{p}_b'] for p in labels.pair_id]]
    n = len(labels)
    pair_scores = score(model, a, b)
    # Every new clip (b) against every original clip (a), for Recall@10.
    matrix = score(model, a.repeat(n, 1, 1), b.repeat_interleave(n, 0)).reshape(n, n)
    y = labels.label.to_numpy()
    positives = np.where(y == 1)[0]
    results = {}
    for name, thr in [('val_threshold', threshold), ('0.5', 0.5)]:
        m = {k: float(v) for k, v in binary_metrics(y, pair_scores, thr).items()}
        m['error_rate'] = 1 - m['accuracy']
        m['recall_at_10'] = recall_at_k(matrix[positives], positives, k=10)
        for kind in sorted(labels.kind.unique()):
            m[f'mean_score_{kind}'] = float(pair_scores[(labels.kind == kind).to_numpy()].mean())
        results[name] = m
    out.mkdir(parents=True, exist_ok=True)
    labels.assign(score=pair_scores)[['pair_id', 'label', 'kind', 'original_title', 'new_title', 'score']] \
        .to_csv(out / 'test_scores.csv', index=False)
    (out / 'test_metrics.json').write_text(json.dumps(results, indent=2))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='folder with pairs_train.csv / pairs_val.csv')
    parser.add_argument('--chroma', type=Path, required=True, help='chroma file of the dataset clips')
    parser.add_argument('--test-chroma', type=Path, required=True)
    parser.add_argument('--test-dir', type=Path, default=Path('dataset/test'))
    parser.add_argument('--out', type=Path, default=Path('results/align'))
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--channels', type=int, default=16)
    parser.add_argument('--seed', type=int, default=441)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    chroma, index = load_chroma(args.chroma)
    tr, tia, tib, ty = pair_tensors(pd.read_csv(args.dataset / 'pairs_train.csv'), index)
    va, via, vib, vy = pair_tensors(pd.read_csv(args.dataset / 'pairs_val.csv'), index)
    print(f'train: {len(tr)} pairs | validation: {len(va)} pairs | clips on GPU: {len(chroma)} | device: {DEVICE}')

    model = AlignNet(args.channels).to(DEVICE)
    print(f'parameters: {sum(p.numel() for p in model.parameters())}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * (len(tr) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps)

    args.out.mkdir(parents=True, exist_ok=True)
    history, best_auc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr), device=DEVICE)
        total = 0.0
        for i in tqdm(range(len(tr) // args.batch_size), desc=f'epoch {epoch}', leave=False):
            idx = order[i * args.batch_size:(i + 1) * args.batch_size]
            a, b = chroma[tia[idx]], chroma[tib[idx]]
            swap = torch.rand(len(idx), device=DEVICE) < 0.5            # the score is symmetric: randomise the order
            a, b = torch.where(swap[:, None, None], b, a), torch.where(swap[:, None, None], a, b)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = model(a, b)
            loss = F.binary_cross_entropy_with_logits(logits.float(), ty[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        scores = score(model, chroma[via], chroma[vib])
        m = binary_metrics(vy.cpu().numpy(), scores, best_f1_threshold(vy.cpu().numpy(), scores))
        history.append(dict(epoch=epoch, train_loss=total / (len(tr) // args.batch_size), **m))
        print(f'epoch {epoch:2d}  loss {history[-1]["train_loss"]:.4f}  val AUC {m["roc_auc"]:.3f}  val F1 {m["f1"]:.3f}')
        if m['roc_auc'] > best_auc:
            best_auc = m['roc_auc']
            torch.save(dict(model=model.state_dict(), threshold=m['threshold'], epoch=epoch, val=m,
                            args={k: str(v) for k, v in vars(args).items()}), args.out / 'best.pt')
        pd.DataFrame(history).to_csv(args.out / 'history.csv', index=False)

    ckpt = torch.load(args.out / 'best.pt', weights_only=False)
    model.load_state_dict(ckpt['model'])
    test_chroma, test_index = load_chroma(args.test_chroma)
    results = evaluate_test(model, test_chroma, test_index, args.test_dir, ckpt['threshold'], args.out)
    print(f'\nBest validation AUC {best_auc:.3f} (epoch {ckpt["epoch"]}). TEST SET:')
    for name, m in results.items():
        print(f'  threshold {name} ({m["threshold"]:.3f}): AUC {m["roc_auc"]:.3f}  P {m["precision"]:.3f}  '
              f'R {m["recall"]:.3f}  F1 {m["f1"]:.3f}  error {m["error_rate"]:.3f}  Recall@10 {m["recall_at_10"]:.3f}')


if __name__ == '__main__':
    main()
