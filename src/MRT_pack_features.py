"""Pack many small feature files into ONE memory-mappable array (much faster to train from).

src.MRT_features writes one .pt file per clip. Reading tens of thousands of small files (open +
unpickle on the CPU) keeps the GPU idle during training. This tool copies the clips whose
feature file matches --pattern into a single float16 array packed.npy plus an index, which
src.MRT_train reads through numpy's memory map (the operating system caches it in RAM).

All packed clips must have the same shape (num_windows, layers, frames, 768), true for
20 s clips with the same --hop / --frames.

Run (from the repo root):
    python -m src.MRT_pack_features --features /mnt/data/features --pattern 'bal_*.pt' \\
        --out /mnt/data/packed_balanced
Then train with:  --features /mnt/data/packed_balanced
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--features', type=Path, required=True, help='folder written by src.MRT_features')
    parser.add_argument('--pattern', default='*.pt', help='which feature files to pack, e.g. "bal_*.pt"')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)

    files = sorted(args.features.rglob(args.pattern))
    if not files:
        raise FileNotFoundError(f'No feature files match {args.pattern} in {args.features}')
    first = torch.load(files[0], weights_only=True)
    shape = (len(files),) + tuple(first.shape)
    args.out.mkdir(parents=True, exist_ok=True)
    packed = np.lib.format.open_memmap(args.out / 'packed.npy', mode='w+', dtype=np.float16, shape=shape)
    index = {}
    for i, path in enumerate(tqdm(files)):
        clip = torch.load(path, weights_only=True)
        if tuple(clip.shape) != shape[1:]:
            raise ValueError(f'{path} has shape {tuple(clip.shape)}, expected {shape[1:]}')
        packed[i] = clip.numpy()
        index[path.relative_to(args.features).with_suffix('').as_posix()] = i
    packed.flush()
    (args.out / 'index.json').write_text(json.dumps(index))
    print(f'Packed {len(files)} clips, shape {shape}, {packed.nbytes / 1e9:.1f} GB -> {args.out}')


if __name__ == '__main__':
    main()
