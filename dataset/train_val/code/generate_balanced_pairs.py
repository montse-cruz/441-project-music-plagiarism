"""Training pairs WITHOUT the register and note-count shortcuts of dataset/train_val.

Problems found in dataset/train_val (see the analysis): no positive pair differs by >= 5
semitones in average pitch while 53 % of the negatives do, and positives have nearly the
same note count while negatives do not. A model can reach AUC ~0.9 on those pairs by looking
at register / density alone, which is exactly wrong for real borrowing (59 % of the test
positives are in another register).

This script rebuilds the pairs from the per-song metadata of train_val (the 20 s melody and
its 5 edited variants) so that, for every song A (split kept as in train_val):

  anchors    2 copies of A's original, each moved to a random register
  positives  8 clips: 4 random edited variants of A + 4 partial-overlap composites
             (5-14 s of A's melody, tempo/rhythm/deletion edits, unrelated filler),
             each moved to its OWN random register
  negatives  8 clips built the same way from a different song B (hard: the most similar
             interval-trigram fingerprint), also in their own random register

Register: every clip is transposed so that its mean pitch is a random value in
[40, 86], independent of the label, so |register difference| carries no information.
Note count: for variant-type negatives, B and its variant are chosen so that the relative
note-count difference matches one drawn from the positives of the same song.
Composites are built identically for positives and negatives.

Output (same layout as the other datasets, features can go in the same feature folder):
  <output>/clips/<split>/<song>/bal_a{0,1}.wav bal_p{0..7}.wav bal_n{0..7}.wav
  <output>/pairs_train.csv, pairs_val.csv   (clip_a, clip_b, label, split, song_a, song_b, method)
The script prints the AUC of |register difference| and |note-count difference| on the result
(should be close to 0.5).

Run from the repo root (needs libfluidsynth):
    python -m dataset.train_val.code.generate_balanced_pairs --output /mnt/data/dataset_balanced
    python -m dataset.train_val.code.generate_balanced_pairs --output /tmp/bal --limit 12     # smoke test
"""

import argparse
import csv
import ctypes.util
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from dataset.train_val.code.generate_hard_pairs import SEED, SOURCE, cosine, compose, make_segment, trigrams
from dataset.train_val.code.generate_train_val_dataset import SAMPLE_RATE, PianoRenderer

VARIANTS = ['transpose', 'tempo', 'rhythm_jitter', 'note_delete', 'crop']
ALL_VERSIONS = ['original'] + VARIANTS
N_VARIANT = 4
N_BORROW = 4
CANDIDATES = 12
REGISTER = (40, 86)
_STATE = {}


def load_songs():
    songs = {}
    for meta in sorted((SOURCE / 'clips').glob('*/*/metadata.json')):
        info = json.loads(meta.read_text())
        songs[info['song_id']] = dict(
            split=info['split'], group=info.get('source_group') or info['song_id'],
            versions={k: [tuple(n) for n in v['notes']] for k, v in info['versions'].items()})
    return songs


def to_register(rng, notes):
    """Transpose a whole clip so its mean pitch is a random value in REGISTER."""
    pitches = [n[0] for n in notes]
    shift = int(round(rng.uniform(*REGISTER) - np.mean(pitches)))
    shift = max(shift, 21 - min(pitches))
    shift = min(shift, 108 - max(pitches))
    return [(p + shift, t, d) for p, t, d in notes]


def stats(notes):
    return float(np.mean([n[0] for n in notes])), len(notes)


def init_worker(library, soundfont):
    _STATE['songs'] = load_songs()
    _STATE['renderer'] = PianoRenderer(library, soundfont)
    _STATE['prints'] = {s: trigrams(v['versions']['original']) for s, v in _STATE['songs'].items()}


def process_song(job):
    song, output = job
    songs, renderer, prints = _STATE['songs'], _STATE['renderer'], _STATE['prints']
    me = songs[song]
    rng = random.Random(f'{SEED}-bal-{song}')
    split = me['split']
    folder = Path(output) / 'clips' / split / song
    folder.mkdir(parents=True, exist_ok=True)
    others = [s for s, v in sorted(songs.items()) if v['split'] == split and v['group'] != me['group']]

    def write(name, notes):
        sf.write(folder / f'{name}.wav', renderer.render([list(n) for n in notes]), SAMPLE_RATE, subtype='PCM_16')
        return f'clips/{split}/{song}/{name}.wav'

    anchors = []
    for k in range(2):
        notes = to_register(rng, me['versions']['original'])
        anchors.append((write(f'bal_a{k}', notes), *stats(notes)))

    def composite(source):
        for _ in range(20):
            made = make_segment(rng, songs[source]['versions']['original'])
            if made is None:
                return None
            filler = rng.choice([s for s in others if s != source and songs[s]['group'] != songs[source]['group']])
            notes, _ = compose(rng, made[0], made[1], songs[filler]['versions']['original'])
            if len(notes) >= 12:
                return to_register(rng, notes)
        return None

    rows = []

    def add(label, name, notes, song_b, method):
        anchor = rng.choice(anchors)
        path = write(name, notes)
        pitch, count = stats(notes)
        rows.append(dict(clip_a=anchor[0], clip_b=path, label=label, split=split, song_a=song, song_b=song_b,
                         method=method, dpitch=abs(anchor[1] - pitch),
                         dnotes=abs(anchor[2] - count), rel_dnotes=abs(anchor[2] - count) / max(anchor[2], count)))

    n_orig = len(me['versions']['original'])

    def rel_diff(count):
        return abs(n_orig - count) / max(n_orig, count)

    rel_variant, rel_borrow = [], []
    for k, version in enumerate(rng.sample(VARIANTS, N_VARIANT)):
        notes = to_register(rng, me['versions'][version])
        add(1, f'bal_p{k}', notes, song, version)
        rel_variant.append(rel_diff(len(notes)))
    for k in range(N_BORROW):
        notes = composite(song)
        if notes:
            add(1, f'bal_p{N_VARIANT + k}', notes, song, 'borrow')
            rel_borrow.append(rel_diff(len(notes)))
    mine = prints[song]
    for k in range(N_VARIANT):
        target = rng.choice(rel_variant)
        pool = [(s, v) for s in rng.sample(others, min(len(others), 150)) for v in ALL_VERSIONS]
        close = sorted(pool, key=lambda sv: abs(rel_diff(len(songs[sv[0]]['versions'][sv[1]])) - target))[:20]
        source, version = max(close, key=lambda sv: cosine(mine, prints[sv[0]]))     # hardest of the matched ones
        add(0, f'bal_n{k}', to_register(rng, songs[source]['versions'][version]), source, 'hard_negative_variant')
    for k in range(N_BORROW):
        target = rng.choice(rel_borrow) if rel_borrow else 0.1
        top = sorted(rng.sample(others, CANDIDATES), key=lambda s: -cosine(mine, prints[s]))[:6]
        options = [(source, composite(source)) for source in rng.choices(top[:3], k=8)]
        options = [(source, notes) for source, notes in options if notes]
        if options:
            source, notes = min(options, key=lambda sn: abs(rel_diff(len(sn[1])) - target))
            add(0, f'bal_n{N_VARIANT + k}', notes, source, 'hard_negative_borrow')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--soundfont', type=Path, default=SOURCE / 'assets' / 'FluidR3_GM.sf2')
    parser.add_argument('--fluidsynth-library', default=ctypes.util.find_library('fluidsynth'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='only the first N songs per split (smoke test)')
    args = parser.parse_args()

    songs = load_songs()
    ids = []
    for split in ('train', 'val'):
        chosen = sorted(s for s, v in songs.items() if v['split'] == split)
        ids += chosen[:args.limit] if args.limit else chosen
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker,
                             initargs=(args.fluidsynth_library, str(args.soundfont.resolve()))) as pool:
        results = list(pool.map(process_song, [(s, str(args.output)) for s in ids], chunksize=4))
    fields = ['clip_a', 'clip_b', 'label', 'split', 'song_a', 'song_b', 'method', 'dpitch', 'dnotes', 'rel_dnotes']
    from sklearn.metrics import roc_auc_score
    for split, name in (('train', 'pairs_train.csv'), ('val', 'pairs_val.csv')):
        rows = [r for rs in results for r in rs if r['split'] == split]
        with (args.output / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        y = [r['label'] for r in rows]
        print(f'{name}: {len(rows)} pairs ({sum(y)} positive) | shortcut check, AUC of a single feature '
              f'(0.5 = none): register diff {roc_auc_score(y, [-r["dpitch"] for r in rows]):.3f}, '
              f'note-count diff {roc_auc_score(y, [-r["dnotes"] for r in rows]):.3f}, '
              f'relative note-count diff {roc_auc_score(y, [-r["rel_dnotes"] for r in rows]):.3f}')


if __name__ == '__main__':
    main()
