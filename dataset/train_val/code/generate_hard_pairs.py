"""Harder training pairs that look more like the real melody-borrowing test set.

dataset/train_val has one kind of positive: the whole 20 s melody with ONE small edit
(<=4 semitones, +-4-10 % tempo, ...). Real borrowing (dataset/test/) is different: only a few
seconds are shared, the key can differ by any amount, several things change at once, and
the "hard" negatives are the most similar of several unrelated songs.

For every song A (split kept as in train_val) this script writes new 20 s clips and pairs

  positive  (label 1): clip_a = A's original clip, clip_b = a segment of A's melody
            (5-14 s) transposed by -12..+12 semitones, tempo-scaled (0.85-1.15), with
            optional note deletion and rhythm jitter, placed at a random position and
            surrounded by filler melody taken from an unrelated third song.
  hard negative (label 0): the same construction, but the segment comes from song B,
            the most similar (interval-trigram cosine) of 6 unrelated candidate songs.
            Positives and negatives therefore share the same clip structure, so the
            filler cannot give the label away.

Everything is rendered with the same FluidSynth acoustic piano as the original dataset
(reusing its PianoRenderer). The source clips and metadata are read from
dataset/train_val/clips; nothing there is modified. New files go to --output
(clips/<split>/<song>/hard_pos<k>.wav / hard_neg<k>.wav plus pairs_train.csv and
pairs_val.csv in the same column format as train_val). Because the layout matches,
src.MRT_features can write the new features into the SAME feature folder as the old ones.

Run from the repo root (needs libfluidsynth, e.g. apt install libfluidsynth3):
    python -m dataset.train_val.code.generate_hard_pairs --output /mnt/data/dataset_hard
    python -m dataset.train_val.code.generate_hard_pairs --output /tmp/hard_test --limit 12   # smoke test
"""

import argparse
import csv
import ctypes.util
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from dataset.train_val.code.generate_train_val_dataset import SAMPLE_RATE, SECONDS, PianoRenderer

SOURCE = Path(__file__).resolve().parents[1]
SEED = 441
POS_PER_SONG = 4
NEG_PER_SONG = 4
CANDIDATES = 6
MIN_NOTE = 0.03          # shortest note we keep (seconds)

_STATE = {}


def load_songs():
    """song id -> dict(split, notes, group) for every clip folder of the source dataset."""
    songs = {}
    for meta in sorted((SOURCE / 'clips').glob('*/*/metadata.json')):
        info = json.loads(meta.read_text())
        songs[info['song_id']] = dict(split=info['split'], group=info.get('source_group') or info['song_id'],
                                      notes=[tuple(n) for n in info['versions']['original']['notes']])
    return songs


def trigrams(notes):
    """Transposition-invariant fingerprint: counts of consecutive interval triples."""
    intervals = np.diff([n[0] for n in notes])
    return Counter(zip(intervals[:-2], intervals[1:-1], intervals[2:]))


def cosine(a, b):
    num = sum(v * b.get(k, 0) for k, v in a.items())
    den = np.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return num / den if den else 0.0


def make_segment(rng, notes):
    """Cut a random 5-14 s window with enough notes, edit it, return (notes, length)."""
    length = rng.uniform(5.0, 14.0)
    for _ in range(30):
        start = rng.uniform(0, SECONDS - length)
        seg = [(p, t - start, min(d, start + length - t)) for p, t, d in notes
               if start <= t < start + length and min(d, start + length - t) >= MIN_NOTE]
        if len(seg) >= 6:
            break
    else:
        return None
    # Transposition by any amount in -12..12 (kept inside the MIDI range).
    low, high = min(n[0] for n in seg), max(n[0] for n in seg)
    shifts = [s for s in range(-12, 13) if 0 <= low + s and high + s <= 127]
    shift = rng.choice(shifts)
    seg = [(p + shift, t, d) for p, t, d in seg]
    # Tempo change of the segment.
    factor = rng.uniform(0.85, 1.15)
    seg = [(p, t / factor, d / factor) for p, t, d in seg]
    length /= factor
    # Rhythm jitter: smooth random warp of the time axis (order preserved).
    if rng.random() < 0.5:
        knots = np.linspace(0, length, 6)
        targets = np.r_[0, np.cumsum([rng.uniform(0.9, 1.1) for _ in range(5)])]
        targets *= length / targets[-1]
        seg = [(p, *(lambda a, b: (float(a), float(b - a)))(*np.interp([t, t + d], knots, targets)))
               for p, t, d in seg]
    # Delete up to 10 % of the interior notes.
    if rng.random() < 0.5 and len(seg) > 8:
        drop = set(rng.sample(range(1, len(seg) - 1), max(1, int(len(seg) * rng.uniform(0.03, 0.10)))))
        seg = [n for i, n in enumerate(seg) if i not in drop]
    return seg, length, shift, factor


def compose(rng, seg_notes, seg_len, filler_notes):
    """Place the segment at a random position and fill the rest of 20 s with filler melody."""
    pos = rng.uniform(0, max(0.0, SECONDS - seg_len))
    end = pos + seg_len
    out = [(p, t + pos, d) for p, t, d in seg_notes]
    low, high = min(n[0] for n in filler_notes), max(n[0] for n in filler_notes)
    shifts = [s for s in range(-12, 13) if 0 <= low + s and high + s <= 127]
    shift = rng.choice(shifts)
    for p, t, d in filler_notes:
        if t + d <= pos:
            out.append((p + shift, t, d))
        elif t >= end:
            out.append((p + shift, t, d))
        elif t < pos and pos - t >= MIN_NOTE:        # note crossing the segment start: truncate
            out.append((p + shift, t, pos - t))
    out = sorted((n for n in out if n[2] >= MIN_NOTE and n[1] + n[2] <= SECONDS + 1e-7), key=lambda n: n[1])
    # Keep the melody monophonic: truncate any note that runs into the next one.
    fixed = []
    for i, (p, t, d) in enumerate(out):
        if i + 1 < len(out):
            d = min(d, out[i + 1][1] - t)
        if d >= MIN_NOTE:
            fixed.append((p, t, d))
    return fixed, pos


def init_worker(library, soundfont):
    _STATE['songs'] = load_songs()
    _STATE['renderer'] = PianoRenderer(library, soundfont)
    _STATE['prints'] = {s: trigrams(v['notes']) for s, v in _STATE['songs'].items()}


def process_song(job):
    song, output = job
    songs, renderer, prints = _STATE['songs'], _STATE['renderer'], _STATE['prints']
    me = songs[song]
    rng = random.Random(f'{SEED}-{song}')
    others = [s for s, v in sorted(songs.items()) if v['split'] == me['split'] and v['group'] != me['group']]
    folder = Path(output) / 'clips' / me['split'] / song
    folder.mkdir(parents=True, exist_ok=True)
    rows = []

    def build(kind, k, source):
        for _ in range(20):
            made = make_segment(rng, songs[source]['notes'])
            if made is None:
                return None
            seg, length, shift, factor = made
            filler = rng.choice([s for s in others if s != source and songs[s]['group'] != songs[source]['group']])
            notes, pos = compose(rng, seg, length, songs[filler]['notes'])
            if len(notes) >= 12:
                name = f'hard_{kind}{k}'
                audio = renderer.render([list(n) for n in notes])
                sf.write(folder / f'{name}.wav', audio, SAMPLE_RATE, subtype='PCM_16')
                return name
        return None

    anchor = f'clips/{me["split"]}/{song}/original.wav'
    for k in range(POS_PER_SONG):
        name = build('pos', k, song)
        if name:
            rows.append(dict(clip_a=anchor, clip_b=f'clips/{me["split"]}/{song}/{name}.wav', label=1,
                             split=me['split'], song_a=song, song_b=song, method='borrow'))
    mine = prints[song]
    for k in range(NEG_PER_SONG):
        candidates = rng.sample(others, CANDIDATES)
        source = max(candidates, key=lambda s: cosine(mine, prints[s]))
        name = build('neg', k, source)
        if name:
            rows.append(dict(clip_a=anchor, clip_b=f'clips/{me["split"]}/{song}/{name}.wav', label=0,
                             split=me['split'], song_a=song, song_b=source, method='hard_negative'))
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
    jobs = [(s, str(args.output)) for s in ids]
    with ProcessPoolExecutor(args.workers, initializer=init_worker,
                             initargs=(args.fluidsynth_library, str(args.soundfont.resolve()))) as pool:
        results = list(pool.map(process_song, jobs, chunksize=4))
    fields = ['clip_a', 'clip_b', 'label', 'split', 'song_a', 'song_b', 'method']
    for split, name in (('train', 'pairs_train.csv'), ('val', 'pairs_val.csv')):
        rows = [r for rs in results for r in rs if r['split'] == split]
        with (args.output / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f'{name}: {len(rows)} pairs ({sum(r["label"] for r in rows)} positive)')


if __name__ == '__main__':
    main()
