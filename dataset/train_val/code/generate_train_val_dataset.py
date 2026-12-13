"""POP909 highest-line highlights -> five MIDI variants -> labeled 20 s WAV pairs.

Python 3.12 dependencies: numpy, scipy, pretty_midi, soundfile.
Install with: python -m pip install numpy scipy pretty_midi soundfile
Requires the FluidSynth shared library and the FluidR3_GM SoundFont.

Run:
    python dataset/train_val/code/generate_train_val_dataset.py --soundfont /path/FluidR3_GM.sf2 \\
        --fluidsynth-library /path/libfluidsynth.dylib --workers 4

Validate existing data without synthesis:
    python dataset/train_val/code/generate_train_val_dataset.py --validate-only

The default output is dataset/train_val. All output paths in CSV are
relative to that folder. A pair row contains clip_a, clip_b, label and split.
Label 1 means same-source synthetic variation, 0 means different source songs.
These labels do not establish legal infringement. No pair-dependent alignment
or pair-dependent recropping is used: each song has one fixed highlight.
"""

import argparse
import ast
from datetime import datetime, timezone
from importlib.metadata import version as package_version
import logging
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as ct
import ctypes.util
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import re
import unicodedata
import xml.etree.ElementTree as ET
from urllib.request import urlopen

import numpy as np
import pretty_midi
from scipy.sparse import csr_matrix
import soundfile as sf

SECONDS = 20.0
SAMPLE_RATE = 24000
SEED = 441
METHODS = ('transpose', 'tempo', 'rhythm_jitter', 'note_delete', 'crop')
POP_URL = 'https://raw.githubusercontent.com/music-x-lab/POP909-Dataset/master/POP909.zip'
SOUNDFONT_SHA = '74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0'
# Accepted only for checksum-verified output from the previous exact script.
LEGACY_CODE_SHA = 'f5501f4f0551bbcff39427f7418639daea314052a7db65f726f68c8c1c0b72ad'
POP_SHA = '32cedcc22585eff9c090791941a0c4e5e6372daa2a11f7b04bd038f941ac32c6'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rng_for(song_id, method):
    seed = int(hashlib.sha256(f'{SEED}/{song_id}/{method}'.encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed)


# [Step 1] Extract a monophonic melody by selecting the highest active note in the MELODY track.
def highest_line(instrument):
    """Skyline over all active notes, including overlapping sustained notes."""
    import heapq
    notes = sorted(instrument.notes, key=lambda n: (n.start, n.pitch, n.end))
    times = sorted({t for n in notes for t in (n.start, n.end)})
    active, cursor, result, last_identity = [], 0, [], None
    for left, right in zip(times, times[1:]):
        while cursor < len(notes) and notes[cursor].start <= left + 1e-9:
            note = notes[cursor]
            heapq.heappush(active, (-note.pitch, cursor, note.end))
            cursor += 1
        while active and active[0][2] <= left + 1e-9:
            heapq.heappop(active)
        if not active or right <= left:
            last_identity = None
            continue
        pitch, identity, _ = active[0]
        if identity == last_identity and result and abs(result[-1][1] + result[-1][2] - left) < 1e-7:
            result[-1][2] = right - result[-1][1]
        else:
            result.append([-pitch, float(left), float(right - left)])
        last_identity = identity
    return result


# [Step 3] Clip notes to the selected window and shift the start time to zero.
def cut(notes, start, length=SECONDS):
    result = []
    for pitch, onset, duration in notes:
        left, right = max(onset, start), min(onset + duration, start + length)
        if right > left + 1e-6:
            result.append([int(pitch), float(left - start), float(right - left)])
    return result


# [Step 2] Encode pitch intervals and rhythm as tokens to compare recurring passages at other positions.
def tokens(notes):
    """Key-independent pitch intervals + adjacent duration ratios."""
    result = []
    for a, b in zip(notes, notes[1:]):
        interval = int(np.clip(b[0] - a[0], -24, 24))
        ratio = int(np.clip(round(2 * math.log2(b[2] / a[2])), -8, 8))
        result.append((interval, ratio))
    return result


# [Step 2] Score 20-second candidates at bar starts using recurrence, rhythm and rests, then select a top candidate.
# [Step 3] Return the notes and timing metadata for the selected 20-second highlight.
def select_highlight(midi, notes):
    end = max(onset + duration for _, onset, duration in notes)
    downbeats = midi.get_downbeats()
    starts = sorted({round(float(t), 6) for t in downbeats if 0 <= t <= end - SECONDS})
    if not starts:
        starts = [0.0]
    windows = [cut(notes, start) for start in starts]
    vocab, rows, cols, values, quality = {}, [], [], [], []
    for index, window in enumerate(windows):
        sequence = tokens(window)
        counts = Counter()
        for n in (1, 2, 3):
            counts.update((n, tuple(sequence[i:i+n])) for i in range(len(sequence) - n + 1))
        for token, count in counts.items():
            column = vocab.setdefault(token, len(vocab))
            rows.append(index)
            cols.append(column)
            values.append(math.sqrt(count) * token[0])
        coverage = sum(n[2] for n in window) / SECONDS
        boundaries = [0.0] + [x for n in window for x in (n[1], n[1] + n[2])] + [SECONDS]
        max_rest = max((b-a for a, b in zip(boundaries[::2], boundaries[1::2])), default=SECONDS)
        pitches = Counter(n[0] for n in window)
        count = max(1, len(window))
        entropy = -sum((v/count) * math.log2(v/count) for v in pitches.values())
        repeated_pitch = sum(a[0] == b[0] for a, b in zip(window, window[1:])) / max(1, len(window)-1)
        rhythms = len({t[1] for t in sequence}) / max(1, min(8, len(sequence)))
        quality.append((coverage, max_rest / SECONDS, min(entropy/3, 1), repeated_pitch, rhythms))
    matrix = csr_matrix((values, (rows, cols)), shape=(len(starts), len(vocab)))
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    normalized = matrix.multiply((1 / np.maximum(norms, 1e-12))[:, None]).tocsr()
    similarities = (normalized @ normalized.T).toarray()
    candidates = []
    for i, start in enumerate(starts):
        # Exclude overlapping windows so a window cannot match its own notes.
        other = [j for j, t in enumerate(starts) if abs(t - start) >= SECONDS]
        matches = sorted(other, key=lambda j: (-similarities[i, j], starts[j]))[:3]
        repetition = float(np.mean([similarities[i, j] for j in matches])) if matches else 0.0
        coverage, rest, entropy, repeated, rhythm = quality[i]
        score = 0.65*repetition + 0.15*coverage + 0.10*entropy + 0.10*rhythm - 0.25*rest - 0.25*repeated
        candidates.append(dict(start_seconds=start, score=score, repetition=repetition,
                               coverage=coverage, longest_rest_fraction=rest,
                               pitch_entropy_score=entropy, repeated_pitch_fraction=repeated,
                               matching_starts_seconds=[starts[j] for j in matches]))
    ranked = sorted(candidates, key=lambda row: (-row['score'], row['start_seconds']))
    top = []
    for candidate in ranked:
        if all(abs(candidate['start_seconds'] - chosen['start_seconds']) >= 10 for chosen in top):
            top.append(candidate)
        if len(top) == 3:
            break
    return windows[starts.index(top[0]['start_seconds'])], dict(
        selected=top[0], top_candidates=top, candidates_evaluated=len(starts),
        method='nonoverlapping interval-rhythm ngram cosine; coverage/entropy/rest penalties',
        automatically_selected=True, human_highlight_verified=False)


# [Step 4] Generate the following five MIDI note transformations from the original highlight.
def variants(song_id, original, full_line, start):
    result = {'original': (original, {})}
    # [Step 4] Transposition: shift every pitch by the same number of semitones.
    rng = rng_for(song_id, 'transpose')
    low, high = min(n[0] for n in original), max(n[0] for n in original)
    shifts = [s for s in range(-4, 5) if s and 0 <= low+s and high+s <= 127]
    if not shifts:
        raise ValueError('No valid nonzero transposition')
    shift = int(rng.choice(shifts))
    result['transpose'] = ([[p+shift, t, d] for p, t, d in original], {'semitones': shift})
    # [Step 4] Tempo change: change playback speed and use neighboring source notes to fill a 20-second window.
    rng = rng_for(song_id, 'tempo')
    factor = float(rng.choice([-1, 1])) * float(rng.uniform(0.04, 0.10)) + 1
    # Obtain enough real neighboring material for an exactly 20 s tempo variant.
    source_window = cut(full_line, start, SECONDS * factor)
    result['tempo'] = ([[p, t/factor, d/factor] for p, t, d in source_window],
                       {'playback_rate': factor, 'source_window_seconds': SECONDS*factor})
    # [Step 4] Rhythm jitter: continuously warp note start and end times while preserving note order.
    rng = rng_for(song_id, 'rhythm_jitter')
    knots = np.linspace(0, SECONDS, 21)
    widths = rng.uniform(0.9, 1.1, 20)
    targets = np.r_[0, np.cumsum(widths)]
    targets *= SECONDS / targets[-1]
    warped = []
    for pitch, onset, duration in original:
        left, right = np.interp([onset, onset+duration], knots, targets)
        warped.append([pitch, float(left), float(right-left)])
    result['rhythm_jitter'] = (warped, {'input_knots': knots.tolist(), 'output_knots': targets.tolist()})
    # [Step 4] Note deletion: remove some interior notes while preserving the first and last notes.
    rng = rng_for(song_id, 'note_delete')
    eligible = np.arange(1, len(original)-1)
    number = min(len(eligible), max(1, round(len(original) * float(rng.uniform(0.05, 0.10)))))
    deleted = sorted(int(x) for x in rng.choice(eligible, number, replace=False))
    result['note_delete'] = ([n for i, n in enumerate(original) if i not in deleted], {'deleted_indices': deleted})
    # [Step 4] Phrase cropping: retain 70–85% of the highlight and expand it to 20 seconds.
    rng = rng_for(song_id, 'crop')
    length = float(rng.uniform(0.70, 0.85) * SECONDS)
    offset = float(rng.uniform(0, SECONDS-length))
    excerpt = cut(original, offset, length)
    scale = SECONDS / length
    result['crop'] = ([[p, t*scale, d*scale] for p, t, d in excerpt],
                     {'crop_start_seconds': offset, 'crop_length_seconds': length,
                      'duration_scale_to_20_seconds': scale})
    return result


# [Step 6] Render every clip as acoustic grand piano using FluidSynth and FluidR3_GM.
# [Step 7] Fix the rendered duration at 20 seconds (480,000 frames at 24 kHz).
class PianoRenderer:
    """Dry, fixed-velocity GM acoustic grand piano through native FluidSynth."""
    def __init__(self, library, soundfont):
        self.lib = ct.CDLL(library)
        signatures = {
            'new_fluid_settings': (ct.c_void_p, []),
            'fluid_settings_setnum': (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.c_double]),
            'fluid_settings_setint': (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.c_int]),
            'new_fluid_synth': (ct.c_void_p, [ct.c_void_p]),
            'fluid_synth_sfload': (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.c_int]),
            'fluid_synth_program_select': (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int]),
            'fluid_synth_all_sounds_off': (ct.c_int, [ct.c_void_p, ct.c_int]),
            'fluid_synth_noteon': (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]),
            'fluid_synth_noteoff': (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int]),
            'fluid_synth_write_float': (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int,
                                                 ct.c_void_p, ct.c_int, ct.c_int]),
        }
        for name, (restype, argtypes) in signatures.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = restype, argtypes
        self.settings = self.lib.new_fluid_settings()
        self.lib.fluid_settings_setnum(self.settings, b'synth.sample-rate', SAMPLE_RATE)
        self.lib.fluid_settings_setnum(self.settings, b'synth.gain', 0.4)
        for name, value in [('synth.reverb.active', 0), ('synth.chorus.active', 0), ('synth.cpu-cores', 1)]:
            self.lib.fluid_settings_setint(self.settings, name.encode(), value)
        self.synth = self.lib.new_fluid_synth(self.settings)
        self.font = self.lib.fluid_synth_sfload(self.synth, os.fsencode(soundfont), 1)
        if self.font < 0 or self.lib.fluid_synth_program_select(self.synth, 0, self.font, 0, 0) != 0:
            raise RuntimeError('Cannot load FluidR3_GM acoustic piano preset')

    def render(self, notes):
        self.lib.fluid_synth_all_sounds_off(self.synth, 0)
        size = round(SECONDS * SAMPLE_RATE)
        stereo = np.zeros((size, 2), dtype=np.float32)
        events = []
        for pitch, onset, duration in notes:
            left, right = round(onset*SAMPLE_RATE), min(size, round((onset+duration)*SAMPLE_RATE))
            if right > left and left < size:
                events.extend([(left, 1, pitch), (right, 0, pitch)])
        events.sort()
        cursor = 0
        for position, on, pitch in events + [(size, 0, -1)]:
            if position > cursor:
                pointer = stereo.ctypes.data + cursor * 8
                if self.lib.fluid_synth_write_float(self.synth, position-cursor, pointer, 0, 2, pointer, 1, 2) != 0:
                    raise RuntimeError('FluidSynth rendering failed')
                cursor = position
            if pitch >= 0:
                if on:
                    self.lib.fluid_synth_noteon(self.synth, 0, pitch, 90)
                else:
                    self.lib.fluid_synth_noteoff(self.synth, 0, pitch)
        mono = stereo.mean(axis=1)
        if not np.isfinite(mono).all() or np.max(np.abs(mono)) <= 1e-6:
            raise ValueError('Nonfinite or silent audio')
        if np.max(np.abs(mono)) >= 1:
            raise ValueError('Audio clipping detected')
        return mono


_RENDERER = None


def initialize_worker(library, soundfont):
    global _RENDERER
    _RENDERER = PianoRenderer(library, soundfont)


# [Steps 1–6] Extract the melody, select a highlight, create variants and save MIDI/WAV files for one song.
def process_song(job):
    song_id, raw, split, output, fingerprint = job
    destination = Path(output) / 'clips' / split / song_id
    marker = destination / 'metadata.json'
    if marker.exists():
        info = json.loads(marker.read_text())
        legacy = hashlib.sha256((LEGACY_CODE_SHA+SOUNDFONT_SHA+POP_SHA).encode()).hexdigest()
        if info['fingerprint'] not in {fingerprint, legacy}:
            raise ValueError(f'Settings changed for {song_id}; use a new output folder')
        if all((destination/name).exists() and digest(destination/name) == value
               for name, value in info['sha256'].items()):
            info['fingerprint'] = fingerprint
            return info
    midi = pretty_midi.PrettyMIDI(io.BytesIO(raw))
    # [Step 1] Select the non-drum track named MELODY.
    tracks = [inst for inst in midi.instruments if inst.name.strip().upper() == 'MELODY' and not inst.is_drum]
    if len(tracks) != 1:
        raise ValueError(f'{song_id}: expected exactly one MELODY track')
    line = highest_line(tracks[0])
    # [Steps 2–3] Select a representative passage using recurrence and rhythm, then extract 20 seconds of notes.
    original, selection = select_highlight(midi, line)
    if len(original) < 8:
        raise ValueError(f'{song_id}: selected highlight has fewer than 8 notes')
    versions = variants(song_id, original, line, selection['selected']['start_seconds'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{song_id}-', dir=destination.parent))
    try:
        hashes = {}
        for name, (notes, parameters) in versions.items():
            assert all(0 <= p <= 127 and 0 <= t < SECONDS and d > 0 and t+d <= SECONDS+1e-7 for p, t, d in notes)
            assert all(a[1]+a[2] <= b[1]+1e-7 for a, b in zip(notes, notes[1:]))
            instrument = pretty_midi.Instrument(0, name='MELODY')
            instrument.notes = [pretty_midi.Note(90, int(p), float(t), min(SECONDS, float(t+d))) for p, t, d in notes]
            clip_midi = pretty_midi.PrettyMIDI(initial_tempo=120)
            clip_midi.instruments.append(instrument)
            clip_midi.write(str(staging / f'{name}.mid'))
            wave_path = staging / f'{name}.wav'
            # [Step 6] Save the original and five variants as WAV files using the same piano sound.
            sf.write(wave_path, _RENDERER.render(notes), SAMPLE_RATE, subtype='PCM_16')
            # [Step 7] Verify that each saved WAV is exactly 20 seconds, 24 kHz and mono.
            header = sf.info(wave_path)
            assert header.frames == 480000 and header.samplerate == SAMPLE_RATE and header.channels == 1
            versions[name] = dict(notes=notes, parameters=parameters)
            hashes[f'{name}.wav'] = digest(wave_path)
            hashes[f'{name}.mid'] = digest(staging / f'{name}.mid')
        info = dict(song_id=song_id, split=split, fingerprint=fingerprint, source_midi_sha256=hashlib.sha256(raw).hexdigest(),
                    highlight=selection, versions=versions, sha256=hashes,
                    source_member=f'POP909/{song_id[4:]}/{song_id[4:]}.mid')
        write_json(staging / 'metadata.json', info)
        if destination.exists():
            raise RuntimeError(f'Incomplete existing song folder requires inspection: {destination}')
        staging.rename(destination)
        return info
    finally:
        if staging.exists():
            shutil.rmtree(staging)



# [Steps 5 and 7] Group arrangements of the same composition for negative pairing and dataset splitting.
def composition_groups(archive, members):
    """Group title variants conservatively using the supplied POP909 index."""
    namespace = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(io.BytesIO(archive.read('POP909/index.xlsx'))) as index:
        rows = ET.fromstring(index.read('xl/worksheets/sheet1.xml')).findall('m:sheetData/m:row', namespace)
        titles = {}
        for row in rows[1:]:
            values = {re.sub(r'\d', '', cell.attrib['r']): ''.join(cell.itertext()) for cell in row}
            titles['pop_' + values['A']] = values['B']
    def normalize(title):
        return ''.join(c for c in unicodedata.normalize('NFKC', title).casefold() if c.isalnum())
    known = {normalize(title) for title in titles.values()}
    groups = {}
    for member in members:
        song_id = 'pop_' + Path(member).stem
        title = titles[song_id]
        base = re.split(r'\s+DJ|[（(]', title, flags=re.I)[0]
        groups[song_id] = normalize(base) if normalize(base) in known else normalize(title)
    return groups


# [Step 5] Label original/own-variant pairs as 1 and different-composition pairs as 0.
# [Step 7] Verify a 1:1 positive-to-negative ratio in each split and save the pair CSV files.
def build_pairs(records, output):
    pairs, manifest = [], []
    for split in ('train', 'val'):
        songs = sorted((r for r in records if r['split'] == split), key=lambda r: r['song_id'])
        if len(songs) < 13:
            raise ValueError('Each split needs at least thirteen original songs for five unique negatives per anchor')
        ring = list(np.random.default_rng(SEED).permutation([r['song_id'] for r in songs]))
        positions = {song_id: i for i, song_id in enumerate(ring)}
        source_groups = {r['song_id']: r['source_group'] for r in songs}
        used = set()
        for record in songs:
            song_id = record['song_id']
            original = f'clips/{split}/{song_id}/original.wav'
            # [Step 5] Pair each original with its five variants as positive examples (label 1).
            for method in METHODS:
                pairs.append(dict(clip_a=original, clip_b=f'clips/{split}/{song_id}/{method}.wav', label=1,
                                  split=split, song_a=song_id, song_b=song_id, method=method))
            # Forward half-ring offsets cannot create reversed duplicate pairs.
            # Skip alternate arrangements of the same composition.
            # [Step 5] Pair each original with five other compositions as negatives (label 0), excluding its arrangements.
            chosen = 0
            for offset in range(1, (len(ring)-1)//2 + 1):
                other = str(ring[(positions[song_id] + offset) % len(ring)])
                if source_groups[song_id] == source_groups[other]:
                    continue
                key = tuple(sorted((song_id, other)))
                assert key not in used
                used.add(key)
                pairs.append(dict(clip_a=original, clip_b=f'clips/{split}/{other}/original.wav', label=0,
                                  split=split, song_a=song_id, song_b=other, method='different_song'))
                chosen += 1
                if chosen == 5:
                    break
            assert chosen == 5
            for version in ('original', *METHODS):
                path = f'clips/{split}/{song_id}/{version}.wav'
                manifest.append(dict(clip=path, song_id=song_id, split=split, version=version,
                                     seconds=SECONDS, sample_rate=SAMPLE_RATE, channels=1, source_group=record['source_group']))
    fields = ['clip_a', 'clip_b', 'label', 'split', 'song_a', 'song_b', 'method']
    for split in ('train', 'val'):
        rows = [p for p in pairs if p['split'] == split]
        # [Step 7] Verify equal numbers of positive and negative examples in both train and validation splits.
        assert Counter(p['label'] for p in rows)[0] == Counter(p['label'] for p in rows)[1]
        for p in rows:
            assert (p['song_a'] == p['song_b']) == bool(p['label'])
            assert all((output/p[k]).exists() for k in ('clip_a', 'clip_b'))
        order = np.random.default_rng(SEED).permutation(len(rows))
        write_csv(output/f'pairs_{split}.csv', fields, [rows[i] for i in order])
    write_csv(output/'pairs.csv', fields, pairs)
    write_csv(output/'clips.csv', list(manifest[0]), manifest)
    return pairs, manifest



def audio_fingerprint(soundfont):
    """Hash audio-producing code, parameters and assets, excluding logging/CSV code.

    AST hashing ignores comments and formatting. An extraction, augmentation or
    synthesis algorithm change still invalidates cached audio. The previous
    script's exact hash is accepted only after every stored file passes SHA-256.
    """
    names = {'rng_for', 'highest_line', 'cut', 'tokens', 'select_highlight',
             'variants', 'PianoRenderer', 'initialize_worker'}
    tree = ast.parse(Path(__file__).read_text())
    implementation = {node.name: ast.dump(node, include_attributes=False)
                      for node in tree.body
                      if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names}
    configuration = dict(seconds=SECONDS, sample_rate=SAMPLE_RATE, seed=SEED,
                         methods=METHODS, source_sha256=POP_SHA,
                         soundfont_sha256=digest(soundfont), implementation=implementation)
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()


# [Step 7] Validate WAV duration/format, file integrity, pair labels/balance and composition-level splitting.
def validate_dataset(output):
    """Independently verify all audio, labels, splits, indexes and file checksums.

    This checks technical consistency. The highlight ranking and same-source
    labels have not been verified through a human listening study.
    """
    with (output/'clips.csv').open() as stream:
        clips = list(csv.DictReader(stream))
    with (output/'pairs.csv').open() as stream:
        pairs = list(csv.DictReader(stream))
    records = [json.loads(path.read_text()) for path in sorted(output.glob('clips/*/*/metadata.json'))]
    expected_songs = json.loads((output/'dataset_summary.json').read_text())['original_songs']
    assert len(records) == expected_songs
    assert len(clips) == expected_songs*6 and len(pairs) == expected_songs*10
    by_clip = {row['clip']: row for row in clips}
    assert len(by_clip) == len(clips)
    split_songs, split_groups = {}, {}
    for row in clips:
        path = output/row['clip']
        assert path.resolve().is_relative_to(output.resolve())
        header = sf.info(path)
        assert header.frames == round(SECONDS*SAMPLE_RATE)
        assert header.samplerate == SAMPLE_RATE and header.channels == 1 and header.subtype == 'PCM_16'
        split_songs.setdefault(row['split'], set()).add(row['song_id'])
        split_groups.setdefault(row['split'], set()).add(row['source_group'])
    assert not split_songs['train'] & split_songs['val']
    assert not split_groups['train'] & split_groups['val']
    seen, labels, per_anchor = set(), Counter(), Counter()
    for row in pairs:
        a, b = by_clip[row['clip_a']], by_clip[row['clip_b']]
        assert a['split'] == b['split'] == row['split']
        assert row['label'] in {'0', '1'}
        assert (a['song_id'] == b['song_id']) == (row['label'] == '1')
        if row['label'] == '0':
            assert a['source_group'] != b['source_group']
        identity = tuple(sorted((row['clip_a'], row['clip_b'])))
        assert identity not in seen
        seen.add(identity)
        labels[(row['split'], row['label'])] += 1
        per_anchor[(row['song_a'], row['label'])] += 1
    assert len(per_anchor) == expected_songs*2 and set(per_anchor.values()) == {5}
    for split in ('train', 'val'):
        assert labels[(split, '0')] == labels[(split, '1')]
        with (output/f'pairs_{split}.csv').open() as stream:
            subset = list(csv.DictReader(stream))
        fields = list(pairs[0])
        canonical = lambda rows: Counter(tuple(row[key] for key in fields) for row in rows)
        assert canonical(subset) == canonical([row for row in pairs if row['split'] == split])
    audio_hashes, verified_files, coverages = {}, 0, []
    for record in records:
        folder = output/'clips'/record['split']/record['song_id']
        assert record['highlight']['selected'] == record['highlight']['top_candidates'][0]
        assert 1 <= len(record['highlight']['top_candidates']) <= 3
        assert set(record['versions']) == {'original', *METHODS}
        coverages.append(record['highlight']['selected']['coverage'])
        for name, expected in record['sha256'].items():
            assert digest(folder/name) == expected
            verified_files += 1
        identity = record['sha256']['original.wav']
        audio_hashes.setdefault(identity, []).append((record['song_id'], record['source_group'], record['split']))
    duplicates = [rows for rows in audio_hashes.values() if len(rows) > 1]
    assert all(len({r[1] for r in rows}) == len({r[2] for r in rows}) == 1 for rows in duplicates)
    report = dict(status='passed', source_midi_entries=expected_songs,
                  composition_groups=len(set(r['source_group'] for r in records)),
                  wav_files=len(clips), midi_files=len(clips), pairs=len(pairs),
                  label_counts={f'{split}_label{label}': n for (split, label), n in labels.items()},
                  split_songs={split: len(ids) for split, ids in split_songs.items()},
                  audio_frames=round(SECONDS*SAMPLE_RATE), sample_rate=SAMPLE_RATE,
                  duration_seconds=SECONDS, verified_sha256_files=verified_files,
                  pair_duplicates=0, known_identical_highlights_grouped=duplicates,
                  cross_split_composition_overlap=0, negative_same_composition_pairs=0,
                  human_highlight_audit=False,
                  highlight_coverage_quantiles=np.quantile(coverages, [0, .25, .5, .75, 1]).tolist())
    write_json(output/'validation_report.json', report)
    logging.info('Validation passed: %s', json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--pop-zip', type=Path)
    parser.add_argument('--soundfont', type=Path, help='Defaults to OUTPUT/assets/FluidR3_GM.sf2')
    parser.add_argument('--validate-only', action='store_true', help='Verify existing files without generating audio')
    parser.add_argument('--fluidsynth-library', default=ctypes.util.find_library('fluidsynth'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Use at least 65 songs for a smoke test')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output/'.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                            handlers=[logging.StreamHandler(), logging.FileHandler(output/'generation.log')],
                            force=True)
        if args.validate_only:
            validate_dataset(output)
            return
        if not args.fluidsynth_library:
            parser.error('FluidSynth shared library was not found; provide --fluidsynth-library')
        args.soundfont = args.soundfont or output/'assets'/'FluidR3_GM.sf2'
        assets = output/'assets'
        assets.mkdir(exist_ok=True)
        source = args.pop_zip or assets/'POP909.zip'
        if not source.exists():
            with urlopen(POP_URL, timeout=120) as response, source.open('wb') as stream:
                shutil.copyfileobj(response, stream)
        if digest(source) != POP_SHA:
            raise ValueError('Unexpected POP909 archive checksum')
        if digest(args.soundfont) != SOUNDFONT_SHA:
            raise ValueError('Expected the verified FluidR3_GM SoundFont from fluid-soundfont-gm 3.1-5.3')
        fingerprint = audio_fingerprint(args.soundfont)
        write_json(output/'run_manifest.json', dict(
            started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
            python_executable=sys.executable, script_sha256=digest(Path(__file__)),
            audio_fingerprint=fingerprint, soundfont_path=str(args.soundfont.resolve()),
            fluidsynth_library=args.fluidsynth_library, workers=args.workers, seed=SEED,
            package_versions={name: package_version(name) for name in ('numpy', 'scipy', 'pretty_midi', 'soundfile')},
            library_search_path=os.environ.get('DYLD_FALLBACK_LIBRARY_PATH', '')))
        with zipfile.ZipFile(source) as archive:
            members = [f'POP909/{i:03d}/{i:03d}.mid' for i in range(1, 910)]
            if args.limit:
                if args.limit < 65:
                    parser.error('--limit must be at least 65 for balanced unique pairs in both splits')
                members = members[:args.limit]
            ids = np.array([f'pop_{Path(m).stem}' for m in members])
            shuffled = np.random.default_rng(SEED).permutation(ids)
            validation = set(shuffled[:max(13, round(0.2*len(ids)))])
            song_groups = composition_groups(archive, members)
            validation_groups = {song_groups[str(song_id)] for song_id in validation}
            validation = {song_id for song_id, group in song_groups.items() if group in validation_groups}
            jobs = [(str(i), archive.read(m), 'val' if i in validation else 'train', str(output), fingerprint)
                    for i, m in zip(ids, members)]
        status = dict(status='running', requested_songs=len(jobs), completed_songs=0, errors=[])
        write_json(output/'build_status.json', status)
        records = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                 initargs=(args.fluidsynth_library, str(args.soundfont.resolve()))) as executor:
            tasks = {executor.submit(process_song, job): job[0] for job in jobs}
            for future in as_completed(tasks):
                try:
                    record = future.result()
                    record['source_group'] = song_groups[record['song_id']]
                    write_json(output/'clips'/record['split']/record['song_id']/'metadata.json', record)
                    records.append(record)
                except Exception as error:
                    status['errors'].append(dict(song_id=tasks[future], error=repr(error)))
                status['completed_songs'] = len(records)
                write_json(output/'build_status.json', status)
                logging.info('%s/%s complete; errors=%s', len(records), len(jobs), len(status['errors']))
        if status['errors']:
            status['status'] = 'failed'
            write_json(output/'build_status.json', status)
            raise RuntimeError('See build_status.json for failed songs')
        records.sort(key=lambda r:r['song_id'])
        pairs, clips = build_pairs(records, output)
        rows = [dict(song_id=r['song_id'], split=r['split'], **r['highlight']['selected']) for r in records]
        write_csv(output/'highlights.csv', list(rows[0]), rows)
        summary = dict(status='complete', original_songs=len(records), clips=len(clips), pairs=len(pairs),
                       label_counts=dict(Counter(p['label'] for p in pairs)),
                       clip_seconds=SECONDS, sample_rate=SAMPLE_RATE, instrument='GM program 0 acoustic grand piano',
                       soundfont='FluidR3_GM', soundfont_sha256=digest(args.soundfont),
                       source_url=POP_URL, source_archive_sha256=POP_SHA, seed=SEED,
                       split_counts=dict(Counter(r['split'] for r in records)),
                       highlight_selection='Automatic repetition/quality heuristic; no human highlight audit',
                       crop_policy='Retain 70-85 percent of highlight and linearly expand to 20 seconds',
                       tempo_policy='Use neighboring source melody for a full 20-second output at changed tempo',
                       negative_policy='Five different-composition original clips per anchor within split; unordered duplicates excluded',
                       composition_groups=len(set(song_groups.values())),
                       duplicate_arrangements_grouped=[sorted(k for k,v in song_groups.items() if v==g) for g in set(song_groups.values()) if sum(v==g for v in song_groups.values())>1],
                       label_caveat='Synthetic same-source/different-source labels; no legal or human similarity verification')
        write_json(output/'dataset_summary.json', summary)
        try:
            validate_dataset(output)
        except Exception as error:
            status['status'] = 'failed'
            status['errors'].append(dict(stage='validation', error=repr(error)))
            write_json(output/'build_status.json', status)
            raise
        status['status']='complete'
        write_json(output/'build_status.json', status)
        logging.info('Build complete: %s', json.dumps(summary))


if __name__ == '__main__':
    main()
