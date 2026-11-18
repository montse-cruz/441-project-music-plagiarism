"""Build five MelodySim-style audio variants per Slakh/POP909 source.

Install the author's separate augmentation requirements before running this module.
The pipeline is pinned to UPSTREAM_COMMIT. Native FluidSynth and an extracted
Musyng SoundFont are required. Musyng Kite is the explicitly selected substitute
for the lost historical Musyng asset. This recreates the published method using
its current implementation, not the historical three random realizations.

Example (from the repository root)::

    python -m src.data --workspace data/build --output data/processed/melodysim5 \\
        --soundfont /absolute/path/Musyng_Kite.sf2 --workers 2

Output retains original/0.wav and version_0/0.wav through version_4/0.wav,
MIDI events, per-track operation plans, source checksums, clip time mappings,
source-piece splits, and CSV pair/triplet indexes. Labels use 1=similar,
0=different (the paper's classifier uses the opposite dissimilarity convention).
No court-ruling labels are inferred. These are training/development data.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen
import zipfile

UPSTREAM_URL = 'https://github.com/AMAAI-Lab/MelodySim.git'
UPSTREAM_COMMIT = '6caa9335c38839eaabcb6238546fc95117cb2b21'
SLAKH_URL = ('https://huggingface.co/datasets/projectlosangeles/Slakh2100/'
             'resolve/main/slakh2100_redux-mix_midis_only.tar.gz')
POP_URL = 'https://raw.githubusercontent.com/music-x-lab/POP909-Dataset/master/POP909.zip'
ARCHIVE_HASHES = {
    'slakh_midis.tar.gz': 'ecab00007eeb88ee8d347b4f4d96cf25ce36771ff3a627818c5d302265b0a607',
    'POP909.zip': '32cedcc22585eff9c090791941a0c4e5e6372daa2a11f7b04bd038f941ac32c6',
}
NUM_VARIANTS = 5
SEED = 441


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination):
    """Write downloads atomically so interrupted archives can be retried."""
    destination = Path(destination)
    if destination.exists():
        if sha256(destination) != ARCHIVE_HASHES[destination.name]:
            raise ValueError(f'Source archive checksum mismatch: {destination}')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + '.partial')
    with urlopen(url, timeout=120) as response, pending.open('wb') as stream:
        shutil.copyfileobj(response, stream)
    if sha256(pending) != ARCHIVE_HASHES[destination.name]:
        raise ValueError(f'Downloaded source archive checksum mismatch: {pending}')
    pending.replace(destination)
    return destination


def upstream_checkout(workspace):
    path = workspace / 'MelodySim'
    if not (path / '.git').exists():
        subprocess.run(['git', 'clone', UPSTREAM_URL, str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'checkout', '--detach', UPSTREAM_COMMIT], check=True)
    current = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if current != UPSTREAM_COMMIT:
        raise RuntimeError('Unexpected upstream implementation revision')
    if subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Upstream checkout has local modifications')
    return path


def write_csv(path, columns, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def prepare_sources(workspace):
    """Use all 1,710 non-omitted Slakh-redux MIDI plus 909 canonical POP909."""
    root = workspace / 'input'
    root.mkdir(exist_ok=True)
    sources = []
    slakh = download(SLAKH_URL, workspace / 'downloads' / 'slakh_midis.tar.gz')
    with tarfile.open(slakh, 'r|gz') as archive:
        for entry in archive:
            parts = Path(entry.name).parts
            if not entry.isfile() or parts[-1] != 'all_src.mid' or parts[-3] == 'omitted':
                continue
            split, track = parts[-3:-1]
            if split not in {'train', 'validation', 'test'}:
                continue
            song_id = 'slakh_' + track
            folder = root / split / song_id
            folder.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as stream:
                raw = stream.read()
            (folder / 'all_src.mid').write_bytes(raw)
            sources.append(dict(song_id=song_id, corpus='Slakh2100-redux', split=split,
                                source_url=SLAKH_URL, archive_member=entry.name,
                                midi_sha256=hashlib.sha256(raw).hexdigest()))
    pop = download(POP_URL, workspace / 'downloads' / 'POP909.zip')
    pop_members = []
    with zipfile.ZipFile(pop) as archive:
        for member in sorted(archive.namelist()):
            match = re.fullmatch(r'POP909/(\d{3})/\1\.mid', member)
            if match:
                pop_members.append((member, match[1]))
        ids = [index for _, index in pop_members]
        random.Random(SEED).shuffle(ids)
        validation = set(ids[:round(len(ids) * 0.2)])
        for member, index in pop_members:
            song_id = 'pop_' + index
            split = 'validation' if index in validation else 'train'
            folder = root / split / song_id
            folder.mkdir(parents=True, exist_ok=True)
            raw = archive.read(member)
            (folder / 'all_src.mid').write_bytes(raw)
            sources.append(dict(song_id=song_id, corpus='POP909', split=split,
                                source_url=POP_URL, archive_member=member,
                                midi_sha256=hashlib.sha256(raw).hexdigest()))
    sources.sort(key=lambda source: (source['split'], source['song_id']))
    if sum(s['corpus'] == 'Slakh2100-redux' for s in sources) != 1710 or len(pop_members) != 909:
        raise ValueError('Source archive population changed; inspect sources before generation')
    split_hashes = {}
    for source in sources:
        previous = split_hashes.setdefault(source['midi_sha256'], source['split'])
        if previous != source['split']:
            raise ValueError('Identical MIDI appears in multiple splits')
    write_csv(workspace / 'sources.csv', list(sources[0]), sources)
    return root, sources


def build_indexes(output, sources):
    """Index aligned segment pairs and same-split inter-song negatives."""
    groups = {}
    manifest_rows = []
    for source in sources:
        directory = output / source['split'] / source['song_id']
        path = directory / 'transformations.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing generated source: {source["song_id"]}')
        info = json.loads(path.read_text())
        versions = info['versions']
        expected = {'original'} | {f'version_{i}' for i in range(NUM_VARIANTS)}
        if set(versions) != expected or info['status'] != 'complete':
            raise ValueError(f'Incomplete source: {source["song_id"]}')
        clips = {}
        for version in sorted(versions):
            files = sorted((directory / version).glob('*.wav'), key=lambda p: int(p.stem))
            if not files:
                raise ValueError(f'Empty audio version: {directory / version}')
            clips[version] = {int(p.stem): p.relative_to(output).as_posix() for p in files}
            for segment, relative in clips[version].items():
                manifest_rows.append(dict(song_id=source['song_id'], corpus=source['corpus'],
                                          split=source['split'], version=version,
                                          segment=segment, audio_path=relative))
        groups.setdefault(source['split'], []).append((source['song_id'], clips))
    write_csv(output / 'clips.csv', list(manifest_rows[0]), manifest_rows)
    rng = random.Random(SEED)
    for split, songs in groups.items():
        rows, triplets = [], []
        for song_index, (song_id, clips) in enumerate(songs):
            other_indices = [i for i in range(len(songs)) if i != song_index]
            if not other_indices:
                raise ValueError(f'Split {split} needs at least two distinct songs')
            for version in (f'version_{i}' for i in range(NUM_VARIANTS)):
                for index, positive in sorted(clips[version].items()):
                    if index not in clips['original']:
                        continue
                    anchor = clips['original'][index]
                    negative_id, other = songs[rng.choice(other_indices)]
                    negative_version = rng.choice(sorted(other))
                    negative = other[negative_version][rng.choice(sorted(other[negative_version]))]
                    rows.extend([dict(id_a=anchor, id_b=positive, label=1, source='same_song_aligned_window'),
                                 dict(id_a=anchor, id_b=negative, label=0, source='different_song')])
                    triplets.append(dict(anchor=anchor, positive=positive, negative=negative,
                                         song_id=song_id, negative_song_id=negative_id))
        write_csv(output / f'pairs_{split}.csv', ['id_a', 'id_b', 'label', 'source'], rows)
        write_csv(output / f'triplets_{split}.csv',
                  ['anchor', 'positive', 'negative', 'song_id', 'negative_song_id'], triplets)
        print(f'{split}: {len(songs)} songs, {len(rows)} pairs', flush=True)
    return manifest_rows



def package_dataset(output, sources):
    """Create portable ZIP64 parts, each containing at most 100 complete songs."""
    destination = output.parent / (output.name + '_archives')
    destination.mkdir(exist_ok=True)
    ordered = sorted(sources, key=lambda row: (row['corpus'], row['split'], row['song_id']))
    parts = []
    for batch_index, start in enumerate(range(0, len(ordered), 100), 1):
        batch = ordered[start:start + 100]
        archive_path = destination / f'melodysim5_part_{batch_index:02d}.zip'
        if not archive_path.exists():
            pending = archive_path.with_suffix('.partial')
            with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED,
                                 compresslevel=1, allowZip64=True) as archive:
                for source in batch:
                    folder = output / source['split'] / source['song_id']
                    for path in sorted(folder.rglob('*')):
                        if path.is_file():
                            archive.write(path, path.relative_to(output))
            with zipfile.ZipFile(pending) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f'ZIP integrity check failed: {bad}')
            pending.replace(archive_path)
        parts.append(dict(file=archive_path.name, bytes=archive_path.stat().st_size,
                          sha256=sha256(archive_path), songs=[row['song_id'] for row in batch]))
    with zipfile.ZipFile(destination / 'metadata.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file() and not path.name.startswith('.'):
                archive.write(path, path.name)
        archive.write(Path(__file__), 'src/data.py')
    (destination / 'archive_index.json').write_text(json.dumps(parts, indent=2))
    print(f'Packaged {len(parts)} audio ZIP parts and metadata.zip in {destination}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('data/build'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/melodysim5'))
    parser.add_argument('--soundfont', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, help='Smoke test only; omit for the complete dataset')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    workspace, output = args.workspace.resolve(), args.output.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    upstream = upstream_checkout(workspace)
    input_root, sources = prepare_sources(workspace)
    config = dict(input_root=str(input_root), output_root=str(output),
                  soundfont=str(args.soundfont.resolve()), original_mode='synthesize',
                  num_versions=NUM_VARIANTS, seed=SEED,
                  audio=dict(sample_rate=44100, window_seconds=10.0, hop_seconds=10.0,
                             pitch_shift_semitones=4, time_shift_seconds=3.0,
                             tempo_range=[0.9, 1.1], tempo_mode='stretch', tail_policy='drop'))
    # JSON is valid YAML. Keeping the entire config explicit makes reruns reviewable.
    config_path = workspace / 'generation.yaml'
    config_path.write_text(json.dumps(config, indent=2))
    if args.prepare_only:
        print(config_path)
        return
    command = [sys.executable, '-m', 'data.generate_dataset', '--config', str(config_path),
               '--workers', str(args.workers)]
    if args.limit:
        command.extend(['--limit', str(args.limit)])
    environment = os.environ.copy()
    environment.setdefault('OMP_NUM_THREADS', '1')
    environment.setdefault('OPENBLAS_NUM_THREADS', '1')
    environment.setdefault('LOKY_MAX_CPU_COUNT', str(args.workers))
    subprocess.run(command, cwd=upstream, env=environment, check=True)
    if args.limit:
        print('Smoke test complete. Rerun without --limit for the full dataset.')
        return
    clips = build_indexes(output, sources)
    shutil.copy2(workspace / 'sources.csv', output / 'sources.csv')
    report = dict(source_songs=len(sources), variants_per_song=NUM_VARIANTS,
                  full_length_versions=len(sources) * (NUM_VARIANTS + 1), audio_clips=len(clips),
                  upstream_commit=UPSTREAM_COMMIT, soundfont_sha256=sha256(args.soundfont),
                  soundfont_name=args.soundfont.name, label_semantics={'1': 'similar', '0': 'different'},
                  all_versions_newly_generated=True,
                  caveats=['Historical 1568-song selection and random states are unavailable.',
                           'All 1710 non-omitted Slakh-redux sources are used instead.',
                           'Originals and five variants are newly synthesized from MIDI.',
                           'Musyng Kite replaces the unavailable historical Musyng file.',
                           'Current upstream v2 engineering choices are documented in its augmentation guide.',
                           'Same-index positive windows are approximate, with exact source time mappings recorded.',
                           'No new listening study or human melody-track audit has been performed.'])
    (output / 'build_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    package_dataset(output, sources)


if __name__ == '__main__':
    main()
