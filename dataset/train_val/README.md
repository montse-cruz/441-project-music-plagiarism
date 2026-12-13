# POP909 20-second melody pair dataset

The implementation is [`code/generate_train_val_dataset.py`](code/generate_train_val_dataset.py). English comments mark assignment steps 1–7.
The generated dataset is in `dataset/train_val/`.

## Contents and completed checks

- 909 source MIDI entries, grouped into 908 compositions (alternate arrangements stay together).
- One fixed 20-second MELODY highest-line highlight per source plus five variants: transposition, tempo change, rhythm jitter, note deletion and phrase cropping.
- 5,454 WAV clips and 5,454 corresponding MIDI files.
- WAV format: 20 seconds, 24,000 Hz, mono PCM16. FluidSynth + FluidR3_GM acoustic grand piano, fixed velocity.
- Training: 7,270 pairs (3,635 positive, 3,635 negative), 727 source entries.
- Validation: 1,820 pairs (910 positive, 910 negative), 182 source entries.
- Label 1: original and its own synthetic variant. Label 0: originals of different compositions.
- No duplicate unordered pairs, no same-composition negatives, no compositions shared between train and validation.
- Automatic validation passed, including SHA-256 checks for all 10,908 MIDI/WAV files. Human listening audit of every highlight has not been performed.

`pairs_train.csv` and `pairs_val.csv` contain `clip_a`, `clip_b`, `label`, `split`, `song_a`, `song_b`, `method`. Clip paths are relative to `dataset/train_val/`.
`clips.csv`, `highlights.csv`, per-song `metadata.json`, `dataset_summary.json`, `run_manifest.json` and `validation_report.json` retain selection scores, transformation parameters, provenance and checksums.

## Downloading the data

WAV, MIDI, SoundFont and source ZIP files are stored using **Git LFS**. Install Git LFS before cloning, or run the following inside an existing clone:

```sh
git lfs install
git lfs pull
```

The complete dataset folder is approximately 5.43 GB. A clone without LFS downloads contains small pointer files instead of the binary data.

## Reproducing and validating

Run the commands below from the repository root. Use Python 3.12 and install `dataset/train_val/requirements.txt`. Install the FluidSynth shared library separately.

```sh
python -m pip install -r dataset/train_val/requirements.txt
python dataset/train_val/code/generate_train_val_dataset.py --soundfont dataset/train_val/assets/FluidR3_GM.sf2 --fluidsynth-library /path/to/libfluidsynth --workers 4
python dataset/train_val/code/generate_train_val_dataset.py --validate-only
```

The default output directory is `dataset/train_val`. The builder verifies the source archive and SoundFont and resumes completed, checksum-verified song outputs.

## Method and provenance

Source MIDI: [music-x-lab/POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset).
The source archive and FluidR3_GM copyright notice are retained under `assets/`. Source and SoundFont SHA-256 values are recorded in `dataset_summary.json`.

Highlight candidates start at MIDI downbeats. Pitch-interval/rhythm n-grams measure recurrence in non-overlapping windows. Coverage, pitch/rhythm variety, long rests and repeated pitches contribute to the score. Up to three spaced candidates are retained and the best is selected. Each source has a fixed highlight shared by all its pairs.

Tempo variants use neighboring original melody material to retain a 20-second duration. Crop variants retain 70–85% of the highlight and stretch it to 20 seconds. All transformations operate on MIDI notes before WAV rendering. Positive/negative labels describe synthetic provenance and do not establish legal plagiarism. This is the requested POP909 variant pipeline, rather than an exact reproduction of every transformation in the cited paper.
