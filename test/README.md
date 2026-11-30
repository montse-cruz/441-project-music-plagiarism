# Melody borrowing test set (CS 441 final project)

A hand-designed test set for melody plagiarism / melody similarity detection.
Each item is a pair of 20-second melody clips with a label.

- **141 pairs**: 44 positive (label 1) and 97 negative (label 0).
- **Positive**: the new song officially credits the writers of the original song (sample, interpolation, or parody). The credit is the ground truth. No human similarity rating is used as a label.
- **Negative**: an original song paired with an unrelated new song (no shared title, artist, or writer credit). 50 are random pairs and 47 are "hard" pairs (the most similar of 6 unrelated candidates).
- Pairs are numbered 001-141 in random order, so file names do not show the label.
- Cases that appear in the MCIC dataset (Park et al., 2024) or in Yuan et al. (2023) are not used.

## Files

| Path | Content |
|---|---|
| `pairs.csv` | The questions: `pair_id` and file paths only, no answers |
| `labels.csv` | The answers. One row per pair: `pair_id`, `label`, `kind`, titles, artists, file paths, clip position in the source MIDI, note counts, where the matched section is inside the clip, `shared_run_check`, and `old_id` (working id used while building the set: T## positive, N## negative) |
| `midi/` | 282 single-track MIDI clips. `001_a.mid` = original song, `001_b.mid` = new song |
| WAV files | 282 WAV clips (piano, 44.1 kHz, mono, exactly 20.0 s). Too large for the repository: download `testset_wav.zip` from the **Releases** page |
| `docs/positive_pairs_evidence.csv` | Credit evidence and MIDI source for each positive pair |
| `docs/negative_pairs.csv` | How each negative pair was formed and its MIDI sources |
| `dropped.csv` | 5 pairs removed from the final set and why (by working id) |
| `code/` | Scripts used to find, cut, and check the clips (a record of the process; paths must be changed to run them) |

## How the clips were made

1. Find a MIDI file of each song on the web (sources are listed in `docs/`).
2. Take the melody as the top line (highest note) of one track.
3. Find the most similar section between the two songs with local alignment on pitch intervals (key-independent). The same search is used for positives and negatives.
4. Cut a 20 s window that contains this section, from the same track. Every clip has the same length, so clip length cannot give away the label.
5. Render the WAV files with FluidSynth (FluidR3_GM SoundFont), all as acoustic piano, so the instrument sound cannot give away the label.

## Sanity check

`shared_run_check` is the longest run of consecutive pitch intervals that the two clips share exactly (runs with fewer than 3 different intervals are ignored). It is not a label.
Median: positives 17, random negatives 4, hard negatives 6 (AUC 0.93).
22 of the positive pairs were also checked by ear on an earlier, shorter cut of the same sections. The 20 s clips themselves were not all checked by ear.

## Notes

- The clips are short excerpts (20 s, melody line only) of copyrighted songs, shared for a course project and research use only.
- MIDI files come from public web collections and may contain transcription errors.
