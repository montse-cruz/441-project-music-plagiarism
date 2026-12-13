# Melody Plagiarism Detection

Applied Machine Learning course project. We train a supervised model that takes
two audio clips (WAV) and predicts whether they share the same melody, i.e.
whether one could be a plagiarism of the other. Our approach is inspired by
MelodySim (Lu et al., 2025), which embeds audio with a pretrained music encoder
and compares the embeddings with a Siamese network. We train on the
MelodySim-style data (Slakh2100 + POP909) and evaluate on our own test set of
141 song pairs built from officially credited melody borrowings (see dataset/test/README.md).

See [SETUP.md](SETUP.md) to get your environment running.

## Completed POP909 training and validation data

The complete 20-second melody dataset is in [`dataset/train_val`](dataset/train_val), with the generation code in [`dataset/train_val/code/generate_train_val_dataset.py`](dataset/train_val/code/generate_train_val_dataset.py).
It contains 5,454 clips and 9,090 balanced labeled pairs (7,270 training, 1,820 validation). WAV, MIDI, source ZIP and SoundFont files use **Git LFS**. Install Git LFS and run `git lfs pull` to download the binary data (approximately 5.43 GB total dataset size).

See [`dataset/train_val/README.md`](dataset/train_val/README.md) for the seven generation steps, file layout, provenance, reproduction commands and completed validation checks.
