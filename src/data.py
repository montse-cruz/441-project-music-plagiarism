"""Loading the dataset and building training pairs.

TODO:
- List the WAV files in data/raw/ and read the pair labels.
- Load and resample audio (MERT expects 24 kHz mono).
- Cut audio into fixed-length segments.
- Build (anchor, positive, negative) examples for training.
- Split train/val/test by song, never by segment, to avoid leakage.
"""
