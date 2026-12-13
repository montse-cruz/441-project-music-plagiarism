"""Turn WAV files into frozen MERT features and cache them on disk.

Every WAV is resampled to 24 kHz mono and cut into 10 s windows. Each window
goes through the frozen MERT-v1-95M encoder; we keep ALL 13 hidden layers
(the model learns how to weight them) and average over time down to a few
frames per second to keep the cache small.

One WAV  ->  one .pt file holding a float16 tensor of shape
    (num_windows, num_layers=13, frames, 768)

Dataset clips (train_val/train_val/clips) and test clips are both 20 s; with --hop 5
they give 3 overlapping windows each (with the default hop of 10: 2 windows).

Usage (from the repo root; test WAVs unzipped from the release into wav/):
    python -m src.MRT_features --wav-dir wav --out data/processed/features/test --hop 5
    python -m src.MRT_features --wav-dir train_val/train_val/clips --out /mnt/data/features --hop 5
    (add --songs 100 to try a random subset: 100 songs per split, all their clips)
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from tqdm import tqdm
from transformers import AutoModel, Wav2Vec2FeatureExtractor

MERT_NAME = 'm-a-p/MERT-v1-95M'
MERT_REVISION = '12af15fef9d0ac838c3f475bfbbf26d2060dd4f5'  # pinned for reproducibility
SAMPLE_RATE = 24000          # what MERT expects
WINDOW_SEC = 10.0


def load_wav(path):
    """Read a WAV as a mono float32 tensor at 24 kHz."""
    audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
    wave = torch.from_numpy(audio).mean(dim=1)          # stereo -> mono
    if sr != SAMPLE_RATE:
        wave = AF.resample(wave, sr, SAMPLE_RATE)
    return wave


def cut_windows(wave, window_sec=WINDOW_SEC, hop_sec=WINDOW_SEC):
    """Split audio into fixed-length windows. Short audio is zero-padded to one window;
    a trailing partial window is dropped."""
    win, hop = int(window_sec * SAMPLE_RATE), int(hop_sec * SAMPLE_RATE)
    if len(wave) < win:
        wave = F.pad(wave, (0, win - len(wave)))
    return wave.unfold(0, win, hop)                      # (num_windows, win)


class MertExtractor:
    def __init__(self, frames_per_window=25, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            MERT_NAME, revision=MERT_REVISION, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            MERT_NAME, revision=MERT_REVISION, trust_remote_code=True).to(self.device).eval()
        self.frames = frames_per_window

    @torch.no_grad()
    def __call__(self, windows, batch_size=8):
        """windows: (N, samples) at 24 kHz -> (N, 13, frames, 768) float16."""
        out = []
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            inputs = self.processor(list(batch.numpy()), sampling_rate=SAMPLE_RATE,
                                    return_tensors='pt')['input_values'].to(self.device)
            hidden = torch.stack(self.model(inputs, output_hidden_states=True).hidden_states,
                                 dim=1)                  # (B, 13, ~750, 768)
            B, L, T, D = hidden.shape
            # Average over time down to a fixed number of frames.
            pooled = F.adaptive_avg_pool1d(hidden.reshape(B * L, T, D).transpose(1, 2), self.frames)
            out.append(pooled.transpose(1, 2).reshape(B, L, self.frames, D).half().cpu())
        return torch.cat(out)


def feature_path(wav_path, wav_dir, out_dir):
    """data/x/song/0.wav -> <out_dir>/song/0.pt (mirrors the WAV folder layout)."""
    return Path(out_dir) / Path(wav_path).relative_to(wav_dir).with_suffix('.pt')


def pick_songs(wavs, wav_dir, per_split, seed=441):
    """Keep the WAVs of `per_split` random songs in each split (same choice every run)."""
    import random
    songs = {}
    for w in wavs:
        parts = Path(w).relative_to(wav_dir).parts        # (split, song, version, n.wav)
        songs.setdefault(parts[0], set()).add(parts[1])
    keep = set()
    for split, names in songs.items():
        chosen = random.Random(seed).sample(sorted(names), min(per_split, len(names)))
        keep.update((split, s) for s in chosen)
    return [w for w in wavs if Path(w).relative_to(wav_dir).parts[:2] in keep]


def load_features(path):
    return torch.load(path, weights_only=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wav-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hop', type=float, default=WINDOW_SEC, help='window hop in seconds')
    parser.add_argument('--frames', type=int, default=25, help='time frames kept per 10 s window')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--pattern', default='*.wav',
                        help='only files matching this, e.g. "00[1-5]_*.wav" for pairs 001-005')
    parser.add_argument('--songs', type=int,
                        help='training data only: keep N random songs per split '
                             '(folders <split>/<song>/...), e.g. --songs 200')
    args = parser.parse_args(argv)

    wavs = sorted(args.wav_dir.rglob(args.pattern))
    if args.songs:
        wavs = pick_songs(wavs, args.wav_dir, args.songs)
    todo = [w for w in wavs if not feature_path(w, args.wav_dir, args.out).exists()]
    print(f'{len(wavs)} WAVs found, {len(wavs) - len(todo)} already done, {len(todo)} to extract')
    if not todo:
        return
    extractor = MertExtractor(args.frames)
    print(f'Using device: {extractor.device}')
    for wav in tqdm(todo):
        windows = cut_windows(load_wav(wav), hop_sec=args.hop)
        target = feature_path(wav, args.wav_dir, args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(extractor(windows, args.batch_size), target)


if __name__ == '__main__':
    main()
