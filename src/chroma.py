"""GPU chroma (pitch-class) features for alignment-based models.

Each 20 s clip becomes a (200, 12) array: 10 frames per second, 12 pitch classes, every frame
L2-normalised. The whole dataset then fits in GPU memory (16 000 clips = 80 MB), so training
never waits for the disk or the CPU.

    mono audio -> resample to 24 kHz -> STFT (8192 window, 0.1 s hop, on the GPU)
               -> log-compressed magnitude -> soft assignment of every frequency bin to
                  the pitch class of its nearest semitone (Gaussian, sigma 0.4 semitone)

Run (from the repo root):
    python -m src.chroma --wav-dir wav --out /mnt/data/chroma/test.pt
    python -m src.chroma --wav-dir /mnt/data/dataset_balanced/clips --out /mnt/data/chroma/balanced.pt
The output file holds {'chroma': float16 tensor (N, 200, 12), 'index': {key: row}} where the key is the
path relative to --wav-dir without extension, e.g. 'train/pop_001/bal_a0' or '001_a'.
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SAMPLE_RATE = 24000
N_FFT = 8192
HOP = 2400                 # 0.1 s
FRAMES = 200               # 20 s
FMIN, FMAX = 60.0, 2000.0
SIGMA = 0.4                # semitones


def pitch_class_matrix(device):
    """(n_bins, 12): how much each STFT bin contributes to every pitch class."""
    freqs = torch.arange(N_FFT // 2 + 1, device=device) * SAMPLE_RATE / N_FFT
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    midi = 69 + 12 * torch.log2(freqs.clamp(min=1.0) / 440.0)
    classes = torch.arange(12, device=device).float()
    diff = (midi[:, None] - classes[None, :]) % 12
    diff = torch.minimum(diff, 12 - diff)                       # circular distance in semitones
    weights = torch.exp(-0.5 * (diff / SIGMA) ** 2) * keep[:, None]
    return weights


class Wavs(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        audio, sr = sf.read(str(self.files[i]), dtype='float32', always_2d=True)
        wave = torch.from_numpy(audio).mean(dim=1)
        return wave, sr


@torch.no_grad()
def chroma(wave, matrix):
    """wave: (B, N) float at 24 kHz on the GPU -> (B, FRAMES, 12)."""
    spec = torch.stft(wave, N_FFT, HOP, window=torch.hann_window(N_FFT, device=wave.device),
                      center=True, return_complex=True).abs()           # (B, bins, T)
    spec = spec / spec.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)   # loudness invariance
    spec = torch.log1p(100.0 * spec)
    out = torch.einsum('bft,fc->btc', spec, matrix)[:, :FRAMES]
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wav-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pattern', default='*.wav')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)

    files = sorted(args.wav_dir.rglob(args.pattern))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    matrix = pitch_class_matrix(device)
    loader = DataLoader(Wavs(files), batch_size=1, num_workers=args.workers, collate_fn=lambda b: b[0])
    pending, rows = [], []

    def flush():
        if pending:
            rows.append(chroma(torch.stack(pending).to(device), matrix).half().cpu())
            pending.clear()

    for wave, sr in tqdm(loader, total=len(files)):
        if sr != SAMPLE_RATE:
            wave = AF.resample(wave, sr, SAMPLE_RATE)
        wave = wave[:SAMPLE_RATE * 20]
        if len(wave) < SAMPLE_RATE * 20:
            wave = torch.nn.functional.pad(wave, (0, SAMPLE_RATE * 20 - len(wave)))
        pending.append(wave)
        if len(pending) == 32:
            flush()
    flush()
    index = {f.relative_to(args.wav_dir).with_suffix('').as_posix(): i for i, f in enumerate(files)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(chroma=torch.cat(rows), index=index), args.out)
    print(f'{len(files)} clips -> {args.out}')


if __name__ == '__main__':
    main()
