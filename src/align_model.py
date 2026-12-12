"""Alignment-based melody similarity (key-invariant, runs entirely on the GPU).

Input: chroma sequences of two clips, each (T=200 frames, 12 pitch classes), see src/chroma.py.

  1. Cross-similarity images. For every transposition k = 0..11 (clip B rotated by k semitones),
     S_k[i, j] = cosine(chroma_A[i], chroma_B[j] shifted by k). A melody shared by A and B shows
     up as a bright diagonal streak in the image of the right k, at any position in the clips
     and, thanks to the slope, at a somewhat different tempo.
  2. A small CNN with shared weights scans every image for such streaks and gives one evidence
     map per k; its maximum is the evidence for that transposition (partial overlaps are fine,
     one strong streak is enough).
  3. A soft maximum over the 12 transpositions gives the clip score; an affine map turns it into
     the logit "these clips share a melody".

Because the same CNN looks at all 12 images, the model is key-invariant by construction instead
of by examples, which is what the register analysis showed we need.
"""

import torch
import torch.nn as nn


def cross_similarity(a, b):
    """a, b: (B, T, 12), L2-normalised -> (B, 12, T, T)."""
    return torch.stack([torch.einsum('bic,bjc->bij', a, torch.roll(b, k, dims=-1)) for k in range(12)], 1)


class AlignNet(nn.Module):
    def __init__(self, channels=16, key_temperature=8.0):
        super().__init__()
        c = channels
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c, 5, stride=2, padding=2), nn.ReLU(),           # 200 -> 100 px
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                              # 50 px
            nn.Conv2d(c, 2 * c, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=2, dilation=2), nn.ReLU(),  # receptive field ~4 s
            nn.Conv2d(2 * c, 1, 1))
        self.key_temperature = key_temperature
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, a, b):
        """Logit that clips a and b (B, T, 12) share a melody."""
        sim = cross_similarity(a, b)                                       # (B, 12, T, T)
        sim = (sim - sim.mean(dim=(1, 2, 3), keepdim=True)) / (sim.std(dim=(1, 2, 3), keepdim=True) + 1e-4)
        evidence = self.cnn(sim.flatten(0, 1)[:, None])                    # (B*12, 1, h, w)
        per_key = evidence.flatten(1).amax(dim=1).view(-1, 12)             # best streak per transposition
        t = self.key_temperature
        best = torch.logsumexp(per_key.float() * t, dim=1) / t             # soft max over keys
        return self.scale * best + self.bias
