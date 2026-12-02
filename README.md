# Melody Plagiarism Detection

Applied Machine Learning course project. We train a supervised model that takes
two audio clips (WAV) and predicts whether they share the same melody, i.e.
whether one could be a plagiarism of the other. Our approach is inspired by
MelodySim (Lu et al., 2025), which embeds audio with a pretrained music encoder
and compares the embeddings with a Siamese network. We train on the
MelodySim-style data (Slakh2100 + POP909) and evaluate on our own test set of
141 song pairs built from officially credited melody borrowings (see test/README.md).

See [SETUP.md](SETUP.md) to get your environment running.
