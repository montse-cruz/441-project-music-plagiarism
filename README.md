# Melody Plagiarism Detection

Applied Machine Learning course project. We train a supervised model that takes
two audio clips (WAV) and predicts whether they share the same melody, i.e.
whether one could be a plagiarism of the other. Our approach is inspired by
MelodySim (Lu et al., 2025), which embeds audio with a pretrained music encoder
and compares the embeddings with a Siamese network. We train on the
MelodySim dataset and evaluate against real copyright infringement cases
(MCIC, Park et al., 2024).

See [SETUP.md](SETUP.md) to get your environment running.
