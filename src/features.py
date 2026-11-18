"""Turning audio into embeddings.

TODO:
- Load the pretrained MERT encoder (e.g. m-a-p/MERT-v1-95M) from transformers.
- Extract per-segment embeddings (choose which hidden layers to use).
- Cache embeddings to data/processed/ so we only compute them once.
"""
