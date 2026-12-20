"""The GlaucoFuse single-file weight bundle.

glaucofuse_v2.3.pt holds every trained component of the project as plain tensors, numbers and strings,
so it loads with torch.load(weights_only=True): no pickled code, no scikit-learn version coupling.

  meta         manifest (versions, sources, sha256 of every source file, metrics, threshold)
  f1, f2       fundus encoders (state dicts)
  seg1, seg2   disc / disc+cup U-Nets
  vol2map      [seed0, seed1] RNFL thickness models
  oct_gru      Bi-GRU OCT head
  clin_net     clinical embedding MLP
  clin         imputer medians, scaler mean/scale, LightGBM model text, n_trees, raw_dim, columns
  fbm_scaler   {median, mean, scale} for the 9 fundus biomarkers
  obm_scaler   {median, mean, scale} for the 7 OCT biomarkers
  fusion       gated fusion head

The RETFound-OCT ViT-L backbone (third-party, CC BY-NC 4.0, frozen) ships as a separate fp16 file,
retfound_oct_encoder_fp16.pt, holding only the encoder tensors.
"""
from __future__ import annotations

import torch

BUNDLE_NAME = "glaucofuse_v2.3.pt"
RETFOUND_NAME = "retfound_oct_encoder_fp16.pt"


def load_bundle_file(path):
    b = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(b, dict) or "meta" not in b or b["meta"].get("format") != "glaucofuse-bundle/1":
        raise ValueError(f"{path} is not a GlaucoFuse bundle")
    return b


def load_retfound_file(path):
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    return {k: v.float() for k, v in sd.items()}
