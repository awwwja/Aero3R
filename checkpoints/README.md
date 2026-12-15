# Pretrained Checkpoints

Pretrained weights for DINOv3 and all supported geometry backbones auto-download from their official Hugging Face Hub repositories on first run (run `hf auth login` once for gated models).

For offline machines, place downloaded model folders under `checkpoints/` (ignored by Git) using their standard names (`dinov3/`, `VGGT-Omega/`, `VGGT-1B/`, `Pi3/`, `Pi3X/`, `MapAnything/`, `DA3-LARGE/`), or point to an existing directory via `AERO3R_CHECKPOINTS_DIR`.
