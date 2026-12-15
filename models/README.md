# Geometry Backbone Models

Fetch any supported upstream backbone into `models/` (ignored by Git) using `scripts/setup_backbone.sh`, and follow its upstream repository for any backbone-specific dependencies:

- `vggt_omega` (default): `bash scripts/setup_backbone.sh vggt_omega` ([VGGT-Ω](https://github.com/facebookresearch/vggt-omega))
- `vggt`: `bash scripts/setup_backbone.sh vggt` ([VGGT](https://github.com/facebookresearch/vggt))
- `pi3` / `pi3x`: `bash scripts/setup_backbone.sh pi3` ([Pi3](https://github.com/yyfz/Pi3))
- `mapanything`: `bash scripts/setup_backbone.sh mapanything` ([MapAnything](https://github.com/facebookresearch/map-anything))
- `da3`: `bash scripts/setup_backbone.sh da3` ([Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3))

To reuse existing checkouts stored elsewhere, set `AERO3R_BACKBONE_ROOT=/path/to/your/models`.
