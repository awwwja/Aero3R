# Benchmark Metadata (Priors & Reference Poses)

This directory keeps generated geotag priors and benchmark reference poses cleanly separated from raw read-only datasets under `data/`. Generated files under `metadata/uav_prior/` and `metadata/evaluation/` are ignored by Git.

```text
metadata/
├── uav_prior/
│   ├── GauUscene/<SCENE>_metadata.csv
│   ├── UrbanScene3D/<SCENE>_metadata.csv
│   └── UseGeo/Dataset-{1,2,3}_metadata.csv
├── image_links/
│   └── UrbanScene3D/<SCENE>/          # Flat symlinks to read-only UrbanScene3D photos
└── evaluation/
    ├── UrbanScene3D/*_gt_poses_flat.json
    └── UseGeo/Dataset-{1,2,3}_gt_poses.json
```

Generate the geotag CSV (and UrbanScene3D flat symlinks + PixSfM GT JSON) for any registered benchmark scene with:

```bash
DATA_ROOT=/path/to/data python scripts/prepare_geotags.py --scene lfls
DATA_ROOT=/path/to/data python scripts/prepare_geotags.py --scene campus
DATA_ROOT=/path/to/data python scripts/prepare_geotags.py --scene usegeo1
```

For **UseGeo**, pose evaluation reads `metadata/evaluation/UseGeo/Dataset-{1,2,3}_gt_poses.json` if present, or automatically converts `Image_orientations_dataset{1,2,3}.xyz` on the fly during `eval/evaluate.py`.
