<div align="center">

<a href="https://aero3r.github.io" target="_blank" rel="noopener noreferrer">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/aero3r-logo-dark.png">
    <img src="assets/aero3r-logo.png" alt="Aero3R" width="340">
  </picture>
</a>

<h3>Geo-Visibility-Aware Context Construction for Reliable Large-Scale UAV Reconstruction</h3>

<a href="https://aero3r.github.io" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Project_Page-aero3r.github.io-0284c7" alt="Project Page"></a>
<a href="https://github.com/awwwja/Aero3R" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Paper-Coming_Soon-green" alt="Paper"></a>
<a href="https://arxiv.org/abs/2612.28162" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/arXiv-2612.28162-b31b1b" alt="arXiv"></a>

<p>
  <a href="https://awwwja.github.io" target="_blank" rel="noopener noreferrer">Wenjie Wang</a><sup>1*</sup>,
  Wenbo Zhang<sup>1*</sup>,
  Yunzhi Zhuge<sup>1</sup>,
  Ping Hu<sup>2</sup>,
  Dong Wang<sup>1</sup>,
  Lu Zhang<sup>1†</sup>
</p>

<strong><sup>1</sup>Dalian University of Technology</strong> &nbsp;·&nbsp; <strong><sup>2</sup>VinUniversity</strong><br>
<sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author &nbsp;&nbsp; <strong>AAAI 2027</strong></sub>
</div>

## Updates

- **[Dec 18, 2026]** Paper is now available on [arXiv (2612.28162)](https://arxiv.org/abs/2612.28162).
- **[Dec 16, 2026]** Project page is live at [**aero3r.github.io**](https://aero3r.github.io) with an interactive 3D showcase, 13-scene qualitative comparisons, and overview video.
- **[Dec 15, 2026]** Code released for **Aero3R** (AAAI 2027).

## Overview

**Aero3R** is a training-free, model-agnostic framework for reliable large-scale UAV 3D reconstruction from hundreds to thousands of geotagged aerial images. It couples **DINOv3-VLAD** visual affinity with **adaptive geographic gating** to form bounded local contexts (`≤ 123` base frames + `≤ 25` shared anchors) via Louvain community detection, reconstructs each context with a frozen geometry foundation model (default: **VGGT-Ω**), and assembles them globally via confidence-weighted Huber IRLS **Sim(3)** along an overlap-weighted MST—without requiring global bundle adjustment.

## Installation

### Environment

```bash
git clone https://github.com/awwwja/Aero3R.git
cd Aero3R

conda create -n aero3r python=3.10 -y
conda activate aero3r
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Global bundle adjustment (`--global_ba`) is disabled by default; optional BA packages are listed at the bottom of `requirements.txt`.

### Backbones & Checkpoints

```bash
bash scripts/setup_backbone.sh vggt_omega
```

Other supported backbones (`vggt`, `pi3`, `pi3x`, `mapanything`, `da3`) use the same script (see [`models/README.md`](models/README.md)). Pretrained weights download automatically from Hugging Face Hub on first run, or can be placed locally under `checkpoints/` (see [`checkpoints/README.md`](checkpoints/README.md)).

## Data Preparation

### Datasets

Aero3R is evaluated on 13 public UAV scenes across three benchmarks:

- **GauUscene (7 scenes):** `lfls`, `sziit`, `cuhk_lower`, `cuhk_upper`, `hav`, `smbu`, `sztu` — [Project Page](https://saliteta.github.io/CUHKSZ_SMBU/)
- **UrbanScene3D (3 scenes):** `sciart`, `campus`, `residence` — raw photos from [UrbanScene3D](https://github.com/Linxius/UrbanScene3D) and PixSfM poses (`<scene>-pixsfm/`) from [Mega-NeRF](https://github.com/cmusatyalab/mega-nerf)
- **UseGeo (3 scenes):** `usegeo1`, `usegeo2`, `usegeo3` — [Project Page](https://usegeo.fbk.eu/home) / [GitHub](https://github.com/3DOM-FBK/UseGeo)

Organize the downloaded datasets under `<DATA_ROOT>` (kept read-only; defaults to `./data`):

```text
<DATA_ROOT>/
├── GauUscene/
│   └── <SCENE>/
│       ├── LiDAR.ply
│       └── colmap_metrics/{AT-export.xml,images/,sparse/0/}
├── UrbanScene3D/
│   ├── <Scene>/photos/
│   └── <scene>-pixsfm/{mappings.txt,train/,val/}
└── UseGeo/
    └── Dataset-{1,2,3}/
        ├── Undistorted_images_full_res/
        ├── LiDAR_dataset{1,2,3}.las
        ├── Image_orientations_dataset{1,2,3}.xyz
        ├── Camera_Inputs/
        └── trajectory*.txt
```

### Geotag & Metadata Extraction

Aero3R requires planar-meter geotags (`image_name,gps_x_m,gps_y_m`) alongside the input images. Use `scripts/prepare_geotags.py` to extract them automatically:

- **Benchmark scenes:** Extracts planar coordinates from GauUscene (`AT-export.xml` / EXIF), UrbanScene3D (EXIF / DJI XMP + PixSfM split symlinks and reference poses), and UseGeo (GNSS/IMU `trajectory*.txt` interpolated at image capture times). All generated files are saved under `metadata/` without modifying `<DATA_ROOT>`:

```bash
export DATA_ROOT=/path/to/data
python scripts/prepare_geotags.py --scene lfls
python scripts/prepare_geotags.py --scene campus
python scripts/prepare_geotags.py --scene usegeo1
```

- **Custom UAV scenes:** Extracts WGS84 GPS coordinates from standard EXIF or DJI XMP tags and projects them into local ENU meters:

```bash
python scripts/prepare_geotags.py \
  --dataset custom \
  --images /path/to/scene/images \
  --out /path/to/scene/geotags.csv
```

Alternatively, you may provide your own 3-column CSV directly:

```csv
image_name,gps_x_m,gps_y_m
frame_0001.jpg,0.000,0.000
frame_0002.jpg,12.450,0.320
frame_0003.jpg,24.810,-0.150
```

## Reconstruction

### Benchmark Scenes

```bash
python main.py --scene lfls --data_root "$DATA_ROOT" --output_dir results/lfls
python main.py --scene campus --data_root "$DATA_ROOT" --output_dir results/campus
python main.py --scene usegeo1 --data_root "$DATA_ROOT" --output_dir results/usegeo1
```

### Custom UAV Scenes

```bash
python main.py \
  --images /path/to/scene/images \
  --geotags /path/to/scene/geotags.csv \
  --output_dir results/my_scene
```

### Multi-GPU Inference & Backbone Switching

Distribute context-level inference (Stage 3) across multiple GPUs with `--num_gpus` (using `CUDA_VISIBLE_DEVICES` to select GPU IDs), or switch backbones with `--model`:

```bash
# Multi-GPU reconstruction
CUDA_VISIBLE_DEVICES=0,1 python main.py --scene lfls --data_root "$DATA_ROOT" --output_dir results/lfls --num_gpus 2

# Switch geometry backbone (pass --chunks_json to reuse existing contexts and skip Stage 1-2)
python main.py \
  --images /path/to/scene/images \
  --chunks_json results/my_scene/chunks.json \
  --output_dir results/my_scene_vggt \
  --model vggt
```

### Quick Launch with `run.sh`

`run.sh` wraps `main.py` for common custom and benchmark workflows, with `MODEL` and `NUM_GPUS` environment overrides:

```bash
# Custom UAV scene
bash run.sh /path/to/scene/images /path/to/scene/geotags.csv results/my_scene

# Benchmark scene with evaluation
DATA_ROOT=/path/to/data bash run.sh --scene usegeo1 --output_dir results/usegeo1 --eval

# Multi-GPU with an alternative backbone
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 MODEL=vggt bash run.sh --scene lfls --output_dir results/lfls_vggt --eval
```

### Key Parameters

All flags below apply to `main.py` (and can also be forwarded as trailing arguments to `run.sh`):

| Flag | Default | Description |
|---|---:|---|
| `--model` | `vggt_omega` | Frozen geometry backbone (`vggt_omega`, `vggt`, `pi3`, `pi3x`, `mapanything`, `da3`). |
| `--chunks_json` | `None` | Path to an existing `chunks.json` to reuse contexts and skip Stage 1–2. |
| `--k_density` | `35` | Expected geographic neighborhood size `k_ρ` for adaptive radius `R`. |
| `--tau_graph` | `0.20` | Visual affinity threshold `τ` for geo-visibility relation encoding. |
| `--resolution` | `4.5` | Louvain community resolution `γ`. |
| `--r_graph` | `None` | Optional fixed geographic radius in meters (overrides adaptive `R`). |
| `--max_chunk` | `148` | Maximum images per context including shared anchors (lower on smaller GPUs). |
| `--max_extra_per_chunk` | `25` | Maximum incoming shared anchors per context (base cap = `max_chunk - max_extra_per_chunk = 123`). |
| `--num_gpus` | `1` | Number of GPUs for parallel context-level inference. |
| `--global_ba` / `--no_global_ba` | `--no_global_ba` | Global bundle adjustment disabled by default; pass `--global_ba` to enable LightGlue + BA. |
| `--eval` | `False` | Run benchmark evaluation automatically after reconstruction (`--scene` mode). |
| `--format` | `txt` | COLMAP output format (`txt` or `bin`; evaluation requires `txt`). |
| `--seed` | `42` | Random seed for deterministic context construction and reconstruction. |
| `--log_level` | `standard` | Terminal verbosity (`quiet`, `standard`, `debug`; also via `AERO3R_LOG_LEVEL`). |

## Evaluation

Pass `--eval` during reconstruction to run the benchmark evaluation protocol automatically, or evaluate a finished run standalone with `eval/evaluate.py`:

```bash
# Reconstruction + evaluation
python main.py --scene usegeo1 --data_root "$DATA_ROOT" --output_dir results/usegeo1 --eval

# Standalone evaluation on a finished run from Reconstruction
python eval/evaluate.py --scene usegeo1 --result_dir results/usegeo1 --data_root "$DATA_ROOT"
```

Evaluation requires COLMAP text output (`--format txt`, the default; `--format bin` is not supported for evaluation). The script computes Sim(3)-aligned camera pose metrics (ATE, ARE, RPE) on all 13 scenes and LiDAR point-cloud metrics (CD-L1, F-score) on GauUscene and UseGeo, writing reports and trajectory plots to `<output_dir>/eval/`.

## Output Structure

```text
<output_dir>/
├── chunks.json              # Geo-visibility contexts, overlap adjacency, and stage metadata
├── colmap/
│   ├── cameras.txt          # Standard COLMAP camera intrinsics, poses, and sparse points
│   ├── images.txt
│   └── points3D.txt
├── points.ply               # Confidence-filtered dense 3D point cloud
├── stats.json               # Unified run config, context telemetry, timing, and peak VRAM
├── run.log                  # Full plain-text execution log
└── eval/                    # Generated when --eval is enabled
    ├── pose/                # pose_metrics.json, sim3_alignment.json, trajectory.png
    └── pointcloud/          # pointcloud_metrics.json (GauUscene and UseGeo)
```

Open `points.ply` directly in [CloudCompare](https://www.cloudcompare.org/) or [MeshLab](https://www.meshlab.net/), or import `colmap/` into COLMAP GUI, 3D Gaussian Splatting, or Nerfstudio.

## Repository Structure

```text
Aero3R/
├── algos/                   # Core Aero3R algorithms, backbone loaders, caching, and logger
├── assets/                  # Project visual assets
├── checkpoints/             # Optional local checkpoints
├── eval/                    # Camera pose and LiDAR point-cloud evaluation protocol
├── metadata/                # Generated benchmark geotags, symlinks, and reference poses
├── models/                  # External geometry backbone checkouts (default: vggt-omega)
├── scripts/                 # Backbone setup and geotag/metadata preparation scripts
├── LICENSE                  # MIT License
├── main.py                  # Unified end-to-end entry point
├── README.md
├── requirements.txt         # Core pipeline and evaluation dependencies
└── run.sh                   # Quick-launch shell wrapper for main.py
```

## Citation

If you find Aero3R useful in your research, please consider citing:

```bibtex
@misc{wang2026aero3rgeovisibilityawarecontextconstruction,
      title={Aero3R: Geo-Visibility-Aware Context Construction for Reliable Large-Scale UAV Reconstruction},
      author={Wenjie Wang and Wenbo Zhang and Yunzhi Zhuge and Ping Hu and Dong Wang and Lu Zhang},
      year={2026},
      eprint={2612.28162},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.28162},
}
```

## Acknowledgements

We thank the authors of [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [MERG3R](https://github.com/LeoChengKX/MERG3R), [VGGT](https://github.com/facebookresearch/vggt), [DINOv3](https://github.com/facebookresearch/dinov3), [Pi3 / Pi3X](https://github.com/yyfz/Pi3), [MapAnything](https://github.com/facebookresearch/map-anything), and [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for making their code and pretrained models publicly available, as well as the creators of the GauUscene, UrbanScene3D, Mega-NeRF, and UseGeo datasets.

## License

See the [LICENSE](LICENSE) file for details about the license under which this code is made available.
