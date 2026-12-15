#!/usr/bin/env python3
"""Generate Aero3R geotag CSVs from custom EXIF/XMP images or benchmark datasets."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image


OUTPUT_FIELDS = [
    "image_name",
    "gps_x_m",
    "gps_y_m",
    "gps_z_m",
    "gps_lat_deg",
    "gps_lon_deg",
    "gps_alt_m",
    "gps_source_x_m",
    "gps_source_y_m",
    "gps_source_z_m",
    "gps_time_s",
    "metadata_sources",
]


def clean_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.10g}"
    return str(v)


def to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        if isinstance(v, bytes):
            v = v.decode("utf-8", errors="ignore")
        val = float(str(v).strip().replace("+", ""))
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _valid_lat(v: float | None) -> bool:
    return v is not None and math.isfinite(v) and -90.0 <= v <= 90.0


def _valid_lon(v: float | None) -> bool:
    return v is not None and math.isfinite(v) and -180.0 <= v <= 180.0


def dms_to_deg(v: Any, ref: str | None) -> float | None:
    if not v:
        return None
    try:
        out = float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0
        if not math.isfinite(out):
            return None
        if ref in ("S", "W"):
            out *= -1.0
        return out
    except Exception:
        return None


# ─── EXIF / XMP parsers ──────────────────────────────────────────────────────

def parse_standard_exif(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        with Image.open(path) as im:
            out["width"], out["height"] = im.size
            exif = im.getexif()
            if not exif:
                return out
            try:
                gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
            except Exception:
                gps = {}
            gps_map = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
            lat = dms_to_deg(gps_map.get("GPSLatitude"),  gps_map.get("GPSLatitudeRef"))
            lon = dms_to_deg(gps_map.get("GPSLongitude"), gps_map.get("GPSLongitudeRef"))
            alt = to_float(gps_map.get("GPSAltitude"))
            if gps_map.get("GPSAltitudeRef") in (b"\x01", 1):
                alt = -alt if alt is not None else None
            out["gps_lat_deg"] = lat if _valid_lat(lat) else None
            out["gps_lon_deg"] = lon if _valid_lon(lon) else None
            out["gps_alt_m"]   = alt
    except Exception as exc:
        out["exif_error"] = str(exc)
    return out


XMP_ATTR_RE = re.compile(rb'(?:drone-dji|xmp):([A-Za-z0-9_]+)="([^"]*)"')


def parse_dji_xmp(path: Path, max_bytes: int = 512 * 1024) -> dict[str, Any]:
    """Parse DJI XMP fields embedded in JPEG bytes without exiftool."""
    out: dict[str, Any] = {}
    try:
        with path.open("rb") as f:
            data = f.read(max_bytes)
    except Exception as exc:
        return {"xmp_error": str(exc)}
    for key_b, val_b in XMP_ATTR_RE.findall(data):
        out[key_b.decode("utf-8", errors="ignore")] = val_b.decode("utf-8", errors="ignore")
    normalized: dict[str, Any] = {}
    if "GpsLatitude" in out:
        lat = to_float(out["GpsLatitude"])
        if _valid_lat(lat):
            normalized["gps_lat_deg"] = lat
    # Prefer valid GpsLongitude; fall back to legacy DJI typo GpsLongtitude if empty/invalid/out-of-range.
    for lon_key in ("GpsLongitude", "GpsLongtitude"):
        if lon_key in out:
            lon = to_float(out[lon_key])
            if _valid_lon(lon):
                normalized["gps_lon_deg"] = lon
                break
    if "AbsoluteAltitude" in out:
        alt = to_float(out["AbsoluteAltitude"])
        if alt is not None:
            normalized["gps_alt_m"] = alt
    normalized["_raw_dji_xmp"] = out
    return normalized


# ─── AT-export.xml parser ────────────────────────────────────────────────────

def parse_gau_at_xml(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    root = ET.parse(path).getroot()
    out: dict[str, dict[str, Any]] = {}
    for photo in root.iter("Photo"):
        image_path = photo.findtext("ImagePath")
        if not image_path:
            continue
        base = os.path.basename(image_path.replace("\\", "/"))
        stem = os.path.splitext(base)[0]
        rec: dict[str, Any] = {}
        # GPS from AT ExifData (original drone GPS, not AT-refined position)
        gps = photo.find("./ExifData/GPS")
        if gps is not None:
            rec["gps_lat_deg"] = to_float(gps.findtext("Latitude"))
            rec["gps_lon_deg"] = to_float(gps.findtext("Longitude"))
            rec["gps_alt_m"]   = to_float(gps.findtext("Altitude"))
        out[base] = rec
        out[stem] = rec
    return out


def add_gps_enu_coordinates(rows: list[dict[str, Any]]) -> None:
    """Compute scene-centred ENU from valid WGS84 GPS. Stores gps_x/y/z_m."""
    gps_pts = []
    for row in rows:
        lat = row.get("gps_lat_deg")
        lon = row.get("gps_lon_deg")
        if _valid_lat(lat) and _valid_lon(lon):
            alt = row.get("gps_alt_m")
            alt_val = float(alt) if (alt is not None and math.isfinite(alt)) else 0.0
            gps_pts.append((float(lat), float(lon), alt_val))
    if not gps_pts:
        return
    lat0 = float(np.mean([p[0] for p in gps_pts]))
    lon0 = float(np.mean([p[1] for p in gps_pts]))
    alt0 = float(np.mean([p[2] for p in gps_pts]))
    earth = 6378137.0
    for row in rows:
        lat = row.get("gps_lat_deg")
        lon = row.get("gps_lon_deg")
        if not (_valid_lat(lat) and _valid_lon(lon)):
            continue
        alt = row.get("gps_alt_m")
        alt_val = float(alt) if (alt is not None and math.isfinite(alt)) else 0.0
        row["gps_x_m"] = math.radians(float(lon) - lon0) * earth * math.cos(math.radians(lat0))
        row["gps_y_m"] = math.radians(float(lat) - lat0) * earth
        row["gps_z_m"] = alt_val - alt0


# ─── row finaliser ───────────────────────────────────────────────────────────

def finalize_row(row: dict[str, Any]) -> dict[str, Any]:
    row["metadata_sources"] = ",".join(sorted(set(row.get("_sources", []))))
    return {k: row.get(k, "") for k in OUTPUT_FIELDS}


# ─── GauUscene extractor ─────────────────────────────────────────────────────

def extract_gau(images_dir: Path) -> list[dict[str, Any]]:
    at = parse_gau_at_xml(images_dir.parent / "AT-export.xml")
    rows = []
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        row = {"image_name": path.name, "_sources": []}
        exif = parse_standard_exif(path)
        row.update(exif)
        if exif.get("width"):
            row["_sources"].append("image_size")
        at_rec = at.get(path.name) or at.get(path.stem)
        if at_rec:
            row.update({key: value for key, value in at_rec.items() if value is not None})
            row["_sources"].append("AT-export")
        rows.append(row)
    add_gps_enu_coordinates(rows)
    return rows


def extract_exif_xmp(images_dir: Path, *, include_png: bool = False) -> list[dict[str, Any]]:
    """Extract WGS84 GPS from standard EXIF and DJI XMP tags and project to local ENU meters."""
    suffixes = {".jpg", ".jpeg", ".png"} if include_png else {".jpg", ".jpeg"}
    rows = []
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        row = {"image_name": path.name, "_sources": []}
        exif = parse_standard_exif(path)
        row.update(exif)
        if exif:
            row["_sources"].append("EXIF")
        xmp = parse_dji_xmp(path)
        for key, value in xmp.items():
            if not key.startswith("_") and value not in (None, ""):
                row[key] = value
        if xmp.get("_raw_dji_xmp"):
            row["_sources"].append("DJI_XMP")
        rows.append(row)
    add_gps_enu_coordinates(rows)
    return rows


def extract_urban(images_dir: Path) -> list[dict[str, Any]]:
    return extract_exif_xmp(images_dir, include_png=False)


def extract_custom(images_dir: Path) -> list[dict[str, Any]]:
    return extract_exif_xmp(images_dir, include_png=True)


# ─── UseGeo extractor ───────────────────────────────────────────────────────

# UseGeo image trigger times are UTC-like seconds of day, while the continuous
# trajectory uses GPS time. GPS was 18 seconds ahead of UTC on 2021-04-23.
USEGEO_GPS_UTC_OFFSET_S = 18.0


def _load_usegeo_trajectory(path: Path) -> np.ndarray:
    """Load projected X/Y/Z and GPS time from a UseGeo trajectory."""
    trajectory = np.loadtxt(path, dtype=np.float64, usecols=(0, 1, 2, 3))
    if trajectory.ndim == 1:
        trajectory = trajectory[None, :]
    if trajectory.shape[0] < 2 or not np.isfinite(trajectory).all():
        raise ValueError(f"Invalid UseGeo trajectory: {path}")
    order = np.argsort(trajectory[:, 3])
    trajectory = trajectory[order]
    if np.any(np.diff(trajectory[:, 3]) <= 0):
        raise ValueError(f"UseGeo trajectory timestamps are not unique: {path}")
    return trajectory


_USEGEO_FNAME_TIME_RE = re.compile(r"_(\d{2})-(\d{2})-(\d{2})_S")


def _usegeo_filename_seconds(name: str) -> float | None:
    """Seconds-of-day parsed from a UseGeo image filename (local capture time)."""
    match = _USEGEO_FNAME_TIME_RE.search(name)
    if not match:
        return None
    hours, minutes, seconds = (int(v) for v in match.groups())
    return float(hours * 3600 + minutes * 60 + seconds)


def _load_usegeo_triggers(
    path: Path,
) -> tuple[bool, dict[str, tuple[float | None, np.ndarray | None]]]:
    """Parse a UseGeo exterior-orientation file.

    Two column layouts exist across datasets:
      * eors_couple.txt: PointLabel GPSTime X0 Y0 Z0 omega phi kappa  (has GPSTime)
      * eors.txt:        PointLabel X0 Y0 Z0 omega phi kappa          (no GPSTime)

    Returns (has_gpstime, {image_name: (gpstime_or_None, xyz_or_None)}).
    """
    has_gpstime: bool | None = None
    records: dict[str, tuple[float | None, np.ndarray | None]] = {}
    with path.open() as f:
        for line in f:
            fields = line.split()
            if not fields or fields[0].startswith("#") or len(fields) < 7:
                continue
            if has_gpstime is None:
                has_gpstime = len(fields) >= 8
            name = Path(fields[0]).name
            if has_gpstime:
                records[name] = (to_float(fields[1]), None)
            else:
                xyz = [to_float(fields[i]) for i in (1, 2, 3)]
                pos = np.array(xyz, float) if all(v is not None for v in xyz) else None
                records[name] = (None, pos)
    return bool(has_gpstime), records


def _calibrate_usegeo_time_offset(
    records: dict[str, tuple[float | None, np.ndarray | None]],
    trajectory: np.ndarray,
) -> float | None:
    """Fit the constant filename-seconds -> trajectory-time offset.

    When an exterior-orientation file lacks GPSTime, image capture time is only
    available from the filename (local seconds of day). The offset to trajectory
    GPS time (timezone + leap second + camera-clock bias) is a single scalar with
    sub-second jitter; recover it by matching each image's known X/Y/Z position to
    the nearest trajectory sample. Only the scalar clock offset comes from these
    positions — the emitted priors are the independent trajectory samples.
    """
    traj_xyz = trajectory[:, :3]
    traj_time = trajectory[:, 3]
    deltas: list[float] = []
    for name, (_, pos) in records.items():
        seconds = _usegeo_filename_seconds(name)
        if seconds is None or pos is None:
            continue
        nearest = int(np.argmin(np.sum((traj_xyz - pos) ** 2, axis=1)))
        deltas.append(traj_time[nearest] - seconds)
    if not deltas:
        return None
    return float(np.median(deltas))


def _resolve_usegeo_trajectory_times(
    trigger_path: Path,
    trajectory: np.ndarray,
    gps_utc_offset_s: float,
) -> tuple[dict[str, float], str]:
    """Map image name -> trajectory GPS time, handling both eors layouts."""
    has_gpstime, records = _load_usegeo_triggers(trigger_path)
    if has_gpstime:
        times = {
            name: gpstime + gps_utc_offset_s
            for name, (gpstime, _) in records.items()
            if gpstime is not None
        }
        return times, "gpstime"
    offset = _calibrate_usegeo_time_offset(records, trajectory)
    if offset is None:
        return {}, "uncalibrated"
    times = {
        name: seconds + offset
        for name in records
        if (seconds := _usegeo_filename_seconds(name)) is not None
    }
    return times, f"filename{offset:+.2f}s"


def _interpolate_usegeo_position(trajectory: np.ndarray, query_time: float) -> np.ndarray | None:
    times = trajectory[:, 3]
    if query_time < times[0] or query_time > times[-1]:
        return None
    return np.array([
        np.interp(query_time, times, trajectory[:, axis])
        for axis in range(3)
    ])


def extract_usegeo(
    img_dir: Path, gps_utc_offset_s: float = USEGEO_GPS_UTC_OFFSET_S,
) -> list[dict[str, Any]]:
    """Interpolate GNSS positions at the image capture times."""
    scene_dir = img_dir.parent
    cam_dir = scene_dir / "Camera_Inputs"
    trigger_path = cam_dir / "eors_couple.txt"
    if not trigger_path.exists():
        trigger_candidates = sorted(cam_dir.glob("eors*.txt"))
        trigger_path = trigger_candidates[0] if trigger_candidates else None
    trajectory_paths = sorted(scene_dir.glob("trajectory*.txt"))
    if trigger_path is None or len(trajectory_paths) != 1:
        raise ValueError(f"Expected an eors file and one GNSS trajectory in {scene_dir}")

    trajectory = _load_usegeo_trajectory(trajectory_paths[0])
    image_trajectory_times, time_source = _resolve_usegeo_trajectory_times(
        trigger_path, trajectory, gps_utc_offset_s
    )
    images = sorted(
        path for path in img_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    rows: list[dict[str, Any]] = []
    missing_time: list[str] = []
    outside_trajectory: list[str] = []
    for path in images:
        row: dict[str, Any] = {
            "image_name": path.name,
            "_sources": [],
        }

        trajectory_time = image_trajectory_times.get(path.name)
        if trajectory_time is None:
            missing_time.append(path.name)
            rows.append(row)
            continue

        position = _interpolate_usegeo_position(trajectory, trajectory_time)
        if position is None:
            outside_trajectory.append(path.name)
            rows.append(row)
            continue

        row["gps_source_x_m"] = float(position[0])
        row["gps_source_y_m"] = float(position[1])
        row["gps_source_z_m"] = float(position[2])
        row["gps_time_s"] = trajectory_time
        row["_sources"].append("UseGeo_GNSS_IMU_trajectory")
        rows.append(row)

    valid_rows = [row for row in rows if row.get("gps_source_x_m") is not None]
    if valid_rows:
        origin = np.mean([
            [row["gps_source_x_m"], row["gps_source_y_m"], row["gps_source_z_m"]]
            for row in valid_rows
        ], axis=0)
        for row in valid_rows:
            row["gps_x_m"] = row["gps_source_x_m"] - float(origin[0])
            row["gps_y_m"] = row["gps_source_y_m"] - float(origin[1])
            row["gps_z_m"] = row["gps_source_z_m"] - float(origin[2])

    if missing_time or outside_trajectory:
        print(
            f"  WARNING UseGeo/{scene_dir.name}: "
            f"missing trigger={len(missing_time)}, outside trajectory={len(outside_trajectory)}"
        )
    print(
        f"  UseGeo/{scene_dir.name}: {len(rows)} frames, GPS={len(valid_rows)} "
        f"[time={time_source}]"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        default=None,
        help="Registered benchmark scene (e.g. lfls, campus, usegeo1); prepares metadata/ automatically.",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Benchmark dataset root used with --scene (defaults to $DATA_ROOT or ./data).",
    )
    parser.add_argument(
        "--dataset",
        choices=["custom", "gauuscene", "urbanscene3d", "usegeo"],
        default=None,
        help="Use 'custom' to extract EXIF/DJI XMP geotags from your own UAV photos.",
    )
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--usegeo-gps-utc-offset", type=float, default=USEGEO_GPS_UTC_OFFSET_S)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Write CSV even if some custom images lack valid horizontal GPS coordinates.",
    )
    args = parser.parse_args()

    if args.scene:
        import sys
        repo_root = Path(__file__).resolve().parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from algos.scenes import resolve_scene

        spec = resolve_scene(args.scene, data_root=args.data_root)
        if spec.family == "urbanscene3d":
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from prepare_urbanscene3d import build_flat, build_gt

            # Always generate flat symlinks and GT JSON under metadata/ so DATA_ROOT stays strictly read-only.
            old_to_new = build_flat(spec.raw_img_dir, spec.img_dir)
            n_gt, missing = build_gt(spec.pixsfm_dir, old_to_new, spec.gt_json)
            print(
                f"[URBANSCENE3D] {spec.name}: {len(old_to_new)} flat images -> {spec.img_dir}, "
                f"{n_gt} GT poses -> {spec.gt_json} (missing={missing})"
            )
        dataset = spec.family
        images_dir = args.images or spec.img_dir
        out_csv = args.out or spec.meta_csv
    else:
        if not (args.dataset and args.images and args.out):
            parser.error("Provide either --scene <name> or all of --dataset, --images, and --out.")
        dataset = args.dataset
        images_dir = args.images
        out_csv = args.out

    if dataset == "custom":
        rows = extract_custom(images_dir)
    elif dataset == "gauuscene":
        rows = extract_gau(images_dir)
    elif dataset == "urbanscene3d":
        rows = extract_urban(images_dir)
    else:
        rows = extract_usegeo(images_dir, args.usegeo_gps_utc_offset)

    missing_gps = [
        row["image_name"]
        for row in rows
        if not (
            math.isfinite(row.get("gps_x_m", math.nan))
            and math.isfinite(row.get("gps_y_m", math.nan))
        )
    ]
    valid_count = len(rows) - len(missing_gps)
    if not valid_count:
        parser.error(f"No image geotags found in {images_dir}")
    if dataset == "custom" and missing_gps and not args.allow_missing:
        preview = ", ".join(missing_gps[:10])
        suffix = f" ... (+{len(missing_gps) - 10} more)" if len(missing_gps) > 10 else ""
        parser.error(
            f"{len(missing_gps)}/{len(rows)} custom images lack valid GPS coordinates "
            f"({preview}{suffix}). Fix or remove them before running Aero3R, "
            "or pass --allow-missing to write a partial CSV."
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: clean_str(value) for key, value in finalize_row(row).items()})
    print(f"[GEOTAGS] {valid_count}/{len(rows)} images with horizontal coordinates -> {out_csv}")


if __name__ == "__main__":
    main()
