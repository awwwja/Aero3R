"""Compact Rich progress logger and unified run.log writer for Aero3R."""

from __future__ import annotations

import io
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
ERROR_RE = re.compile(r"^(?:\[(?:ERROR|ERR)\]|Traceback|Missing |(?:\w*Error|\w*Exception):)")
WARNING_RE = re.compile(r"\bwarn(?:ing)?\b|\w+Warning:", re.IGNORECASE)
IGNORED_WARNINGS = (
    "FutureWarning: You are using `torch.load`",
    "weights_only=False",
)

COUNTERS = (
    (r"^\[(\d+/\d+)\] elapsed=", "DINOv3 features"),
    (r"^\[DINO worker (\d+)\]\[(\d+/\d+)\] elapsed=", "DINOv3 worker {}"),
    (r"^\[VLAD\] (\d+/\d+) ", "VLAD aggregation"),
    (r"^\[ANCHORS\] (\d+/\d+) ", "Expand shared anchors"),
    (r"^\[VGGT-OMEGA INPUT\] (\d+/\d+) ", "Preprocess RGB"),
    (r"^\[INFERENCE\] completed context (\d+/\d+) ", "Context inference"),
    (r"^\[MULTI-GPU\] received chunk \d+ \((\d+/\d+)\) ", "Context inference"),
    (r"^\[ALIGNMENT\] completed (\d+/\d+) ", "Context alignment"),
    (r"^\[EXPORT\] PLY (\d+/\d+) ", "Write dense PLY"),
)

BLOCKING = {
    "setup.descriptor_weights": "Load DINOv3 weights",
    "setup.backbone_weights": "Load backbone weights",
    "input.images": "Preprocess RGB",
    "context.graph": "Build geo-visibility graph",
    "context.partition": "Louvain partition",
    "organization.sequence": "Build assembly tree",
    "output.prepare": "Prepare output geometry",
    "output.unproject": "Unproject depth maps",
    "output.write": "Export reconstruction",
    "eval.match": "Match camera poses",
    "eval.pose": "Evaluate camera poses",
    "eval.voxel": "Voxelize point clouds",
    "eval.accuracy": "Point accuracy",
    "eval.completeness": "Point completeness",
}


def fmt_time(seconds: float) -> str:
    if 0 < seconds < 0.01:
        return f"{seconds * 1000:.1f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m{rem:04.1f}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h{int(minutes):02d}m{rem:04.1f}s"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class _WhenTotal(ProgressColumn):
    def __init__(self, column: ProgressColumn):
        super().__init__(table_column=column.get_table_column())
        self.column = column

    def render(self, task):
        return self.column.render(task) if task.total is not None else Text("")


class _ActivityColumn(ProgressColumn):
    def __init__(self):
        super().__init__()
        self.bar = BarColumn(bar_width=18, complete_style="cyan", finished_style="green")
        self.spinner = SpinnerColumn(style="cyan")

    def render(self, task):
        return self.spinner.render(task) if task.total is None else self.bar.render(task)


class _StreamBridge(io.TextIOBase):
    """Line-buffered stdout interceptor that feeds PipelineLogger."""

    def __init__(self, logger: "PipelineLogger"):
        self._logger = logger
        self._buf = ""

    @property
    def encoding(self) -> str:
        return "utf-8"

    def isatty(self) -> bool:
        return False

    def write(self, data: str) -> int:
        if not data:
            return 0
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._logger.handle_line(line)
        return len(data)

    def flush(self) -> None:
        if self._buf:
            self._logger.handle_line(self._buf)
            self._buf = ""


class PipelineLogger:
    def __init__(self, output_dir: Path, mode: str | None = None):
        if mode is None:
            mode = os.getenv("AERO3R_LOG_LEVEL") or (
                "debug" if os.getenv("AERO3R_VERBOSE") == "1" else "standard"
            )
        if mode not in ("quiet", "standard", "debug"):
            raise ValueError("AERO3R_LOG_LEVEL must be quiet, standard, or debug")
        self.mode = mode
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "run.log"
        self._log_file = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._real_stdout = sys.stdout
        self.console = Console(file=self._real_stdout, highlight=False, markup=False)
        self.live_enabled = self.console.is_terminal and mode == "standard"
        self.progress = Progress(
            TextColumn("  {task.description:<22}", markup=False),
            _ActivityColumn(),
            _WhenTotal(MofNCompleteColumn()),
            _WhenTotal(TaskProgressColumn()),
            TimeElapsedColumn(),
            console=self.console,
            transient=True,
            disable=not self.live_enabled,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self.tasks: dict[str, int] = {}
        self._progress_started = False
        self.seen_warnings: set[str] = set()
        self.dense_points: int | None = None
        self.exported_cameras: str | None = None
        self.pose_dir: Path | None = None
        self.pointcloud_dir: Path | None = None

    def close(self) -> None:
        self.clear_tasks()
        if not self._log_file.closed:
            self._log_file.close()

    def log_raw(self, line: str) -> None:
        self._log_file.write(line + "\n")

    def log_session_header(self, scene: str, model: str) -> None:
        ts = datetime.now().astimezone().isoformat(timespec="seconds")
        self.log_raw(f"\n=== Aero3R | scene={scene} | model={model} | started={ts} ===")

    def emit(
        self,
        text: str,
        style: str | None = None,
        *,
        always: bool = False,
        to_log: bool = False,
    ) -> None:
        if to_log:
            self.log_raw(text)
        if self.mode != "quiet" or always:
            target = self.progress.console if self._progress_started else self.console
            target.print(Text(text, style=style or "", overflow="ignore"), soft_wrap=True)

    def _start_task(self, name: str, total: int | None = None) -> None:
        if not self.live_enabled or name in self.tasks:
            return
        if not self._progress_started:
            self.progress.start()
            self._progress_started = True
        self.tasks[name] = self.progress.add_task(name, total=total)

    def _finish_task(self, name: str) -> None:
        task_id = self.tasks.pop(name, None)
        if task_id is None:
            return
        self.progress.remove_task(task_id)
        if self._progress_started:
            self.progress.refresh()

    def clear_tasks(self) -> None:
        for task_id in list(self.tasks.values()):
            self.progress.remove_task(task_id)
        self.tasks.clear()
        if self._progress_started:
            self.progress.stop()
            self._progress_started = False

    def handle_line(self, raw: str) -> None:
        clean = ANSI_RE.sub("", raw)
        self.log_raw(clean)
        line = clean.strip()
        if not line:
            return

        if self.mode == "debug":
            self.console.print(Text(line, overflow="ignore"), soft_wrap=True)

        if line.startswith("[OUTPUT WRITING] Writing PLY: "):
            parts = line.split()
            if len(parts) >= 2 and parts[-2].isdigit():
                self.dense_points = int(parts[-2])
        elif line.startswith("[OUTPUT WRITING] Exported "):
            parts = line.split()
            if len(parts) >= 4:
                self.exported_cameras = parts[3]
        elif line.startswith("[POSE] wrote "):
            self.pose_dir = Path(line.split(" wrote ", 1)[1].strip())
        elif line.startswith("[POINT] wrote "):
            self.pointcloud_dir = Path(line.split(" wrote ", 1)[1].strip())

        if self.mode != "debug":
            if ERROR_RE.search(line):
                self.clear_tasks()
                self.emit(f"  ERR   {line}", style="red", always=True)
                return
            if WARNING_RE.search(line) and not any(tok in line for tok in IGNORED_WARNINGS):
                if line not in self.seen_warnings:
                    self.seen_warnings.add(line)
                    self.emit(f"  WARN  {line}", style="yellow")
                return

        if not self.live_enabled:
            return

        if match := re.fullmatch(r"\[TIME\] (\S+) (started|elapsed=([\d.]+)s)", line):
            operation, _, elapsed = match.groups()
            if operation in BLOCKING:
                name = BLOCKING[operation]
                if elapsed is None:
                    self._start_task(name)
                else:
                    self._finish_task(name)
            return

        for pattern, label in COUNTERS:
            if match := re.match(pattern, line):
                completed, total = map(int, match.groups()[-1].split("/"))
                name = label.format(*match.groups())
                self._start_task(name, total=total)
                self.progress.update(self.tasks[name], completed=completed, total=total)
                if completed >= total and name != BLOCKING["input.images"]:
                    self._finish_task(name)
                return

    @contextmanager
    def capture_stage(self, title: str):
        self.log_raw(f"\n--- {title} ---")
        bridge = _StreamBridge(self)
        prev_stdout = sys.stdout
        sys.stdout = bridge
        try:
            yield
        finally:
            bridge.flush()
            sys.stdout = prev_stdout
            self.clear_tasks()


def format_context_summary(chunks_path: Path, wall: float) -> str:
    data = _read_json(chunks_path)
    meta = data.get("meta", {})
    sizes = [len(v) for v in data.get("chunks", {}).values()]
    n_frames = meta.get("num_frames", 0)
    n_chunks = len(sizes)
    dup = meta.get("duplication_ratio")
    size_part = (
        f"size {min(sizes)}-{max(sizes)}, mean {sum(sizes) / n_chunks:.1f}"
        if sizes
        else "empty"
    )
    if dup is not None:
        size_part += f", {dup:.2f}x"

    params = []
    if meta.get("R_graph") is not None:
        params.append(f"R={float(meta['R_graph']):.1f}m")
    if meta.get("tau_graph") is not None:
        params.append(f"tau={float(meta['tau_graph']):.2f}")
    if meta.get("resolution") is not None:
        params.append(f"gamma={float(meta['resolution']):g}")

    overlaps = [
        len(edge.get("shared_frames", ()))
        for nbrs in data.get("adjacency", {}).values()
        for edge in nbrs.values()
    ]
    edge_part = ""
    if overlaps:
        edge_count = len(overlaps) // 2 or len(overlaps)
        ov_str = (
            f"{min(overlaps)}"
            if min(overlaps) == max(overlaps)
            else f"{min(overlaps)}-{max(overlaps)}"
        )
        edge_part = f" | {edge_count} edges (overlap {ov_str})"

    parts = [f"{n_frames:,} images -> {n_chunks} contexts ({size_part})"]
    if params:
        parts.append(", ".join(params))
    return " | ".join(parts) + edge_part + f" [{fmt_time(wall)}]"


def format_reconstruction_summary(log: PipelineLogger, output: Path, wall: float) -> str:
    stats = _read_json(output / "stats.json")
    timings = stats.get("timing_seconds", {})
    mem = stats.get("memory_mib", {})

    counts = []
    if log.exported_cameras:
        counts.append(f"{log.exported_cameras} cameras")
    if log.dense_points is not None:
        counts.append(f"{log.dense_points:,} points")

    time_bits = []
    for key, label in (
        ("inference_compute", "inf"),
        ("alignment_core", "align"),
        ("output_write", "export"),
    ):
        if key in timings:
            time_bits.append(f"{label} {fmt_time(float(timings[key]))}")

    parts = []
    if counts:
        parts.append(", ".join(counts))
    if time_bits:
        parts.append(", ".join(time_bits))
    peak_mib = float(mem.get("reconstruction_peak", 0.0))
    if peak_mib > 0:
        parts.append(f"peak VRAM {peak_mib / 1024.0:.2f} GiB")
    return " | ".join(parts) + f" [{fmt_time(wall)}]"


def format_eval_summaries(
    log: PipelineLogger,
    output: Path,
    *,
    scene_family: str | None = None,
) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    quiet_bits: list[str] = []

    pose_dir = log.pose_dir or (output / "eval/pose")
    pose_file = pose_dir / "pose_metrics.json"
    if pose_file.is_file():
        pose = _read_json(pose_file)
        ate = pose["ate_translation_m"]
        are = pose["absolute_rotation_deg"]
        unit = pose.get("translation_unit") or ("n.u." if scene_family == "urbanscene3d" else "m")
        prec = 4 if unit == "n.u." else 3
        rpe = pose.get("rpe", {})
        rpe_str = ""
        if rpe:
            delta = "100" if "100" in rpe else str(max(int(k) for k in rpe))
            entry = rpe[delta]
            rpe_str = (
                f" | RPE@{delta} {entry['translation_m']['mean']:.{prec}f} {unit} / "
                f"{entry['rotation_deg']['mean']:.3f} deg"
            )
        matched = f"({pose['matched_pose_count']}/{pose['gt_pose_count']} matched)"
        ate_rmse = ate.get("rmse", ate["mean"])
        lines.append(
            f"  Pose   ATE {ate_rmse:.{prec}f} {unit} rmse (mean {ate['mean']:.{prec}f}) | "
            f"ARE {are['mean']:.3f} deg{rpe_str} {matched}"
        )
        quiet_bits.append(f"ATE {ate_rmse:.{prec}f} {unit}, ARE {are['mean']:.3f} deg")

    pc_dir = log.pointcloud_dir or (output / "eval/pointcloud")
    pc_file = pc_dir / "pointcloud_metrics.json"
    if pc_file.is_file():
        pc = _read_json(pc_file)
        acc = pc["accuracy_pred_to_gt_m"]["mean"]
        comp = pc["completeness_gt_to_pred_m"]["mean"]
        cd = pc["chamfer_l1_m"]
        fscore_bits = []
        for thr in ("1.0", "2.0", "5.0"):
            if thr in pc.get("fscore", {}):
                fscore_bits.append(f"F@{float(thr):g}m {100.0 * pc['fscore'][thr]['fscore']:.1f}%")
        f_str = f" | {' '.join(fscore_bits)}" if fscore_bits else ""
        lines.append(f"  LiDAR  Acc {acc:.3f} m | Comp {comp:.3f} m | CD-L1 {cd:.3f} m{f_str}")
        quiet_bits.append(f"CD-L1 {cd:.3f}m")

    return lines, quiet_bits


def collect_artifacts(output: Path, chunks: Path) -> list[str]:
    names: list[str] = []
    candidates = (
        (chunks, chunks.name if chunks.parent.resolve() == output.resolve() else str(chunks)),
        (output / "colmap", "colmap/"),
        (output / "points.ply", "points.ply"),
        (output / "stats.json", "stats.json"),
        (output / "eval", "eval/"),
        (output / "run.log", "run.log"),
    )
    for path, label in candidates:
        if path.exists():
            names.append(label)
    return names
