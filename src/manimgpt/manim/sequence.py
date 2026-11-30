"""Assemble approved clips without rerendering them."""

from fractions import Fraction
from pathlib import Path
from shutil import copyfile, which
import json
import os
import subprocess
from tempfile import TemporaryDirectory

from manimgpt.config import ManimGPTError, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.manim.visual_workflow import release_status, render_report, report_video, video_digest
from manimgpt.models.loader import heavy_work_lock


def _run(executable, *args, cwd=None):
    try:
        result = subprocess.run([executable, *map(str, args)], check=True, capture_output=True,
                                text=True, timeout=90, cwd=cwd)
    except subprocess.CalledProcessError as exc:
        raise ManimGPTError(f"Video assembly failed: {exc.stderr[-500:]}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ManimGPTError(f"Video assembly failed: {exc}") from exc
    return result.stdout


def _probe(ffprobe, video):
    stream = json.loads(_run(ffprobe, "-v", "error", "-show_streams", "-of", "json", video))["streams"]
    if len(stream) != 1 or stream[0]["codec_type"] != "video":
        raise ManimGPTError("Assembly requires a single video stream per clip.")
    return stream[0]


def assemble(project, run_ids):
    if not 2 <= len(run_ids) <= 50:
        raise ManimGPTError("Choose 2 to 50 reviewed 720p Studio renders in order.")
    ffmpeg, ffprobe = which("ffmpeg"), which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ManimGPTError("Video assembly requires ffmpeg and ffprobe.")
    run = run_directory(project, "sequence")
    output = run / "sequence.mp4"
    items = []
    with heavy_work_lock(project, "assemble reviewed Manim clips"), TemporaryDirectory(dir=run) as scratch:
        staging = Path(scratch)
        position = Fraction(0)
        profile = None
        for index, run_id in enumerate(run_ids):
            folder, report = render_report(project, run_id)
            if release_status(report) == "draft":
                raise ManimGPTError(f"Review the final 720p clip for {run_id} before assembly.")
            video = report_video(folder, report)
            meta = _probe(ffprobe, video)
            clip_profile = tuple(meta.get(key) for key in ("codec_name", "profile", "width", "height", "pix_fmt",
                                                            "r_frame_rate", "time_base"))
            if profile is not None and clip_profile != profile:
                raise ManimGPTError("Use clips with the same export profile.")
            profile = clip_profile
            name = f"clip-{index:02}.mp4"
            staged = staging / name
            try:
                os.link(video, staged)
            except OSError:
                copyfile(video, staged)
            duration = int(meta["duration_ts"]) * Fraction(meta["time_base"])
            items.append({"run": folder.name, "file": name, "source_sha256": report["source_sha256"],
                          "video_sha256": report["video_sha256"], "start_s": float(position),
                          "duration_s": float(duration), "spec": report.get("scene_spec"),
                          "profile": report["render_settings"]})
            position += duration
        (staging / "clips.txt").write_text("".join(
            f"file {item['file']}\nduration {item['duration_s']:.9f}\n" for item in items), encoding="ascii")
        temporary_video = staging / "sequence.mp4"
        _run(ffmpeg, "-v", "error", "-f", "concat", "-safe", "1", "-i", "clips.txt",
             "-map", "0:v:0", "-c", "copy", temporary_video, cwd=staging)
        compiled = _probe(ffprobe, temporary_video)
        frame_time = Fraction(1, 1) / Fraction(compiled["r_frame_rate"])
        if abs(int(compiled["duration_ts"]) * Fraction(compiled["time_base"]) - position) > frame_time:
            raise ManimGPTError("The assembled duration differs from the source timeline.")
        joins = []
        for index, item in enumerate(items[1:], 1):
            before, after = run / f"join-{index:02}-before.png", run / f"join-{index:02}-after.png"
            for path, timestamp in ((before, max(0, item["start_s"] - float(frame_time))),
                                    (after, item["start_s"])):
                _run(ffmpeg, "-v", "error", "-ss", f"{timestamp:.6f}", "-i", temporary_video,
                     "-frames:v", "1", "-vf", "scale=640:-2", path)
                if not path.is_file():
                    raise ManimGPTError("Could not capture an assembly boundary.")
            joins.append({"timestamp_s": item["start_s"], "before": str(before), "after": str(after)})
        temporary_video.replace(output)
    report = {"kind": "scene sequence", "status": "draft", "video": str(output),
              "video_sha256": video_digest(output), "clips": items, "joins": joins,
              "duration_s": float(position)}
    write_json(run / "report.json", report)
    return {"run": str(run), **report}
