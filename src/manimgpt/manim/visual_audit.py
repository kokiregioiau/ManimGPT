"""Bounded local frame inspection for the pinned Cairo renderer."""

from itertools import combinations
from fractions import Fraction
from pathlib import Path
from weakref import WeakKeyDictionary

if __package__:
    from .frame_evidence import DarkTimeline, MIN_DARK_SECONDS, MotionTimeline
else:  # Loaded by the isolated Windows render worker.
    from frame_evidence import DarkTimeline, MIN_DARK_SECONDS, MotionTimeline

AUDIT_VERSION = "visual-v6"
MIN_PAINT_OPACITY = 0.20


def compare_text(value):
    return "".join(str(value).split())


def line_crosses(segment, box):
    """Clip a line to the interior of an axis-aligned label rectangle."""
    start, end = segment
    low, high = 0.0, 1.0
    for first, last, minimum, maximum in zip(start, end, box[:2], box[2:]):
        delta = last - first
        if not delta:
            if not minimum < first < maximum:
                return False
            continue
        a, b = sorted(((minimum - first) / delta, (maximum - first) / delta))
        low, high = max(low, a), min(high, b)
    return low < high


def glyph_points(mobject):
    """Use painted glyphs, excluding a label's opaque backing plate."""
    background = getattr(mobject, "background_rectangle", None)
    for part in mobject.family_members_with_points():
        if part is background or not hasattr(part, "get_fill_opacity"):
            continue
        fill_visible = part.get_fill_opacity() >= MIN_PAINT_OPACITY
        stroke_visible = part.get_stroke_opacity() >= MIN_PAINT_OPACITY and part.get_stroke_width() > 0
        if fill_visible or stroke_visible:
            yield part.points


class FrameReview:
    def __init__(self, scene, directory: Path, contract, *, comparison_at=None):
        self.scene = scene
        self.directory = directory
        self.contract = contract
        self.frames = []
        self.findings = {}
        self.steps = set()
        self.keyframes = set()
        self.checked_frames = 0
        self.error = None
        self.timeline = DarkTimeline()
        self.motion_timeline = MotionTimeline()
        self.previous_motion_frame = None
        self.frozen_evidence = {}
        self.dark_frames = {}
        self.label_ids = WeakKeyDictionary()
        self.next_label_id = 1
        self.active_issues = set()
        self.motion = {}
        self.motion_beats = {}
        self.first_visible_labels = {}
        self.comparison_at = comparison_at
        self.comparison_frame = None

    def install(self):
        renderer = self.scene.renderer
        add_frame = renderer.add_frame

        def inspect(frame, num_frames=1):
            if self.error is None and not renderer.skip_animations:
                try:
                    self.inspect(frame, num_frames)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
            return add_frame(frame, num_frames)

        renderer.add_frame = inspect

    def inspect(self, frame, num_frames):
        import numpy as np

        renderer = self.scene.renderer
        camera = renderer.camera
        width, height = camera.pixel_width, camera.pixel_height
        step = getattr(self.scene, "_mg_step", "") if self.contract else ""
        step = step or f"animation-{renderer.num_plays + 1}"
        if step.startswith("animation-"):
            stable = num_frames > 1
        else:
            stable = self.scene.is_current_animation_frozen_frame()
        start = self.checked_frames / camera.frame_rate
        end = (self.checked_frames + num_frames) / camera.frame_rate
        timestamp = round(start, 4)
        members = self.scene.get_mobject_family_members()
        active = {id(mob) for mob in members}
        roles = getattr(self.scene, "_mg_roles", {}) if self.contract else {}
        findings = []
        active_issues = set()

        def add(kind, objects, detail, *, severity="high"):
            key = (kind, *objects)
            if key in active_issues:
                return
            active_issues.add(key)
            previous = self.findings.get(key)
            if previous is None:
                findings.append((key, {"id": "-".join(key), "kind": kind, "severity": severity, "step": step,
                                       "objects": list(objects), "timestamp_s": timestamp, "detail": detail,
                                       "intervals": [{"start_s": timestamp, "end_s": round(end, 4), "step": step}],
                                       "settled": stable}))
                return
            spans = previous["intervals"]
            if key in self.active_issues and spans[-1]["step"] == step and spans[-1]["end_s"] == timestamp:
                spans[-1]["end_s"] = round(end, 4)
            elif len(spans) < 20:
                spans.append({"start_s": timestamp, "end_s": round(end, 4), "step": step})
            if stable and not previous["settled"] and step == previous["step"]:
                findings.append((key, previous | {"timestamp_s": timestamp, "settled": True}))

        def bounds(mobject, *, label=False):
            if label:
                painted = list(glyph_points(mobject))
                points = np.concatenate(painted) if painted else ()
            else:
                points = mobject.get_all_points()
            if not len(points) or not np.isfinite(points).all():
                return None
            screen = camera.points_to_pixel_coords(mobject, points)
            left, top = screen.min(axis=0)
            right, bottom = screen.max(axis=0)
            return left, top, right, bottom

        labels = [(name, mob) for name, mob in roles.items() if name.startswith("label_")]
        if not self.contract:
            for mob in members:
                if not (hasattr(mob, "original_text") or hasattr(mob, "tex_strings")):
                    continue
                if mob not in self.label_ids:
                    self.label_ids[mob] = self.next_label_id
                    self.next_label_id += 1
                labels.append((f"text-{self.label_ids[mob]}", mob))
        boxes = {}
        label_values = {}
        for name, mob in labels[:64]:
            if id(mob) not in active:
                continue
            box = bounds(mob, label=True)
            if box is None:
                continue
            left, top, right, bottom = box
            boxes[name] = box
            label_values[name] = str(getattr(mob, "original_text", getattr(mob, "tex_string", "")))[:240]
            if name in self.contract.get("instant_labels", ()) and name not in self.first_visible_labels:
                self.first_visible_labels[name] = {
                    "step": step, "timestamp_s": timestamp,
                    "height_at_720p": round(float(bottom - top) * 720 / height, 2),
                    "frame": self.save_frame(frame, timestamp, step, 24),
                }
            if left < -1 or top < -1 or right > width + 1 or bottom > height + 1:
                add("clipping", (name,), "The label extends beyond the camera frame.")
            region = self.contract.get("regions", {}).get(name)
            if region:
                corners = camera.points_to_pixel_coords(mob, np.array([(*region[:2], 0), (*region[2:], 0)]))
                min_x, min_y = corners.min(axis=0)
                max_x, max_y = corners.max(axis=0)
                if left < min_x or right > max_x or top < min_y or bottom > max_y:
                    add("layout_region", (name,), "The label extends outside its storyboard region.")
            if self.contract and (stable or name in self.contract.get("instant_labels", ())):
                if (bottom - top) * 720 / height < 16:
                    add("small_text", (name,), "The displayed label height is below 16 px at 720p.")
        if self.timeline.observe(frame, start, end, visible_label=bool(boxes)):
            dark_start = round(self.timeline.start, 4)
            if dark_start not in self.dark_frames:
                self.dark_frames[dark_start] = self.save_frame(frame, timestamp, step, 24)
        expected_motion = self.contract.get("motion", {}).get(step)
        if expected_motion:
            span = self.motion_beats.get(step)
            if span is None:
                span = {"start_s": timestamp, "frame": self.save_frame(frame, timestamp, step, 24)}
                self.motion_beats[step] = span
            span["end_s"] = round(end, 4)
        if expected_motion or self.motion_timeline.step:
            watching = bool(expected_motion) and not stable
            span = self.motion_timeline.observe(frame, start, end, step if watching else None)
            if span and self.previous_motion_frame is not None:
                pixels, last_s, last_step = self.previous_motion_frame
                key = (span["step"], span["start_s"])
                self.frozen_evidence[key] = self.save_frame(pixels, last_s, last_step, 24)
            self.previous_motion_frame = (frame.copy(), timestamp, step) if watching else None
        for (first, a), (second, b) in combinations(boxes.items(), 2):
            area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if smaller and area > 0.10 * smaller:
                add("label_overlap", (first, second), "The labels overlap by over 10% of the smaller label.")
        guides = roles.get("guides", ())
        for guide in guides:
            if id(guide) not in active:
                continue
            if not any(np.asarray(dash.get_stroke_opacity()).max() >= 0.15 for dash in guide.submobjects):
                continue
            segment = camera.points_to_pixel_coords(guide, np.array([guide.get_start(), guide.get_end()]))
            for name, box in boxes.items():
                if line_crosses(segment, box):
                    add("guide_overlap", (name,), "An overlap guide crosses the label.")
        if stable and self.contract:
            for name in self.contract["required"].get(step, ()):
                mob = roles.get(name)
                children = mob.submobjects if mob is not None else ()
                visible = mob is not None and (id(mob) in active or bool(children) and all(id(m) in active for m in children))
                if name.startswith("label_"):
                    visible = name in boxes
                if not visible:
                    add("missing_object", (name,), "The required object is absent from the settled frame.")
            for name, expected in self.contract["text"].get(step, {}).items():
                mob = roles.get(name)
                value = getattr(mob, "original_text", getattr(mob, "tex_string", ""))
                if mob is not None and compare_text(value) != compare_text(expected):
                    add("math_label", (name,), f"The expected label is {expected}.")
            for name in self.contract.get("absent", {}).get(step, ()):
                if name in boxes or (not name.startswith("label_") and id(roles.get(name)) in active):
                    add("stale_object", (name,), "The previous step's object is still visible.")
            grid = roles.get("grid")
            endpoints = self.contract.get("endpoints", {})
            if grid is not None:
                for name in self.contract["required"].get(step, ()):
                    mob, target = roles.get(name), endpoints.get(name)
                    if target is None or id(mob) not in active:
                        continue
                    zero = target["kind"] == "point"
                    actual = np.array([mob.get_center()] if zero else [mob.get_start(), mob.get_end()])
                    coordinates = [target["end"]] if zero else [target["start"], target["end"]]
                    expected = np.array([grid.c2p(*(float(Fraction(v)) for v in xy)) for xy in coordinates])
                    seen = camera.points_to_pixel_coords(mob, actual)
                    wanted = camera.points_to_pixel_coords(mob, expected)
                    if np.max(np.abs(seen - wanted)) > max(2, height / 240):
                        add("math_endpoint", (name,), "The rendered vector does not match its checked endpoints.")
        for role in expected_motion or ():
            mob = roles.get(role)
            if mob is None or not (id(mob) in active or any(id(m) in active for m in mob.submobjects)):
                continue
            box = bounds(mob)
            if box is None:
                continue
            record = self.motion.setdefault((step, role), {"first": box, "movement_px": 0.0,
                                                          "start_s": timestamp, "end_s": round(end, 4)})
            movement = float(max(abs(a - b) for a, b in zip(record["first"], box))) * 720 / height
            record["movement_px"] = max(record["movement_px"], movement)
            record["end_s"] = round(end, 4)
        if self.comparison_at is not None and self.comparison_frame is None and round(end, 4) > self.comparison_at:
            self.comparison_frame = self.save_frame(frame, max(timestamp, self.comparison_at), step, 25)
        self.active_issues = active_issues
        self.checked_frames += num_frames
        transition = step in {"shrink_secant_interval", "transform_grid", "flip_kernel"} or step in self.contract.get(
            "transitions", ())
        elapsed = self.scene.last_t
        frame_time = 1 / camera.frame_rate
        marker = next((label for label, when in (("start", 0), ("middle", self.scene.duration / 2),
                                                   ("end", self.scene.duration - frame_time))
                       if when <= elapsed < when + frame_time), None) if transition and not stable else None
        key = (step, marker)
        if findings or (stable and step not in self.steps) or (marker and key not in self.keyframes):
            limit = 24 if findings else 16 if stable else 8
            evidence = self.save_frame(frame, timestamp, step, limit)
            if marker:
                self.keyframes.add(key)
            for key, finding in findings:
                if len(self.findings) < 100:
                    finding["labels"] = [label_values[name] for name in finding["objects"] if name in label_values]
                    location = self.contract.get("source_map", {}).get("beats", {}).get(step)
                    self.findings[key] = finding | ({"source": location} if location else {}) | {"frame": evidence}
        if stable:
            self.steps.add(step)

    def save_frame(self, frame, timestamp, step, limit):
        from PIL import Image

        if len(self.frames) >= limit:
            return None
        self.directory.mkdir(exist_ok=True)
        path = self.directory / f"frame-{len(self.frames) + 1:02}.png"
        Image.fromarray(frame).save(path)
        self.frames.append({"path": path.as_posix(), "timestamp_s": timestamp, "step": step})
        return len(self.frames) - 1

    def result(self):
        complete = (self.contract and not self.error and self.checked_frames
                    and set(self.contract["required"]).issubset(self.steps))
        timeline = self.timeline.result() | {"source": "rendered_frames", "complete": not self.error and bool(self.checked_frames)}
        issues = list(self.findings.values())
        for span in timeline["near_black"]:
            if span["duration_s"] >= MIN_DARK_SECONDS:
                issues.append({"id": f"dark_interval-{span['start_s']}", "kind": "dark_interval", "severity": "high",
                               "objects": [], "step": "timeline", "timestamp_s": span["start_s"], "settled": True,
                               "frame": self.dark_frames.get(span["start_s"]), "intervals": [span],
                               "detail": f"Measured {span['duration_s']:.2f} s of nearly black frames."})
        motion = []
        for (step, role), value in self.motion.items():
            measured = {key: val for key, val in value.items() if key != "first"}
            motion.append(measured | {"step": step, "role": role, "moved": value["movement_px"] >= 2})
        for step, roles in self.contract.get("motion", {}).items():
            for role in roles:
                measurement = next((item for item in motion if item["step"] == step and item["role"] == role), None)
                if not measurement or not measurement["moved"]:
                    beat = self.motion_beats.get(step, {})
                    interval = {name: beat[name] for name in ("start_s", "end_s")} if beat else None
                    location = self.contract.get("source_map", {}).get("beats", {}).get(step)
                    issues.append({"id": f"missing_motion-{step}-{role}", "kind": "missing_motion", "severity": "high",
                                   "objects": [role], "step": step, "timestamp_s": beat.get("start_s", 0),
                                   "intervals": [interval | {"step": step}] if interval is not None else [],
                                   "frame": beat.get("frame"), **({"source": location} if location else {}),
                                   "settled": False, "detail": "The expected object movement was not measured."})
        timeline["motion"] = motion
        timeline["frozen_motion"] = self.motion_timeline.result()
        for span in timeline["frozen_motion"]:
            key = (span["step"], span["start_s"])
            if key not in self.frozen_evidence and self.previous_motion_frame is not None:
                pixels, timestamp, step = self.previous_motion_frame
                if step == span["step"] and span["start_s"] <= timestamp <= span["end_s"]:
                    self.frozen_evidence[key] = self.save_frame(pixels, timestamp, step, 24)
            location = self.contract.get("source_map", {}).get("beats", {}).get(span["step"])
            issues.append({"id": f"frozen_motion-{span['step']}-{span['start_s']}", "kind": "frozen_motion",
                           "severity": "high", "objects": self.contract.get("motion", {}).get(span["step"], []),
                           "step": span["step"], "settled": False, "timestamp_s": span["start_s"],
                           "frame": self.frozen_evidence.get(key), "intervals": [span],
                           **({"source": location} if location else {}),
                           "detail": "Frames stayed unchanged during a transition that expects movement."})
        status = "findings" if issues else "passed" if complete else "partial"
        return {"status": status, "coverage": "checked" if complete else "partial",
                "checked_frames": self.checked_frames, "frames": self.frames,
                "first_visible_labels": self.first_visible_labels,
                "issues": issues, "timeline": timeline, "comparison_frame": self.comparison_frame, "error": self.error}
