"""Measure time from actual frames rather than from isolated screenshots."""

from pathlib import Path
from time import perf_counter

MIN_DARK_SECONDS = 1.0
MIN_FROZEN_SECONDS = 0.5


def decode_metadata(path: Path) -> dict:
    """Decode all frames and record the observable video profile and playback check cost."""
    import av

    started = perf_counter()
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("The render has no video stream.")
            stream = container.streams.video[0]
            frames = sum(1 for _ in container.decode(stream))
            nominal_rate = stream.base_rate or stream.average_rate
            if not frames or not nominal_rate:
                raise ValueError("The render has no decodable frames or frame rate.")
            return {"frames": frames, "width": stream.width, "height": stream.height,
                    "fps": float(nominal_rate),
                    "average_fps": float(stream.average_rate) if stream.average_rate else None,
                    "seconds": perf_counter() - started}
    except av.error.FFmpegError as exc:
        raise ValueError(f"The rendered video failed to decode. {exc}") from exc


class MotionTimeline:
    """Track repeated pixels only during transitions expected to show motion."""

    def __init__(self):
        self.spans = []
        self.previous = None
        self.started = None
        self.step = None
        self.end = 0.0

    def _close(self):
        span = None
        if self.started is not None and self.end - self.started >= MIN_FROZEN_SECONDS - 1e-7:
            span = {"step": self.step, "start_s": round(self.started, 4), "end_s": round(self.end, 4)}
            if len(self.spans) < 100:
                self.spans.append(span)
        self.started = None
        return span

    def observe(self, pixels, start, end, step=None):
        if step is None:
            span = self._close()
            self.previous = self.step = None
            return span
        dy, dx = max(1, pixels.shape[0] // 90), max(1, pixels.shape[1] // 160)
        signature = pixels[::dy, ::dx].tobytes()
        span = None
        if self.step != step or self.previous != signature:
            span = self._close()
            self.started = start
        self.previous, self.step, self.end = signature, step, end
        return span

    def result(self):
        self._close()
        return list(self.spans)


class DarkTimeline:
    def __init__(self):
        self.spans = []
        self.start = None
        self.end = 0.0
        self.truncated = False

    def observe(self, pixels, start, end, *, visible_label=False):
        import numpy as np

        dy, dx = max(1, pixels.shape[0] // 90), max(1, pixels.shape[1] // 160)
        sample = pixels[::dy, ::dx]
        if sample.ndim == 3:
            r, g, b = (sample[..., index].astype("uint16") for index in range(3))
            dark = 54 * r + 183 * g + 19 * b <= 26 * 256
        else:
            dark = sample <= 26
        near_black = np.count_nonzero(dark) >= 0.995 * dark.size
        if visible_label and np.any(~dark):
            near_black = False
        if near_black:
            if self.start is None:
                self.start = start
        elif self.start is not None:
            self._close(start)
        self.end = end
        return self.start is not None and end - self.start >= MIN_DARK_SECONDS - 1e-7

    def _close(self, end):
        if end - self.start >= 0.1 - 1e-7 or self.start == 0:
            if len(self.spans) < 100:
                self.spans.append((self.start, end))
            else:
                self.truncated = True
        self.start = None

    def result(self):
        spans = self.spans + ([(self.start, self.end)] if self.start is not None else [])
        return {
            "duration_s": round(self.end, 4),
            "opening_dark_s": round(spans[0][1], 4) if spans and spans[0][0] == 0 else 0.0,
            "near_black_truncated": self.truncated,
            "near_black": [{"start_s": round(start, 4), "end_s": round(end, 4),
                            "duration_s": round(end - start, 4)}
                           for start, end in spans if end - start >= 0.1 - 1e-7],
        }


def audit_video(path: Path) -> dict:
    """Audit a saved video locally, using decoded presentation timestamps."""
    import av

    timeline = DarkTimeline()
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The file has no video stream.")
        stream = container.streams.video[0]
        period = 1.0 / float(stream.average_rate or 30)
        previous = origin = None
        frames = 0
        for frame in container.decode(stream):
            fallback = previous[1] + period if previous else 0.0
            if frame.time is None:
                time = fallback
            else:
                origin = frame.time - fallback if origin is None else origin
                time = max(previous[1] if previous else 0.0, frame.time - origin)
            if previous:
                pixels, start = previous
                timeline.observe(pixels, start, max(start, time))
            previous = (frame.reformat(width=160, height=90, format="gray").to_ndarray(), time)
            frames += 1
        if not previous:
            raise ValueError("The video has no decoded frames.")
        end = float(stream.duration * stream.time_base) if stream.duration is not None else previous[1] + period
        timeline.observe(previous[0], previous[1], max(previous[1], end))
    return timeline.result() | {"checked_frames": frames, "source": "decoded_video", "complete": True}
