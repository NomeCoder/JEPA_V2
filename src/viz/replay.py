"""Replay recorder that writes captured RGB frames to GIF or MP4."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image


class ReplayRecorder:
    """Collects RGB frames and saves them to GIF or MP4."""

    def __init__(self, fps: int = 8) -> None:
        self.fps = int(fps)
        self.frames: List[np.ndarray] = []

    def add_frame(self, rgb_frame: np.ndarray) -> None:
        self.frames.append(np.asarray(rgb_frame, dtype=np.uint8))

    def save(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self.frames:
            raise ValueError("No frames recorded; cannot write replay.")

        suffix = out.suffix.lower()
        if suffix == ".gif":
            pil_frames = [Image.fromarray(f) for f in self.frames]
            duration_ms = max(20, int(1000 / max(1, self.fps)))
            pil_frames[0].save(
                out,
                save_all=True,
                append_images=pil_frames[1:],
                duration=duration_ms,
                loop=0,
                optimize=False,
            )
            return out

        if suffix in (".mp4", ".mov", ".avi"):
            import imageio

            with imageio.get_writer(str(out), fps=self.fps) as writer:
                for f in self.frames:
                    writer.append_data(f)
            return out

        raise ValueError(f"Unsupported replay format '{suffix}'. Use .gif or .mp4.")
