"""Animated face spinner used while heavy stages run.

A regular one-character spinner disappears in a busy terminal and gives
no sense of progress. This module exposes :class:`FaceSpinner`, a
context manager that paints a small framed face with blinking eyes and
rotating sparkles, animated via ``rich.live.Live`` on a background
thread. The TUI imports the same frame catalog to render the same
animation as a Textual widget.

Frame characters are restricted to ASCII so every cell renders at one
column wide across every terminal. Earlier iterations mixed Unicode
glyphs (``●``, ``◕``, ``‿``) that some terminals display as full-width;
the panel border ended up out of square. ASCII keeps the box rectangular.

Use it like ``console.status``::

    with FaceSpinner(console, "Loading face_data..."):
        face_vecs = load_face_data(path)
"""

from __future__ import annotations

import threading
import time
from contextlib import AbstractContextManager
from typing import List, Optional, Tuple

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text


# ---------------------------------------------------------------------------
# Frame catalog (ASCII only, fixed width)
# ---------------------------------------------------------------------------

# Each frame is the 3-line interior of the face. Width is always 8 cells
# including the two `|` border bars and 6 interior characters.
FACE_FRAMES: List[Tuple[str, str]] = [
    ("| o    o |", "|   __   |"),   # open eyes
    ("| O    O |", "|   __   |"),   # bigger
    ("| o    o |", "|   __   |"),
    ("| -    - |", "|   __   |"),   # blink both
    ("| o    o |", "|   __   |"),
    ("| -    o |", "|   __   |"),   # wink left
    ("| o    o |", "|   __   |"),
    ("| o    - |", "|   __   |"),   # wink right
    ("| o    o |", "|   __   |"),
    ("| .    . |", "|   __   |"),   # tiny eyes
]

# Sparkle positions cycle around the four corners of the face box.
SPARKLE_FRAMES: List[Tuple[str, str, str, str]] = [
    ("*", " ", " ", " "),
    (" ", "*", " ", " "),
    (" ", " ", "*", " "),
    (" ", " ", " ", "*"),
    ("+", " ", "+", " "),
    (" ", "+", " ", "+"),
]


FACE_STYLE = "bold cyan"
SPARK_STYLE = "yellow"
LABEL_STYLE = "bold white"
BORDER_STYLE = "cyan"


def render_face_lines(face_idx: int, spark_idx: int) -> List[str]:
    """Return the 4 lines that draw one frame of the face (no message).

    The inner face strings (``|...|``) and the border lines (``+----+``)
    must start at the same column or the box looks crooked. With
    ``  {spark} `` as the prefix (2 spaces, 1 sparkle, 1 space = 4 cells)
    the border ``+`` sits at column 4, so the face lines need exactly
    4 leading spaces to put their ``|`` at column 4 too.
    """
    top, mid = FACE_FRAMES[face_idx % len(FACE_FRAMES)]
    sl, st, sr, sb = SPARKLE_FRAMES[spark_idx % len(SPARKLE_FRAMES)]
    return [
        f"  {sl} +--------+ {sr}",
        f"    {top}",
        f"    {mid}",
        f"  {st} +--------+ {sb}",
    ]


def render_face_panel(face_idx: int, spark_idx: int, message: str) -> Panel:
    lines = render_face_lines(face_idx, spark_idx)
    inner = Group(
        Text(lines[0], style=SPARK_STYLE),
        Text(lines[1], style=FACE_STYLE),
        Text(lines[2], style=FACE_STYLE),
        Text(lines[3], style=SPARK_STYLE),
        Text(""),
        Align.center(Text(message, style=LABEL_STYLE)),
    )
    return Panel(inner, border_style=BORDER_STYLE, padding=(0, 2), expand=False)


# ---------------------------------------------------------------------------
# CLI context manager
# ---------------------------------------------------------------------------


class FaceSpinner(AbstractContextManager):
    """Context manager that animates a face panel until the block exits."""

    def __init__(
        self,
        console: Console,
        message: str,
        *,
        fps: int = 8,
        transient: bool = True,
    ) -> None:
        self.console = console
        self.message = message
        self.fps = fps
        self._period = 1.0 / fps
        self._live: Optional[Live] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._transient = transient

    def __enter__(self) -> "FaceSpinner":
        # If we are writing into a captured buffer (e.g. the TUI), an
        # animated Live would just spew ANSI clear-line escapes into the
        # buffer. Detect that case and degrade to a single static line.
        if not self.console.is_terminal:
            self.console.print(f"[cyan]{self.message}[/cyan]")
            return self

        self._live = Live(
            render_face_panel(0, 0, self.message),
            console=self.console,
            refresh_per_second=self.fps,
            transient=self._transient,
        )
        self._live.__enter__()
        self._thread = threading.Thread(target=self._animate, daemon=True)
        self._thread.start()
        return self

    def update(self, message: str) -> None:
        """Change the label without restarting the animation."""
        self.message = message

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)

    def _animate(self) -> None:
        face_idx = 0
        spark_idx = 0
        face_period = max(1, self.fps // 4)
        spark_period = max(1, self.fps // 6)
        tick = 0
        while not self._stop.is_set():
            if self._live is not None:
                try:
                    self._live.update(render_face_panel(face_idx, spark_idx, self.message))
                except Exception:
                    break
            tick += 1
            if tick % face_period == 0:
                face_idx = (face_idx + 1) % len(FACE_FRAMES)
            if tick % spark_period == 0:
                spark_idx = (spark_idx + 1) % len(SPARKLE_FRAMES)
            self._stop.wait(self._period)
