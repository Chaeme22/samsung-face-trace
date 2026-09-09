"""Textual-based interactive TUI for samsung-face-trace.

Launch with::

    samsung-face-trace shell

Layout:

    +-- Header (app name + device status) ------------------+
    | Sidebar    | Main panel                                |
    |  Match     | (form for the active screen, plus a      |
    |  Query     |  Rich log that captures stdout from the  |
    |  Setup     |  underlying match / query / extract      |
    |  Quit      |  commands)                                |
    +-- Footer (key bindings) ------------------------------+

Heavy operations (extract, match, query) run in a worker thread so the
UI stays responsive.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.screen import Screen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Static,
)

from samsung_face_trace import __version__
from samsung_face_trace.commands import extract as extract_cmd
from samsung_face_trace.commands import match as match_cmd
from samsung_face_trace.commands import query as query_cmd
from samsung_face_trace.core import adb
from samsung_face_trace.core.embedding import (
    default_models_dir,
    models_dir_is_populated,
    user_models_dir,
)
from samsung_face_trace.reporting.spinner import (
    FACE_FRAMES,
    SPARKLE_FRAMES,
    render_face_panel,
)


class FaceSpinnerWidget(Static):
    """Animated face panel as a Textual widget.

    Cycles through the same frame catalog as the CLI :class:`FaceSpinner`.
    Mount it while a worker is running and remove it when the worker
    posts its results.
    """

    DEFAULT_CSS = """
    FaceSpinnerWidget {
        height: auto;
        width: auto;
        content-align: center middle;
        margin: 1 0;
    }
    """

    def __init__(self, message: str = "Working...", **kwargs) -> None:
        super().__init__(**kwargs)
        self._message = message
        self._face_idx = 0
        self._spark_idx = 0
        self._tick = 0

    def on_mount(self) -> None:
        self._refresh_face()
        # ~8 fps -- same cadence as the CLI spinner
        self.set_interval(1 / 8, self._step)

    def set_message(self, msg: str) -> None:
        self._message = msg
        self._refresh_face()

    def _step(self) -> None:
        self._tick += 1
        if self._tick % 2 == 0:
            self._face_idx = (self._face_idx + 1) % len(FACE_FRAMES)
        if self._tick % 3 == 0:
            self._spark_idx = (self._spark_idx + 1) % len(SPARKLE_FRAMES)
        self._refresh_face()

    def _refresh_face(self) -> None:
        self.update(render_face_panel(self._face_idx, self._spark_idx, self._message))


def _capture_console(width: int = 100) -> tuple[Console, io.StringIO]:
    """Return a Console wired to an in-memory string buffer.

    Match/query write their Rich output here; the buffer is later fed
    into the screen's RichLog via :func:`Text.from_ansi`. Passing the
    actual RichLog width as ``width`` is critical: if Rich renders a
    Panel at e.g. 140 columns and the RichLog is only 100 wide, the
    extra characters spill onto the next line and the bordering
    ``|`` glyphs end up floating in the middle of wrapped text.

    To prevent FaceSpinner Live frames from spraying clear-line escapes
    into the buffer, callers must invoke match/query with
    ``interactive=False``.
    """
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        color_system="truecolor",
        width=max(40, int(width)),
        legacy_windows=False,
    )
    return console, buf


def _log_width(screen: Screen) -> int:
    """Best-effort inner width of the screen's #log RichLog.

    A safety margin of 4 cells is subtracted from the reported
    content_region width because RichLog reserves a column for its
    vertical scrollbar (and Textual's render path occasionally needs a
    spare cell for the cursor / wrap point). Rendering Rich panels and
    tables one cell narrower than the visible area guarantees the
    closing border characters land before any soft-wrap kicks in.
    """
    try:
        log = screen.query_one("#log", RichLog)
    except Exception:
        return 100
    w = log.content_region.width if log.is_mounted else 0
    if not w:
        # Fall back to roughly 3/4 of the screen if the log has not been
        # measured yet (e.g. very first call after mount).
        try:
            w = int(screen.app.size.width * 3 / 4) - 4
        except Exception:
            w = 100
    return max(40, w - 4)


def _write_captured(log: "RichLog", buf: io.StringIO) -> None:
    """Convert an ANSI-coloured capture buffer back into a Rich Text and
    write it to the log so colours / borders survive the round trip."""
    text = buf.getvalue()
    if not text:
        return
    log.write(Text.from_ansi(text))


def _detect_device() -> Optional[str]:
    """Best-effort: return a one-line device summary or ``None``."""
    try:
        serials = adb.list_devices()
    except adb.AdbError:
        return None
    if not serials:
        return None
    return f"device(s): {', '.join(serials)}"


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------


class MainMenu(Screen):
    """Top-level menu screen."""

    BINDINGS = [
        Binding("m", "go('match')", "Match"),
        Binding("q", "go('query')", "Query"),
        Binding("s", "go('setup')", "Setup"),
        Binding("escape", "app.quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Container(
            Static(
                "[b]samsung-face-trace[/b]  "
                f"v{__version__}\n\n"
                "Forensic replica of Samsung Gallery face recognition.\n"
                "Pick an action below or press the highlighted shortcut.",
                id="hello",
            ),
            Vertical(
                Button("Match a photo  (m)", id="btn-match", variant="primary"),
                Button("Query a person  (q)", id="btn-query"),
                Button("Extract / re-extract models  (s)", id="btn-setup"),
                Button("Quit  (esc)", id="btn-quit", variant="error"),
                id="menu",
            ),
            Static(id="device-line", classes="device"),
            id="main",
        )
        yield Footer()

    def on_mount(self) -> None:
        info = _detect_device() or "no adb device detected"
        models = (
            "models cached"
            if models_dir_is_populated(default_models_dir())
            else "models NOT yet extracted"
        )
        self.query_one("#device-line", Static).update(
            f"[dim]{info}    |    {models}[/dim]"
        )

    def action_go(self, name: str) -> None:
        if name == "match":
            self.app.push_screen(MatchScreen())
        elif name == "query":
            self.app.push_screen(QueryScreen())
        elif name == "setup":
            self.app.push_screen(SetupScreen())

    @on(Button.Pressed, "#btn-match")
    def _go_match(self) -> None: self.action_go("match")

    @on(Button.Pressed, "#btn-query")
    def _go_query(self) -> None: self.action_go("query")

    @on(Button.Pressed, "#btn-setup")
    def _go_setup(self) -> None: self.action_go("setup")

    @on(Button.Pressed, "#btn-quit")
    def _quit(self) -> None: self.app.exit()


class MatchScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+r", "run", "Run"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Horizontal(
            Vertical(
                Input(
                    placeholder="Photo path (required, drag file here)",
                    id="photo-path",
                ),
                Static("", id="photo-path-preview", classes="path-preview"),
                Input(
                    placeholder="cmh.db (optional, auto-pull if empty)",
                    id="db-path",
                ),
                Static("", id="db-path-preview", classes="path-preview"),
                Input(
                    placeholder="face_data (optional, auto-pull if empty)",
                    id="fd-path",
                ),
                Static("", id="fd-path-preview", classes="path-preview"),
                Horizontal(
                    Button("Run", id="run", variant="primary"),
                    Button("Back", id="back"),
                    classes="row buttons",
                ),
                Container(id="spinner-slot"),
                classes="form-panel",
            ),
            Vertical(
                RichLog(id="log", markup=True, highlight=True, wrap=True),
                classes="output-panel",
            ),
            id="match-body",
        )
        yield Footer()

    def on_mount(self) -> None:
        # Auto-focus the photo input so dragged paths land in the right place.
        self.query_one("#photo-path", Input).focus()

    @on(Input.Changed)
    def _update_path_preview(self, event: Input.Changed) -> None:
        """Mirror the input value into a wrapping Static so long paths
        are fully visible even when they overflow the single-line input.
        """
        if event.input.id is None:
            return
        preview_id = f"#{event.input.id}-preview"
        try:
            preview = self.query_one(preview_id, Static)
        except Exception:
            return
        cleaned = event.value.strip().strip('"').strip("'")
        if cleaned:
            preview.update(f"[dim]= {cleaned}[/dim]")
        else:
            preview.update("")

    def on_paste(self, event: events.Paste) -> None:
        """Route pasted / dropped text into the currently focused input.

        On Windows dragging a file from File Explorer onto the terminal
        types the path (wrapped in quotes) into stdin. Textual fires a
        Paste event with the full string; we strip the quotes and place
        it into whichever input has focus -- defaulting to the photo
        path if nothing is focused.
        """
        text = event.text.strip().strip('"').strip("'")
        if not text:
            return
        focused = self.focused if isinstance(self.focused, Input) else None
        target = focused or self.query_one("#photo-path", Input)
        target.value = text
        target.cursor_position = len(text)
        event.stop()

    def _mount_spinner(self, msg: str) -> None:
        slot = self.query_one("#spinner-slot", Container)
        slot.remove_children()
        slot.mount(FaceSpinnerWidget(message=msg))

    def _set_spinner_message(self, msg: str) -> None:
        slot = self.query_one("#spinner-slot", Container)
        for w in slot.query(FaceSpinnerWidget):
            w.set_message(msg)
            return
        # not yet mounted -> mount with new message
        self._mount_spinner(msg)

    def _clear_spinner(self) -> None:
        self.query_one("#spinner-slot", Container).remove_children()

    @on(Button.Pressed, "#run")
    @on(Input.Submitted, "#photo-path")
    def _on_run(self, _event=None) -> None:
        self.action_run()

    @on(Button.Pressed, "#back")
    def _back(self) -> None: self.app.pop_screen()

    def action_run(self) -> None:
        photo = self.query_one("#photo-path", Input).value.strip().strip('"').strip("'")
        if not photo:
            self.query_one("#log", RichLog).write("[red]Photo path is empty.[/red]")
            return
        db = self.query_one("#db-path", Input).value.strip().strip('"').strip("'")
        fd = self.query_one("#fd-path", Input).value.strip().strip('"').strip("'")
        width = _log_width(self)
        self._run_match_worker(photo, db or None, fd or None, width)

    @work(thread=True, exclusive=True)
    def _run_match_worker(
        self,
        photo: str,
        db: Optional[str],
        face_data: Optional[str],
        log_width: int,
    ) -> None:
        log = self.query_one("#log", RichLog)
        self.app.call_from_thread(log.clear)
        self.app.call_from_thread(self._mount_spinner, "Running match...")

        console, buf = _capture_console(width=log_width)
        try:
            models_dir = default_models_dir()
            if not models_dir_is_populated(models_dir):
                self.app.call_from_thread(
                    self._set_spinner_message,
                    "Pulling models from device (first run)...",
                )
                rc = extract_cmd.run(
                    output_dir=user_models_dir(),
                    serial=None,
                    console=console,
                )
                if rc != 0:
                    self.app.call_from_thread(self._clear_spinner)
                    self.app.call_from_thread(log.write, buf.getvalue())
                    self.app.call_from_thread(
                        log.write, "[red]extract-models failed.[/red]"
                    )
                    return
                models_dir = user_models_dir()
                self.app.call_from_thread(
                    self._set_spinner_message, "Running match..."
                )

            use_adb = db is None and face_data is None
            code = match_cmd.run(
                image_path=Path(photo).resolve(),
                db_path=Path(db).resolve() if db else None,
                face_data_path=Path(face_data).resolve() if face_data else None,
                models_dir=models_dir,
                use_adb=use_adb,
                serial=None,
                gcn_threshold=0.98,
                json_out=None,
                console=console,
                interactive=False,
            )
        except Exception as e:  # noqa: BLE001  surface any tool error in the log
            self.app.call_from_thread(self._clear_spinner)
            self.app.call_from_thread(
                log.write, f"[red]Error: {type(e).__name__}: {e}[/red]"
            )
            return
        finally:
            self.app.call_from_thread(self._clear_spinner)

        self.app.call_from_thread(_write_captured, log, buf)
        if code != 0:
            self.app.call_from_thread(
                log.write, f"[yellow]match exited with code {code}[/yellow]"
            )


class QueryScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+r", "run", "Run"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Horizontal(
            Vertical(
                Input(placeholder="Person rid (e.g. 100002)", id="rid"),
                Input(
                    placeholder="cmh.db (optional, auto-pull if empty)",
                    id="db-path",
                ),
                Static("", id="db-path-preview", classes="path-preview"),
                Horizontal(
                    Button("Run", id="run", variant="primary"),
                    Button("Back", id="back"),
                    classes="row buttons",
                ),
                Container(id="spinner-slot"),
                classes="form-panel",
            ),
            Vertical(
                RichLog(id="log", markup=True, highlight=True, wrap=True),
                classes="output-panel",
            ),
            id="query-body",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#rid", Input).focus()

    @on(Input.Changed, "#db-path")
    def _update_db_preview(self, event: Input.Changed) -> None:
        cleaned = event.value.strip().strip('"').strip("'")
        preview = self.query_one("#db-path-preview", Static)
        preview.update(f"[dim]= {cleaned}[/dim]" if cleaned else "")

    def on_paste(self, event: events.Paste) -> None:
        text = event.text.strip().strip('"').strip("'")
        if not text:
            return
        focused = self.focused if isinstance(self.focused, Input) else None
        target = focused or self.query_one("#db-path", Input)
        target.value = text
        target.cursor_position = len(text)
        event.stop()

    def _mount_spinner(self, msg: str) -> None:
        slot = self.query_one("#spinner-slot", Container)
        slot.remove_children()
        slot.mount(FaceSpinnerWidget(message=msg))

    def _clear_spinner(self) -> None:
        self.query_one("#spinner-slot", Container).remove_children()

    @on(Button.Pressed, "#run")
    @on(Input.Submitted, "#rid")
    def _on_run(self, _event=None) -> None:
        self.action_run()

    @on(Button.Pressed, "#back")
    def _back(self) -> None: self.app.pop_screen()

    def action_run(self) -> None:
        rid_raw = self.query_one("#rid", Input).value.strip()
        try:
            rid = int(rid_raw)
        except ValueError:
            self.query_one("#log", RichLog).write(
                "[red]rid must be an integer (e.g. 100002).[/red]"
            )
            return
        db = self.query_one("#db-path", Input).value.strip().strip('"').strip("'")
        width = _log_width(self)
        self._run_query_worker(rid, db or None, width)

    @work(thread=True, exclusive=True)
    def _run_query_worker(self, rid: int, db: Optional[str], log_width: int) -> None:
        log = self.query_one("#log", RichLog)
        self.app.call_from_thread(log.clear)
        self.app.call_from_thread(self._mount_spinner, f"Querying rid={rid}...")
        console, buf = _capture_console(width=log_width)
        try:
            code = query_cmd.run(
                person_id=rid,
                db_path=Path(db).resolve() if db else None,
                use_adb=db is None,
                serial=None,
                json_out=None,
                console=console,
            )
        except Exception as e:  # noqa: BLE001
            self.app.call_from_thread(self._clear_spinner)
            self.app.call_from_thread(
                log.write, f"[red]Error: {type(e).__name__}: {e}[/red]"
            )
            return
        finally:
            self.app.call_from_thread(self._clear_spinner)
        self.app.call_from_thread(_write_captured, log, buf)
        if code != 0:
            self.app.call_from_thread(
                log.write, f"[yellow]query exited with code {code}[/yellow]"
            )


class SetupScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Horizontal(
            Vertical(
                Static(id="status"),
                Horizontal(
                    Button("Extract", id="run", variant="primary"),
                    Button("Back", id="back"),
                    classes="row buttons",
                ),
                Container(id="spinner-slot"),
                classes="form-panel",
            ),
            Vertical(
                RichLog(id="log", markup=True, wrap=True),
                classes="output-panel",
            ),
            id="setup-body",
        )
        yield Footer()

    def _mount_spinner(self, msg: str) -> None:
        slot = self.query_one("#spinner-slot", Container)
        slot.remove_children()
        slot.mount(FaceSpinnerWidget(message=msg))

    def _clear_spinner(self) -> None:
        self.query_one("#spinner-slot", Container).remove_children()

    def on_mount(self) -> None:
        self._refresh_status()

    def _refresh_status(self) -> None:
        mdir = default_models_dir()
        populated = models_dir_is_populated(mdir)
        dev = _detect_device() or "no device detected"
        msg = (
            f"Models directory: [b]{mdir}[/b]\n"
            f"Status: "
            + ("[green]populated[/green]" if populated else "[yellow]empty[/yellow]")
            + f"\nadb: [dim]{dev}[/dim]"
        )
        self.query_one("#status", Static).update(msg)

    @on(Button.Pressed, "#run")
    def _on_run(self) -> None:
        self._run_extract_worker(_log_width(self))

    @on(Button.Pressed, "#back")
    def _back(self) -> None: self.app.pop_screen()

    @work(thread=True, exclusive=True)
    def _run_extract_worker(self, log_width: int) -> None:
        log = self.query_one("#log", RichLog)
        self.app.call_from_thread(log.clear)
        self.app.call_from_thread(
            self._mount_spinner, "Extracting models from device..."
        )
        console, buf = _capture_console(width=log_width)
        try:
            code = extract_cmd.run(
                output_dir=user_models_dir(),
                serial=None,
                console=console,
            )
        except Exception as e:  # noqa: BLE001
            self.app.call_from_thread(self._clear_spinner)
            self.app.call_from_thread(
                log.write, f"[red]Error: {type(e).__name__}: {e}[/red]"
            )
            return
        finally:
            self.app.call_from_thread(self._clear_spinner)
        self.app.call_from_thread(_write_captured, log, buf)
        self.app.call_from_thread(self._refresh_status)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


class SamsungFaceTraceTUI(App):
    """Top-level Textual application."""

    TITLE = "samsung-face-trace"
    SUB_TITLE = f"v{__version__}"

    CSS = """
    Screen {
        layout: vertical;
    }
    #main {
        padding: 2 4;
    }
    #hello {
        padding-bottom: 1;
    }
    #menu Button {
        width: 100%;
        margin-bottom: 1;
    }
    .device {
        padding-top: 1;
    }
    /* Form rows are compact -- single Input height each, no wasted blank
       lines so the log below gets every remaining row. */
    .row {
        height: auto;
        margin-bottom: 0;
    }
    .row.buttons {
        height: 3;
    }
    /* Compact action buttons -- the default "Run match" / "Back" looked
       oversized and pushed the log down. */
    .row.buttons Button {
        width: 12;
        min-width: 8;
        margin-right: 1;
    }
    /* Small wrapping mirror of the input value so long file paths are
       fully visible -- the Input itself only shows one line and cuts
       off the tail. */
    .path-preview {
        color: $text-muted;
        height: auto;
        width: 100%;
        margin: 0 0 1 1;
    }
    #match-body, #query-body, #setup-body {
        padding: 0 1;
        height: 1fr;
    }
    /* Left form panel takes ~1/4, right log panel takes ~3/4 of the screen
       so the log gets the biggest area on wide / fullscreen terminals. */
    .form-panel {
        width: 1fr;
        min-width: 30;
        height: 100%;
        padding-right: 1;
    }
    .output-panel {
        width: 3fr;
        height: 100%;
    }
    /* Slot the spinner sits in -- shrinks to fit the widget. */
    #spinner-slot {
        height: auto;
        align: center middle;
    }
    /* The log fills every remaining row so results have room. */
    #log {
        width: 100%;
        height: 100%;
        min-height: 8;
        border: round $accent;
        margin-top: 0;
    }
    """

    def on_mount(self) -> None:
        self.push_screen(MainMenu())


def launch() -> None:
    """CLI entry point for ``samsung-face-trace shell``."""
    SamsungFaceTraceTUI().run()
