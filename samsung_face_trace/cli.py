"""Typer entry point for ``samsung-face-trace``.

Three subcommands are exposed:

* ``match``           identify a single photo against a Samsung Gallery snapshot.
* ``query``           list every photo registered to a given person rid.
* ``extract-models``  pull the seven required Samsung model files from a
                      connected rooted device.

Sources for ``cmh.db`` / ``face_data`` are resolved automatically:

* If both ``--db`` and ``--face-data`` are supplied, use them (offline mode).
* Otherwise pull both from the connected rooted device.

Sources for the Samsung ncnn models are resolved automatically:

* If a populated models directory exists (either ``--models-dir``,
  ``$SAMSUNG_FACE_TRACE_MODELS_DIR``, or the default
  ``~/.samsung-face-trace/models/``), use it.
* Otherwise auto-run ``extract-models`` so first invocations work
  end-to-end without manual setup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from samsung_face_trace import __version__
from samsung_face_trace.commands import extract as extract_cmd
from samsung_face_trace.commands import match as match_cmd
from samsung_face_trace.commands import query as query_cmd
from samsung_face_trace.core.embedding import (
    default_models_dir,
    models_dir_is_populated,
    user_models_dir,
)


app = typer.Typer(
    name="samsung-face-trace",
    no_args_is_help=False,        # bare invocation launches the TUI instead
    add_completion=False,
    help=(
        "Forensic replication of Samsung Gallery's on-device face "
        "recognition. Identify people and surface deleted-photo traces "
        "from cmh.db + face_data."
    ),
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"samsung-face-trace {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:  # pragma: no cover - typer wiring
    """Default action: launch the interactive TUI.

    Subcommands (match / query / extract-models / shell) are still
    invoked explicitly when their name appears after the program.
    """
    if ctx.invoked_subcommand is not None:
        return
    # No subcommand -> hand off to the TUI.
    from samsung_face_trace.tui import launch
    launch()


def _ensure_models_available(
    models_dir: Optional[Path],
    serial: Optional[str],
    console: Console,
) -> Path:
    """Return a populated models directory, auto-extracting from the
    connected device on first run if needed.

    Resolution order matches ``embedding.default_models_dir``:
        1. explicit ``--models-dir`` (or the env var)
        2. ``~/.samsung-face-trace/models/`` if populated
        3. auto-extract from the connected rooted device into (2)
    """
    target = (models_dir or default_models_dir()).resolve()
    if models_dir_is_populated(target):
        return target

    # First-run path: pull models from the device into the user default.
    target = user_models_dir()
    console.print(
        f"[dim]No models found in {target}. "
        f"Running extract-models from connected device...[/dim]"
    )
    rc = extract_cmd.run(output_dir=target, serial=serial, console=console)
    if rc != 0:
        raise typer.Exit(rc)
    return target


def _validate_offline_pair(
    *,
    db: Optional[Path],
    face_data: Optional[Path],
    require_face_data: bool,
) -> None:
    """Enforce that --db and --face-data are passed together (or not at all)."""
    has_db = db is not None
    has_fd = face_data is not None
    if has_db != has_fd and require_face_data:
        raise typer.BadParameter(
            "Pass both --db and --face-data together, or neither (to "
            "auto-pull from a connected device)."
        )


# ---------------------------------------------------------------------------
# match
# ---------------------------------------------------------------------------


@app.command(help="Identify a photo against the device's gallery.")
def match(
    image: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Query image (JPEG recommended).",
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        exists=True, file_okay=True, dir_okay=False, readable=True,
        help="Path to cmh.db. If omitted (with --face-data also omitted), "
             "the tool auto-pulls both from a connected rooted device.",
    ),
    face_data: Optional[Path] = typer.Option(
        None,
        "--face-data",
        exists=True, file_okay=True, dir_okay=False, readable=True,
        help="Path to face_data binary. See --db for auto-pull behaviour.",
    ),
    serial: Optional[str] = typer.Option(
        None,
        "--serial",
        help="adb device serial (required when more than one device is connected).",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models-dir",
        help="Directory with Samsung ncnn models. If empty / missing, "
             "the tool auto-runs extract-models on first use.",
    ),
    gcn_threshold: float = typer.Option(
        0.98,
        "--gcn-threshold",
        min=0.0,
        max=1.0,
        help="GCN same-cluster probability threshold (default 0.98, PC-calibrated equivalent of the on-device 0.995).",
    ),
    json_out: Optional[Path] = typer.Option(
        None,
        "--json",
        help="Write a structured result JSON to this path.",
    ),
) -> None:
    _validate_offline_pair(db=db, face_data=face_data, require_face_data=True)
    console = Console()

    resolved_models = _ensure_models_available(models_dir, serial, console)

    use_adb = db is None  # neither path given => auto-pull
    code = match_cmd.run(
        image_path=image.resolve(),
        db_path=db.resolve() if db else None,
        face_data_path=face_data.resolve() if face_data else None,
        models_dir=resolved_models,
        use_adb=use_adb,
        serial=serial,
        gcn_threshold=gcn_threshold,
        json_out=json_out.resolve() if json_out else None,
        console=console,
    )
    raise typer.Exit(code)


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


@app.command(help="List every photo registered to a person rid (live photos only).")
def query(
    person: int = typer.Option(
        ...,
        "--person",
        "-p",
        help="Person rid to look up (cmh.db.faces.recommended_id).",
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        exists=True, file_okay=True, dir_okay=False, readable=True,
        help="Path to cmh.db. If omitted, the tool auto-pulls from a "
             "connected rooted device.",
    ),
    serial: Optional[str] = typer.Option(
        None,
        "--serial",
        help="adb device serial (required when more than one device is connected).",
    ),
    json_out: Optional[Path] = typer.Option(
        None,
        "--json",
        help="Write the photo list as JSON to this path.",
    ),
) -> None:
    use_adb = db is None
    code = query_cmd.run(
        person_id=person,
        db_path=db.resolve() if db else None,
        use_adb=use_adb,
        serial=serial,
        json_out=json_out.resolve() if json_out else None,
        console=Console(),
    )
    raise typer.Exit(code)


# ---------------------------------------------------------------------------
# extract-models
# ---------------------------------------------------------------------------


@app.command(
    "extract-models",
    help="Pull the seven required Samsung model files from a rooted device.",
)
def extract_models(
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Directory to write the model files into. Defaults to "
             "~/.samsung-face-trace/models so subsequent match/query "
             "calls find them without needing --models-dir.",
    ),
    serial: Optional[str] = typer.Option(
        None,
        "--serial",
        help="adb device serial (required when more than one device is connected).",
    ),
) -> None:
    target = (output or user_models_dir()).resolve()
    code = extract_cmd.run(
        output_dir=target,
        serial=serial,
        console=Console(),
    )
    raise typer.Exit(code)


# ---------------------------------------------------------------------------
# shell (interactive TUI)
# ---------------------------------------------------------------------------


@app.command(
    "shell",
    help="Launch the interactive TUI (Textual). Match / query / extract "
         "without re-loading the heavy ML libraries each time.",
)
def shell() -> None:
    # Import lazily so users who only need the one-shot commands do not
    # pay Textual's import cost.
    from samsung_face_trace.tui import launch
    launch()


if __name__ == "__main__":  # pragma: no cover
    app()
