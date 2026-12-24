"""Typer CLI for the WER/CER eval harness (plan: wer-validation, todo 7).

``pocket-tts-eval <sample-file|sample-dir>`` synthesizes every voice sample
speaking the reference passage, transcribes the result back, and scores it
(WER/CER + error taxonomy) via :func:`pocket_tts_stream.eval_harness.runner.
run_eval`. A single file prints one per-sample report; a folder prints the
ranking table. Results go to stdout, progress/diagnostics/errors to stderr.

Import discipline: the module top pulls typer + stdlib + the stdlib-only
corpus constants ONLY — every eval-heavy import (runner, transcribers,
synthesize, and through them torch / jiwer / faster-whisper) happens inside
the command function, so ``--help`` is fully offline on a base install.

Exit codes: 0 on success (even with bad scores) and on the warn-and-skip
path when the ``eval`` extra is missing (the repo's warn-and-skip
convention — the whole deliverable is skipped, so scripts must check
stdout); 2 on usage errors (missing sample path, missing ``--text-file``,
empty folder, unknown transcriber, bad ``--thread``, bad
``--high-validation``, bad ``--min-rating``, non-English ``--language``
with ``--high-validation >= 1``). No ``--json`` flag:
the per-sample ``.log`` stable headers are the scriptable surface.
"""

from __future__ import annotations

from pathlib import Path

import typer
from typer.core import TyperCommand

from pocket_tts_stream.eval_harness.corpus import FR_ALTERNATE_PASSAGE, load_reference

__all__ = ["app"]

#: Accepted voice-sample audio extensions (same set as the voice-pack index
#: in ``pocket_tts_stream/state.py``: wav/mp3/ogg/flac, case-insensitive).
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".ogg", ".flac"})

#: Reserved derived-name patterns the eval itself produces next to the kept
#: WAVs (``<stem>-pocket_tts.wav`` synthesized outputs,
#: ``<stem>.confirm-seed<N>.wav`` confirm re-syntheses, and the todo-7
#: validation passages ``<stem>-pocket_tts.<passage>.wav`` with their
#: per-passage confirms ``<stem>-pocket_tts.<passage>.confirm-seed<N>.wav``).
#: Folder re-runs must never evaluate the eval's own outputs.
_DERIVED_SUFFIX = "-pocket_tts.wav"
_DERIVED_CONFIRM = ".confirm-seed"
_DERIVED_INFIX = "-pocket_tts."

#: What a bare ``--min-rating`` means (the plan's default gate value; the
#: filtering behavior itself lands with plan todo 5).
_MIN_RATING_BARE = "6"

app = typer.Typer(
    name="pocket-tts-eval",
    help="Evaluate voice-clone intelligibility: synthesize samples, transcribe, score WER/CER.",
    add_completion=False,
)


def _fail(message: str) -> typer.Exit:
    """Print ``message`` to stderr; the caller raises the exit-2 exception."""
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=2)


def _collect_samples(sample: Path) -> list[Path]:
    """The eval samples: the file itself, or the folder's audio files at any depth.

    A folder contributes its audio files (``_AUDIO_EXTS``, case-insensitive)
    recursively, sorted by relative path; other files are ignored. Derived
    files the eval itself produced (``*-pocket_tts.wav``,
    ``*-pocket_tts.<passage>.wav``, ``*.confirm-seed*.wav``) are excluded so
    a folder re-run never evaluates its own outputs.
    """
    if sample.is_file():
        return [sample]
    return sorted(
        (
            p
            for p in sample.rglob("*")
            if p.is_file()
            and p.suffix.lower() in _AUDIO_EXTS
            and not p.name.endswith(_DERIVED_SUFFIX)
            and _DERIVED_CONFIRM not in p.name
            and _DERIVED_INFIX not in p.name
        ),
        key=lambda p: p.relative_to(sample).as_posix(),
    )


def _expand_bare_min_rating(args: list[str]) -> list[str]:
    """Rewrite each bare ``--min-rating`` token to ``--min-rating=<_MIN_RATING_BARE>``.

    A ``--min-rating`` with no value token after it (next token missing or
    dash-leading) is the bare-flag shape; ``--`` ends option parsing, so
    tokens after it (positional sample paths) are left untouched.
    """
    if "--min-rating" not in args:
        return args
    expanded: list[str] = []
    i = 0
    while i < len(args):
        token = args[i]
        if token == "--":
            expanded.extend(args[i:])
            break
        if token == "--min-rating":
            nxt = args[i + 1] if i + 1 < len(args) else None
            if nxt is None or nxt.startswith("-"):
                expanded.append(f"--min-rating={_MIN_RATING_BARE}")
                i += 1
                continue
        expanded.append(token)
        i += 1
    return expanded


class _EvalCommand(TyperCommand):
    """Command class that pre-expands a bare ``--min-rating`` before parsing.

    typer's vendored click fork has no optional-value option spelling (no
    ``nargs="?"`` and no ``flag_value`` bridge), so the bare-flag shape is
    implemented at argv level in :meth:`parse_args`; the ``--min-rating N``
    value form passes through untouched.
    """

    def parse_args(self, ctx, args: list[str]) -> list[str]:
        return super().parse_args(ctx, _expand_bare_min_rating(args))


@app.command(cls=_EvalCommand)
def evaluate(
    sample: Path = typer.Argument(
        ...,
        help="Voice-sample audio file, or a folder of samples (.wav/.mp3/.ogg/.flac, searched recursively).",
    ),
    text_file: Path | None = typer.Option(
        None,
        "--text-file",
        help="Reference passage file (overrides the default and the French alternate passage).",
    ),
    language: str = typer.Option(
        "english_2026-04_24l", "--language", help="Pocket-tts language for synthesis."
    ),
    model_size: str = typer.Option(
        "small", "--model-size", help="Whisper model size (first run downloads it)."
    ),
    outdir: Path = typer.Option(
        Path("./eval_out"), "--outdir", help="Output folder (created on demand)."
    ),
    transcriber: str = typer.Option(
        "faster-whisper", "--transcriber", help="Transcriber backend name."
    ),
    quiet: bool = typer.Option(
        False, "--quiet", help="Print only the ranking table (single file: only the score line)."
    ),
    thread: int = typer.Option(
        1,
        "--thread",
        help="1 runs samples strictly sequentially; 2 overlaps synthesis of sample N+1 with "
        "transcription of sample N (one lane per stage). Only 1 or 2 are accepted.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Reprocess all samples, ignore cached results."
    ),
    high_validation: str = typer.Option(
        "0",
        "--high-validation",
        help="Validation level 0/1/2 (default 0; levels 1+ are English-only).",
    ),
    min_rating: str | None = typer.Option(
        None,
        "--min-rating",
        help="Minimum 0-10 voice-pack rating gate; a bare --min-rating means 6.",
    ),
    best_fast: bool = typer.Option(
        False,
        "--best-fast",
        help="Apply the full DSP postproc chain (mono) to each sample's synthesis.",
    ),
    print_chunks: bool = typer.Option(
        False,
        "--print-chunks",
        help="Print each freshly synthesized sample's runs (CLI run:/pause: format) before its result block.",
    ),
) -> None:
    """Run the WER/CER eval over a voice sample file or folder."""
    if not sample.exists():
        raise _fail(f"sample path not found: {sample}")
    if thread not in (1, 2):
        raise _fail(
            f"unsupported thread count {thread}: use 1 (sequential) or 2 "
            "(one synthesis + one transcription lane)"
        )
    try:
        high_validation_level = int(high_validation)
    except ValueError as exc:
        raise _fail(
            f"unsupported --high-validation value {high_validation!r}: use 0, 1, or 2"
        ) from exc
    if high_validation_level not in (0, 1, 2):
        raise _fail(
            f"unsupported --high-validation value {high_validation!r}: use 0 (standard), 1, or 2"
        )
    if high_validation_level >= 1:
        from pocket_tts_stream.eval_harness.transcribers import _whisper_language

        whisper_lang = _whisper_language(language)
        if whisper_lang != "en":
            raise _fail(
                f"--high-validation {high_validation_level} requires an English --language: "
                f"{language!r} resolves to whisper language {whisper_lang!r}, and level-1+ "
                "validation is calibrated for English samples only"
            )
    min_rating_level: int | None = None
    if min_rating is not None:
        try:
            min_rating_level = int(min_rating)
        except ValueError as exc:
            raise _fail(
                f"unsupported --min-rating value {min_rating!r}: use an integer 0-10 "
                "(a bare --min-rating means 6)"
            ) from exc
        if not 0 <= min_rating_level <= 10:
            raise _fail(
                f"unsupported --min-rating value {min_rating_level}: use an integer 0-10 "
                "(a bare --min-rating means 6)"
            )
    samples = _collect_samples(sample)

    # Reference text: --text-file wins; otherwise the French alternate
    # passage is auto-selected when --language resolves to French (the
    # trap-aware substring rule checks french/fr BEFORE english/en — the
    # same order as transcribers._whisper_language, reused here).
    try:
        reference = load_reference(text_file)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    if text_file is None:
        from pocket_tts_stream.eval_harness.transcribers import _whisper_language

        if _whisper_language(language) == "fr":
            reference = FR_ALTERNATE_PASSAGE

    # Warn-and-skip gate (repo convention): a base install without the eval
    # extra exits 0 with a loud stderr warning instead of a traceback.
    from pocket_tts_stream.eval_harness import ensure_eval_deps

    try:
        ensure_eval_deps()
    except ImportError as exc:
        typer.echo(f"warning: pocket-tts-eval skipped: {exc}", err=True)
        raise typer.Exit(code=0) from exc

    # Heavy imports stay inside the command (--help never reaches them).
    from pocket_tts_stream.eval_harness.runner import NoSamplesError, run_eval
    from pocket_tts_stream.eval_harness.transcribers import create_transcriber

    try:
        transcriber_impl = create_transcriber(transcriber, model_size=model_size)
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    try:
        run_eval(
            samples,
            reference,
            language,
            outdir,
            transcriber_impl,
            quiet=quiet,
            root=sample if sample.is_dir() else None,
            thread=thread,
            model_size=model_size,
            transcriber_name=transcriber,
            force=force,
            high_validation=high_validation_level,
            min_rating=min_rating_level,
            best_fast=best_fast,
            print_chunks=print_chunks,
        )
    except NoSamplesError as exc:
        raise _fail(f"{exc} in {sample}") from exc
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if not quiet:
        typer.echo(f"results in {outdir}", err=True)


if __name__ == "__main__":  # pragma: no cover
    app()
