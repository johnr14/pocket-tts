"""Sidecar-YAML find/read/merge helpers for the eval resume flow (plans T4/T5).

A yaml-bearing sample keeps a ``<stem>.yaml`` next to its input audio. The
eval never creates a sidecar (update-if-exists): T4 finds and reads one for
the skip-check, T5 merges the fresh run's ``qa`` block into it and applies
the downgrade-only ``user_rating`` rating. Every failure (missing pyyaml,
unreadable/corrupt file, wrong shape) warns on stderr and is a no-op /
no-hit — never an exception into the eval. The pyyaml import stays lazy so
importing this module stays stdlib-only.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

#: The pinned ``qa.thresholds`` string (external contract, plan Scope). It
#: mirrors the runner's ``FAIL_WER_ABOVE``/``REVIEW_WER_ABOVE`` constants,
#: which cannot be imported here without an import cycle — keep the two in
#: sync (tier-constant changes are out of scope by plan).
THRESHOLDS = "eval-tiers:REVIEW_WER_ABOVE=0.10,FAIL_WER_ABOVE=0.15"

#: Fixed-order warn-token list (external contract): keyword-miss REVIEW at
#: low WER, WER-driven REVIEW, unconfirmed-drop WARN.
_WARN_TOKEN_ORDER = ("eval-keyword-miss", "eval-wer-review", "eval-drop-warn")


def find_sidecar(sample: Path) -> Path | None:
    """The sample's sidecar ``<stem>.yaml`` when it exists, else ``None``.

    Exact ``with_suffix(".yaml")`` on the literal filename — no case games
    (``SAMPLE.WAV`` looks for ``SAMPLE.yaml``). Never creates the file.
    """
    sidecar = Path(sample).with_suffix(".yaml")
    return sidecar if sidecar.exists() else None


def read_eval_state(yaml_path: Path) -> dict | None:
    """The sidecar's ``qa`` eval state for the resume skip-check, or ``None``.

    Reads ``qa.eval_fingerprint`` / ``qa.source_sha256`` (the skip key) plus
    ``qa.metrics.{wer,cer}`` (raw fractions), ``qa.eval_counts.
    {mispronounced,missing,extra,dropped}`` (ints) and ``qa.eval_verdict``
    — everything the yaml-only-hit REDUCED block + ranking row need. T5's
    sidecar-source rescue adds two more reads: ``qa.asr.transcript`` (the
    main pass's cached transcript; absent/malformed degrades to ``""``) and
    ``qa.validation[]`` entries (``passage``/``wer``/``cer``/``eval_verdict``
    /``eval_counts``/``eval_fingerprint``, the same payload keys
    :func:`_build_qa` writes) — a per-entry malformed field DROPS that
    entry (the planning arm treats a missing entry as a missing passage,
    which re-synthesizes it), a non-list ``validation`` is a ``None`` no-hit.
    ``None`` on a missing/unreadable/corrupt file, a non-mapping root, or
    any missing/wrong-typed skip key — a tolerant no-hit that re-processes,
    never a raise into the eval.
    """
    try:
        import yaml
    except ImportError:
        return None
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    qa = data.get("qa")
    if not isinstance(qa, dict):
        return None
    fingerprint = qa.get("eval_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        return None
    source_sha256 = qa.get("source_sha256")
    if not isinstance(source_sha256, str) or not source_sha256:
        return None
    metrics = qa.get("metrics")
    if not isinstance(metrics, dict):
        return None
    wer = metrics.get("wer")
    cer = metrics.get("cer")
    if not isinstance(wer, (int, float)) or isinstance(wer, bool):
        return None
    if not isinstance(cer, (int, float)) or isinstance(cer, bool):
        return None
    counts = qa.get("eval_counts")
    if not isinstance(counts, dict):
        return None
    state: dict = {
        "eval_fingerprint": fingerprint,
        "source_sha256": source_sha256,
        "wer": float(wer),
        "cer": float(cer),
    }
    for key in ("mispronounced", "missing", "extra", "dropped"):
        value = counts.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        state[key] = value
    verdict = qa.get("eval_verdict")
    if not isinstance(verdict, str) or not verdict:
        return None
    state["verdict"] = verdict
    asr = qa.get("asr")
    if isinstance(asr, dict) and isinstance(asr.get("transcript"), str):
        state["transcript"] = asr["transcript"]
    else:
        state["transcript"] = ""
    # T5 sidecar-source rescue entries: per-entry tolerant (a malformed
    # entry is dropped — the planning arm re-synthesizes that passage), a
    # wrong-typed list is a no-hit. Entries carry the exact payload keys
    # _build_qa writes, counts flattened for the hydration site.
    entries = qa.get("validation", [])
    if not isinstance(entries, list):
        return None
    validation: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        passage = entry.get("passage")
        wer = entry.get("wer")
        cer = entry.get("cer")
        entry_verdict = entry.get("eval_verdict")
        fingerprint = entry.get("eval_fingerprint")
        counts = entry.get("eval_counts")
        if not isinstance(passage, str) or not passage:
            continue
        if not isinstance(wer, (int, float)) or isinstance(wer, bool):
            continue
        if not isinstance(cer, (int, float)) or isinstance(cer, bool):
            continue
        if not isinstance(entry_verdict, str) or not entry_verdict:
            continue
        if not isinstance(fingerprint, str) or not fingerprint:
            continue
        if not isinstance(counts, dict):
            continue
        for key in ("mispronounced", "missing", "extra", "dropped"):
            value = counts.get(key)
            if not isinstance(value, int) or isinstance(value, bool):
                break
        else:
            validation.append(
                {
                    "passage": passage,
                    "wer": float(wer),
                    "cer": float(cer),
                    "verdict": entry_verdict,
                    "eval_fingerprint": fingerprint,
                    "mispronounced": counts["mispronounced"],
                    "missing": counts["missing"],
                    "extra": counts["extra"],
                    "dropped": counts["dropped"],
                }
            )
    state["validation"] = validation
    return state


def backfill_needed(sidecar: Path, fingerprint: str) -> bool:
    """Whether an existing, READABLE sidecar lacks a current ``qa`` block.

    True when the file parses, is a mapping, and its ``qa`` block is absent
    or holds a stale ``qa.eval_fingerprint`` (``!= fingerprint``) — the
    skip-path backfill may heal it. False when the file is unreadable or
    corrupt, or its root is not a mapping (the never-overwrite policy: the
    eval cannot see the file's content, so it must not rewrite it), and
    false when ``qa.eval_fingerprint`` already matches (nothing to heal).
    A missing pyyaml also reads as false: the YAML step is inert without it.
    """
    try:
        import yaml
    except ImportError:
        return False
    try:
        data = yaml.safe_load(Path(sidecar).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False
    if not isinstance(data, dict):
        return False
    qa = data.get("qa")
    if not isinstance(qa, dict):
        return True
    return qa.get("eval_fingerprint") != fingerprint


def _yaml_skip_warning(reason: str) -> None:
    """The one loud stderr line for a skipped yaml step (eval keeps running)."""
    print(f"warning: pocket-tts-eval yaml skipped: {reason}", file=sys.stderr, flush=True)


def _mapped_verdict(eval_verdict: str, causes: dict[str, bool]) -> tuple[str, list[str], list[str]]:
    """(plain verdict, fail_tokens, warn_tokens) for the raw tier + causes.

    ``qa.verdict`` never holds a token string: FAIL keeps the tier with its
    causes in ``fail_tokens`` (fixed order), REVIEW maps down to ``WARN``
    with its firing causes in ``warn_tokens`` (the fixed
    :data:`_WARN_TOKEN_ORDER`), WARN keeps the tier with the unconfirmed
    drop cause, PASS is bare.
    """
    if eval_verdict == "FAIL":
        fail_tokens = []
        if causes["wer_fail"]:
            fail_tokens.append("eval-wer-fail")
        if causes["drop_confirmed"]:
            fail_tokens.append("eval-drop-confirmed")
        return "FAIL", fail_tokens, []
    if eval_verdict == "REVIEW":
        warn_tokens = [
            token
            for token, cause in zip(
                _WARN_TOKEN_ORDER,
                (causes["keyword_miss"], causes["wer_review"], causes["drop_present"]),
            )
            if cause
        ]
        return "WARN", [], warn_tokens
    if eval_verdict == "WARN":
        return "WARN", [], ["eval-drop-warn"] if causes["drop_present"] else []
    return "PASS", [], []


def _build_qa(payload: dict) -> dict:
    """The exact Scope-shape ``qa`` block for one fresh sample result.

    Keys are the payload contract from the runner (``wer``/``cer`` raw
    fractions, ``asr_*`` provenance, ``eval_verdict`` raw tier, the cause
    booleans, ``eval_counts``, hashes, ``notes``); ``analyzed_at`` is UTC
    now and ``thresholds`` the pinned string. The plan-todo-10 additive
    keys read the runner's validation records: ``validation`` (one
    normalized entry per passage, level order, each entry carrying the
    RUN's ``eval_fingerprint``) and ``overall_wer``/``overall_cer`` (the
    runner's todo-7 max properties — never recomputed here). A payload
    without them (pre-validation shape) yields ``validation: []`` and
    overall == main, so every fresh ``qa`` block always carries the trio.
    """
    causes = {
        "wer_fail": bool(payload.get("wer_fail")),
        "wer_review": bool(payload.get("wer_review")),
        "drop_confirmed": bool(payload.get("drop_confirmed")),
        "keyword_miss": bool(payload.get("keyword_miss")),
        "drop_present": bool(payload.get("drop_present")),
    }
    verdict, fail_tokens, warn_tokens = _mapped_verdict(payload["eval_verdict"], causes)
    counts = payload["eval_counts"]
    validation = [
        {
            "passage": entry["passage"],
            "wer": entry["wer"],
            "cer": entry["cer"],
            "eval_verdict": entry["eval_verdict"],
            "eval_counts": {
                "mispronounced": entry["eval_counts"]["mispronounced"],
                "missing": entry["eval_counts"]["missing"],
                "extra": entry["eval_counts"]["extra"],
                "dropped": entry["eval_counts"]["dropped"],
            },
            "eval_fingerprint": entry["eval_fingerprint"],
        }
        for entry in payload.get("validation", ())
    ]
    return {
        "metrics": {"wer": payload["wer"], "cer": payload["cer"]},
        "asr": {
            "model": payload["asr_model"],
            "transcript": payload["asr_transcript"],
            "language": payload["asr_language"],
            "audio": payload["asr_audio"],
        },
        "eval_verdict": payload["eval_verdict"],
        "verdict": verdict,
        "fail_tokens": fail_tokens,
        "warn_tokens": warn_tokens,
        "eval_counts": {
            "mispronounced": counts["mispronounced"],
            "missing": counts["missing"],
            "extra": counts["extra"],
            "dropped": counts["dropped"],
        },
        "source_sha256": payload["source_sha256"],
        "eval_fingerprint": payload["eval_fingerprint"],
        "notes": payload["notes"],
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": THRESHOLDS,
        # Plan-todo-10 additive keys, appended last so the existing key
        # sequence keeps its meaning byte-stable.
        "validation": validation,
        "overall_wer": payload.get("overall_wer", payload["wer"]),
        "overall_cer": payload.get("overall_cer", payload["cer"]),
    }


def apply_machine_rating(data: dict, wer: float) -> None:
    """Downgrade-only ``user_rating`` write keyed off the raw-WER bands.

    ``WER >= 0.15 -> 0``, ``0.10 < WER < 0.15 -> 4`` (exactly 0.10
    untouched — REVIEW_WER_ABOVE is a strict ``>``; exactly 0.15 -> 0 —
    FAIL_WER_ABOVE is ``>=``); ``WER <= 0.10`` leaves the rating untouched
    (the accepted edge: non-WER FAIL/REVIEW outcomes never touch it).
    Absent rating -> write the machine value; int present -> write only if
    lower (human curation wins ties and up); non-int present -> untouched
    plus a note in ``qa.notes``.
    """
    machine = 0 if wer >= 0.15 else 4 if wer > 0.10 else None
    if machine is None:
        return
    current = data.get("user_rating")
    if current is None:
        data["user_rating"] = machine
        return
    if isinstance(current, bool) or not isinstance(current, int):
        qa = data.get("qa")
        if isinstance(qa, dict):
            existing = qa.get("notes")
            note = "user_rating untouched (non-int present)"
            qa["notes"] = f"{existing}; {note}" if existing else note
        return
    if machine < current:
        data["user_rating"] = machine


def write_eval_yaml(sidecar: Path, payload: dict) -> None:
    """Merge the fresh run's ``qa`` block into an existing sidecar.

    Update-if-exists: a missing file returns without writing (the caller
    guarantees existence; this is the double guard) — the eval never
    creates sidecars. The merge preserves unknown top-level keys and
    unknown ``qa`` sub-keys verbatim and refreshes only the known Scope
    keys (the plan-todo-10 validation/overall_* trio included,
    current-run-wins), then applies the downgrade-only machine rating off
    the raw main WER.
    Every failure — missing pyyaml, unreadable/corrupt sidecar, non-mapping
    root, malformed payload, unwritable file — is one stderr warning and a
    no-op; it never raises into the eval.
    """
    sidecar = Path(sidecar)
    try:
        import yaml
    except ImportError as exc:
        _yaml_skip_warning(f"pyyaml missing ({exc})")
        return
    if not sidecar.exists():
        return
    try:
        data = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        _yaml_skip_warning(f"unreadable sidecar {sidecar}: {exc}")
        return
    if not isinstance(data, dict):
        _yaml_skip_warning(f"sidecar {sidecar} root is not a mapping")
        return
    try:
        qa = _build_qa(payload)
    except (KeyError, TypeError) as exc:
        _yaml_skip_warning(f"malformed payload for {sidecar}: {exc}")
        return
    existing_qa = data.get("qa")
    # Current-run-wins: every ``qa`` key — including the always-emitted
    # validation/overall_wer/overall_cer trio — overwrites the existing
    # block, so a re-run (e.g. a level-0 re-run) clears stale validation
    # entries; each entry carries its own ``eval_fingerprint``, so history
    # stays auditable in git, not in the sidecar.
    data["qa"] = {**existing_qa, **qa} if isinstance(existing_qa, dict) else qa
    apply_machine_rating(data, payload["wer"])
    try:
        sidecar.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    except OSError as exc:
        _yaml_skip_warning(f"could not write sidecar {sidecar}: {exc}")
