"""Reference-text corpus for the eval harness (plan todo 2).

The default passage is the user's verbatim GPS text (supplied 2026-09-11)
extended with deliberate trap sentences (hard G2P words, hard-G2P noun
probes, punctuation, droppable short function words) so the round-trip
WER/CER run exposes the failure modes that matter for voice-clone
intelligibility.
``load_reference`` returns the file's text when ``--text-file`` is given,
the default passage otherwise; the CLI maps a missing file to a clean
exit 2 (todo 7).

Chunking contract (verified with ``build_runs`` paragraph/120, the same
settings the eval and the CLI use): the GPS repeat pair
"It tells me to turn left. I turn left." must synthesize inside ONE run,
otherwise the immediate-repeat trap cannot trigger. Two words below
differ from the user's verbatim text to hold that layout: "truly"
(lengthens the GPS sentence so the pair starts a fresh chunk) and "calmly"
(shortens the Yesterday sentence so it stays whole). The farm/chicken/
scenery sentences were replaced by denser hard-word traps to hold passage
length constant. The flower->bouquet swap (todo 3) was gate-verified to
preserve the layout: still 8 runs, pair inside run 3.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "CLARA_PASSAGE",
    "DEFAULT_PASSAGE",
    "DIAGNOSTIC_PHRASES",
    "FR_ALTERNATE_PASSAGE",
    "HARD_STRESS_PASSAGE",
    "load_reference",
]

# Kept navigation intro (pre-existing stand-in prose, unchanged).
_NAV_OPEN = """\
In 300 metres, turn right onto Harbor Street. Continue straight for two \
kilometres, then take the second exit at the roundabout.\
"""

# User GPS block: verbatim except "truly" and "calmly" (see module docstring).
_GPS = """\
My GPS and I have developed what I can only describe as a deeply, truly \
dysfunctional relationship. It tells me to turn left. I turn left. And \
somehow, I end up in a completely different neighborhood than expected. \
Yesterday, it calmly guided me past three stop signs, a rural brewery, and \
the colonel's Worcestershire sauce stand.\
"""

# Trap sentences appended to the GPS block:
#  - hard G2P / long words: "rural", "colonel's", "Worcestershire",
#    "pharmaceutical", "characteristically", "photosynthesis",
#    "electrocardiogram", "sixth" (fricative cluster).
#  - hard G2P noun: "bouquet" (WHY: the former "flower" was a homophone
#    coin-flip the ASR is blind to — Whisper transcribed it as "flour"
#    23x across the eval_out logs (63 of 128 phrase-recall lines read
#    `"flower" -> "flour"`, 0 the reverse), so the probe measured the
#    transcriber, not the clone. "bouquet" is unambiguous and still a
#    hard-G2P noun. "flour" stays: a real mispronunciation trap.
#  - punctuation: comma, semicolon, question mark, exclamation, apostrophe.
_TRAPS = """\
The pharmaceutical rep characteristically blamed photosynthesis and her \
electrocardiogram. She bought a bag of flour and a single yellow bouquet at \
the market. Stop! Wait; is this the right way? Yes - follow the signs, and \
don't miss the sixth turn.\
"""

#: The default reference text: nav intro + GPS block + trap sentences
#: (plain prose, no ``<|marker|>`` tags — markers are stripped by the
#: pipeline and would corrupt the WER word alignment).
DEFAULT_PASSAGE = _NAV_OPEN + " " + _GPS + " " + _TRAPS

# Diagnostic phrases registered for the metrics phrase-recall check (todo 3
# consumes this constant; keep the name stable, entries mirror the passage).
# Recall is count-based (see metrics.score): a phrase occurring Nx in the
# reference needs Nx occurrences in the transcript, so a dropped repeat
# scores MISS instead of hiding behind its surviving twin:
#  - "turn left": immediate-repeat trap (appears 2x above).
#  - "rural" / "Worcestershire" / "sixth": hard-word traps.
#  - "flour": hard mispronunciation trap (stays).
#  - "bouquet": hard-G2P noun in flower's old position — the former
#    "flower" was a homophone coin-flip the ASR is blind to (Whisper
#    transcribed it as "flour" 23x across the eval_out logs; 63 of 128
#    phrase-recall lines read `"flower" -> "flour"`, 0 the reverse), so
#    the probe measured the transcriber, not the clone.
#  - "sixth": fricative-cluster trap.
DIAGNOSTIC_PHRASES: list[str] = [
    "turn left",
    "rural",
    "Worcestershire",
    "flour",
    "bouquet",
    "sixth",
]

# Shorter French alternate passage. Selection rule (implemented by the CLI in
# todo 7, NOT here): auto-select when ``--language`` resolves to French;
# ``--text-file`` overrides either passage.
FR_ALTERNATE_PASSAGE = (
    "Tournez à gauche après la boulangerie, puis continuez tout droit pendant "
    "cinq cents mètres. Au rond-point, prenez la deuxième sortie vers le "
    "vieux port. J'achète de la farine et une fleur au marché, et je vous "
    "retrouve à la fontaine. Attention ; la rue est étroite, alors roulez "
    "lentement."
)

# Clara welcome passage: user's verbatim text (supplied 2026-09-13), normalized
# per plan todo 1 — runs of whitespace collapsed to single spaces, doubled
# apostrophes ('') replaced by single ones, ends stripped, no marker tags.
CLARA_PASSAGE = (
    "Hi there, welcome in, this is Clara, so glad you're here! We're strolling "
    "along the sunny harbor this Friday afternoon. What do you love doing on such lazy "
    "days? I believe fresh oranges, sweet honey, and soft morning light fix almost anything. "
    "So settle in, breathe easy, and tell me what's truly on your mind?"
)


# Theo hard-stress passage: fully distinct from CLARA_PASSAGE (owner ruling
# 2026-09-14: no "Clara" in any casing, speaker persona "Theo", distinct
# passage name). Trap inventory:
#  - immediate-repeat pair "Do you take them? I take them." (new wording,
#    NOT the GPS turn-left pair);
#  - alliteration runs: "Some mornings / Some mornings", "wake up" x3,
#    "soft and slow and strangely sweet";
#  - hard G2P words: rural, colonel, Worcestershire, bouquet, sixth,
#    pharmaceutical, characteristically (no "flower" reuse);
#  - number "Sixty" / "two"; semicolons, question and exclamation marks;
#  - long droppable closer sentence (the observed silent whole-sentence
#    drop shape; it straddles the last run boundary, itself a documented
#    drop mode).
# Layout gate (build_runs paragraph/120, the eval's exact settings):
# 8 runs, repeat pair inside ONE run (1-based run 6, index 5).
HARD_STRESS_PASSAGE = (
    "Hello and welcome back; this is Theo, reading your letters on a slow "
    "Sunday. Sixty of you asked the same question: how do I stay calm when "
    "everything goes wrong? Honestly, I don't always know. Some mornings I "
    "wake up cheerful. Some mornings I wake up tired. I wake up anyway, brew "
    "strong coffee, and stroll past the rural bakery. The colonel next door "
    "grows a proud bouquet of roses; his Worcestershire sauce smells "
    "wonderful. Yesterday the pharmacist read her sixth prescription, "
    "sighed, and said, take two tablets! Do you take them? I take them. "
    "Still, the week drifts by, soft and slow and strangely sweet, and the "
    "pharmaceutical calendar on my wall stays characteristically quiet."
)


def load_reference(text_file: Path | None) -> str:
    """Return the reference text: the file's contents, or the default passage.

    Raises ``FileNotFoundError`` naming the path when ``text_file`` is given
    but missing (the CLI maps this to a clean exit 2).
    """
    if text_file is None:
        return DEFAULT_PASSAGE
    try:
        return text_file.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"reference text file not found: {text_file}") from exc
