"""N_v2, the frozen style normaliser, and N_0, the Whisper-only normaliser.

The reward symmetry is the partition of transcripts into fibres of normalize(): two transcripts
are in the same reward class iff normalize() maps them to the same string. S1-S5 name the kinds
of edit that usually stay inside a fibre; a probe pair counts only if it is certified by
normalize(y_plus) == normalize(y_minus).

normalize(text) iterates one pass P to a fixed point (so it is idempotent). P is:
  1. tokenise: lowercase; drop bracketed spans and ellipses; split dotted initials ("b.b.c." ->
     "b b c"); split on whitespace; strip punctuation from both ends of each token.
  2. style reduction on these raw words, BEFORE any number or spelling normalisation, so that a
     disfluency between number words cannot change how numbers merge. Repeated to a fixed point:
       S3  delete partial words (token ends in a hyphen);
       S4  delete fillers (uh, um, er, ah, hmm, mm, mhm, mmm);
       S5  join a run of >= 2 single-letter tokens ("b b c" -> "bbc"), unless the run is one
           repeated "i" or "a" (a stutter, left to S1);
       S1  collapse an immediately repeated word or 2-word phrase (number words and tokens with
           digits are content and never collapsed);
       S2  delete the bigrams "you know" and "i mean" (after S1, so "i, i mean" -> "i mean" -> "").
  3. N_0: Whisper EnglishTextNormalizer (contractions, numbers, spellings).
"""
import json
import re
from functools import lru_cache
from importlib.resources import files

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

VERSION = "N_v2"
FILLERS = frozenset({"uh", "um", "er", "ah", "hmm", "mm", "mhm", "mmm"})
MARKERS = frozenset({("you", "know"), ("i", "mean")})
NUMBER_WORDS = frozenset(
    "zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion trillion point double triple".split()
)
_BRACKETED = re.compile(r"[<\[][^>\]]*[>\]]|\(([^)]+?)\)")
_ELLIPSIS = re.compile(r"…|\.{2,}")
_INITIAL_DOT = re.compile(r"(?<![a-z0-9])([a-z])\.(?=[a-z](?![a-z0-9])|\s|$)")
_EDGE = ".,;:!?\"'()[]{}…—–"
MAX_PASSES = 12

_whisper = EnglishTextNormalizer(
    json.loads(files("voicerl").joinpath("assets/whisper_english_spellings.json").read_text())
)


def tokenize(text: str) -> list[str]:
    text = _ELLIPSIS.sub(" ", _BRACKETED.sub(" ", text.lower()))
    text = _INITIAL_DOT.sub(r"\1 ", text)
    words = (w.strip(_EDGE) for w in text.split())
    return [w for w in words if w.strip("-")]


def _collapsible(w: str) -> bool:
    return w not in NUMBER_WORDS and not any(c.isdigit() for c in w)


def _style_pass(words: list[str]) -> list[str]:
    words = [w for w in words if w not in FILLERS and not w.endswith("-")]
    out: list[str] = []
    i, n = 0, len(words)
    while i < n:
        j = i
        while j < n and len(words[j]) == 1 and words[j].isalpha():
            j += 1
        run = words[i:j]
        if len(run) >= 2 and not (len(set(run)) == 1 and run[0] in "ia"):
            out.append("".join(run))
            i = j
        else:
            out.append(words[i])
            i += 1
    words, out = out, []
    for w in words:
        out.append(w)
        if len(out) >= 2 and out[-1] == out[-2] and _collapsible(w):
            out.pop()
        elif len(out) >= 4 and out[-2:] == out[-4:-2] and _collapsible(out[-1]) and _collapsible(out[-2]):
            del out[-2:]
    words, out = out, []
    for w in words:
        out.append(w)
        if len(out) >= 2 and (out[-2], out[-1]) in MARKERS:
            del out[-2:]
    return out


def style_reduce(words: list[str]) -> list[str]:
    while True:
        new = _style_pass(words)
        if new == words:
            return words
        words = new


@lru_cache(maxsize=1 << 18)
def normalize_base(text: str) -> str:
    """N_0: Whisper normaliser only; the reference's style convention still counts."""
    return _whisper(text).strip()


@lru_cache(maxsize=1 << 18)
def normalize(text: str) -> str:
    """N_v2: constant on S1-S5 style variants (see module docstring)."""
    for _ in range(MAX_PASSES):
        new = _whisper(" ".join(style_reduce(tokenize(text)))).strip()
        if new == text:
            return text
        text = new
    raise ValueError(f"normalize() did not reach a fixed point: {text!r}")
