"""Earnings-21: utterance segmentation and audio loading.

The verbatim references have no word timings, so timings come from the corpus's Kaldi CTM
(an ASR hypothesis with word times) aligned to the reference by edit distance. A reference token
matched exactly to a CTM word is an anchor. Utterances are cut only between two anchors that
straddle a sentence end with a pause, so the audio of an utterance contains exactly its words.
"""
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from voicerl.engine import SAMPLE_RATE

ROOT = Path("data/earnings21/repo/earnings21")
MIN_PAUSE, MIN_LEN, TARGET_LEN, MAX_LEN = 0.15, 3.0, 6.0, 30.0
MIN_ANCHORED = 0.6


@dataclass
class Token:
    text: str  # as written, without trailing punctuation
    punct: str
    start: float | None = None  # set for anchors only
    end: float | None = None


@dataclass
class Utterance:
    call_id: str
    start: float
    end: float
    tokens: list[Token]


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def call_ids() -> list[str]:
    return sorted(p.stem for p in (ROOT / "transcripts/nlp_references").glob("*.nlp"))


def load_tokens(call_id: str) -> list[Token]:
    lines = (ROOT / f"transcripts/nlp_references/{call_id}.nlp").read_text().splitlines()[1:]
    tokens = [Token(f[0], f[4]) for f in (ln.split("|") for ln in lines)]
    ctm = [ln.split() for ln in (ROOT / f"output/rev/kaldi/ctm/{call_id}.ctm").read_text().splitlines()]
    hyp = [(_key(f[4]), float(f[2]), float(f[2]) + float(f[3])) for f in ctm]
    ref_keys, hyp_keys = [_key(t.text) for t in tokens], [h[0] for h in hyp]
    for tag, i1, i2, j1, _ in Levenshtein.opcodes(ref_keys, hyp_keys):
        if tag == "equal":
            for off in range(i2 - i1):
                if ref_keys[i1 + off]:
                    tokens[i1 + off].start, tokens[i1 + off].end = hyp[j1 + off][1], hyp[j1 + off][2]
    return tokens


def segment(call_id: str) -> list[Utterance]:
    tokens = load_tokens(call_id)
    cuts = []  # (index of first token after the cut, cut time)
    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        if a.punct in ".?!" and a.punct and a.end is not None and b.start is not None and b.start - a.end >= MIN_PAUSE:
            cuts.append((i + 1, (a.end + b.start) / 2))
    out, k = [], 0
    while k < len(cuts) - 1:
        j = k + 1
        while j < len(cuts) - 1 and cuts[j][1] - cuts[k][1] < TARGET_LEN:
            j += 1
        (i0, t0), (i1, t1) = cuts[k], cuts[j]
        span = tokens[i0:i1]
        anchored = sum(t.start is not None for t in span) / len(span)
        # a few reference files have punctuation shifted by one token ("Thank. you"); skip those spans
        shifted = any(a.punct and a.punct in ".?!" and b.text[:1].islower() for a, b in zip(span, span[1:]))
        if MIN_LEN <= t1 - t0 <= MAX_LEN and anchored >= MIN_ANCHORED and not shifted:
            out.append(Utterance(call_id, round(t0, 3), round(t1, 3), span))
        k = j
    return out


def load_call_audio(call_id: str) -> np.ndarray:
    """Whole call as 16 kHz mono float32."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(ROOT / f"media/{call_id}.mp3"),
         "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def clip(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    return audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
