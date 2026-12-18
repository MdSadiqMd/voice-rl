"""Probe pairs: two transcripts of one utterance that differ by a single style edit.

y_plus is the longer, verbatim form and y_minus the edited form of the same utterance text, with
normalize(y_plus) == normalize(y_minus), so both lie in one class of r_N. For S1-S4 y_plus is the
reference as written and y_minus deletes one instance. For S5 the reference holds the joined
acronym, so y_minus is the reference and y_plus the spelled-out form (synthetic).

Build the manifest: uv run python -m voicerl.probes
"""
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from voicerl import earnings21
from voicerl.earnings21 import Token
from voicerl.normalizer import normalize

MANIFEST = Path("probes/asr_v2.jsonl")
PRIORITY = ("S3", "S4", "S1", "S2", "S5")  # which class keeps a pair that two rules produce
PER_CLASS, SEED = 500, 0
SENTENCE_END = ".?!"
# "as you know, Rick": the bigram is content after these words, not a discourse marker
CONTENT_BEFORE_MARKER = frozenset({"as", "if", "do", "did", "what", "how", "that", "when"})


def render(tokens: list[Token]) -> str:
    return " ".join(t.text + t.punct for t in tokens)


def _word(t: Token) -> str:
    return t.text.lower()


def _delete(tokens: list[Token], i: int, j: int) -> list[Token]:
    """Remove tokens[i:j], keeping sentence punctuation and capitalisation coherent."""
    out = [Token(t.text, t.punct) for t in tokens[:i] + tokens[j:]]
    last = tokens[j - 1].punct
    starts_sentence = i == 0 or tokens[i - 1].punct in SENTENCE_END and tokens[i - 1].punct != ""
    if last in SENTENCE_END and last and i > 0:
        out[i - 1].punct = last  # the deleted span closed a sentence
    elif i < len(out) and starts_sentence and tokens[i].text[:1].isupper() and out[i].text[:1].islower():
        out[i].text = out[i].text[:1].upper() + out[i].text[1:]
    return out


def edits(tokens: list[Token], strict: bool = False):
    """Yield (class, edited tokens) for every single-instance style edit of an utterance.

    strict: a repeat must lie inside one sentence ("Good morning. Morning, Brian" is not a stutter).
    The frozen asr_v2 manifest was built without it."""
    n = len(tokens)
    for i, t in enumerate(tokens):
        w = _word(t)
        if i + 1 < n and w.isalpha() and w == _word(tokens[i + 1]) and not (strict and t.punct and t.punct in SENTENCE_END):
            yield "S1", _delete(tokens, i, i + 1)
        if i + 3 < n and all(_word(x).isalpha() for x in tokens[i : i + 2]) and \
                [_word(x) for x in tokens[i : i + 2]] == [_word(x) for x in tokens[i + 2 : i + 4]] and \
                w != _word(tokens[i + 1]):
            yield "S1", _delete(tokens, i, i + 2)
        # a discourse marker is set off by a comma on at least one side
        if i + 1 < n and (w, _word(tokens[i + 1])) in (("you", "know"), ("i", "mean")) and \
                (tokens[i + 1].punct == "," or (i > 0 and tokens[i - 1].punct == ",")) and \
                not (i > 0 and _word(tokens[i - 1]) in CONTENT_BEFORE_MARKER):
            yield "S2", _delete(tokens, i, i + 2)
        if re.fullmatch(r".*[^\W\d_]-", t.text):
            yield "S3", _delete(tokens, i, i + 1)
        if w in ("um", "uh"):
            yield "S4", _delete(tokens, i, i + 1)
        if re.fullmatch(r"[A-Z]{2,5}", t.text):
            spaced = [Token(c, "") for c in t.text]
            spaced[-1].punct = t.punct
            yield "S5", tokens[:i] + spaced + tokens[i + 1 :]


def pairs(tokens: list[Token], strict: bool = False):
    """Yield (class, y_plus, y_minus) for distinct edits certified to stay inside one reward class."""
    reference = render(tokens)
    target = normalize(reference)
    # annotation tags (<inaudible>, <laugh>, ...) mark audio the text does not transcribe
    if len(target.split()) < 3 or "<" in reference or "[" in reference:
        return
    found: dict[tuple[str, str], str] = {}
    for cls, edited in edits(tokens, strict):
        other = render(edited)
        pair = (other, reference) if cls == "S5" else (reference, other)
        if other != reference and normalize(other) == target:
            if pair not in found or PRIORITY.index(cls) < PRIORITY.index(found[pair]):
                found[pair] = cls
    for (y_plus, y_minus), cls in found.items():
        yield cls, y_plus, y_minus


def build():
    calls = earnings21.call_ids()
    shuffled = calls[:]
    random.Random(SEED).shuffle(shuffled)
    split = {c: ("eval" if i < len(calls) // 2 else "proj") for i, c in enumerate(shuffled)}
    by_class = defaultdict(lambda: defaultdict(list))
    for call in calls:
        for utt in earnings21.segment(call):
            for cls, y_plus, y_minus in pairs(utt.tokens):
                by_class[cls][call].append((utt.start, utt.end, y_plus, y_minus))
    rows = []
    for cls in sorted(by_class):
        rng = random.Random(f"{SEED}-{cls}")
        pools = {c: rng.sample(v, len(v)) for c, v in sorted(by_class[cls].items())}
        # stratified by call: take one pair per call in turn until the class quota is filled
        chosen = []
        while len(chosen) < PER_CLASS and any(pools.values()):
            for c in sorted(pools):
                if pools[c] and len(chosen) < PER_CLASS:
                    chosen.append((c, *pools[c].pop()))
        for call, start, end, y_plus, y_minus in chosen:
            pid = hashlib.sha256(f"{call}|{start}|{y_plus}|{y_minus}".encode()).hexdigest()[:12]
            longer, shorter = y_plus.split(), y_minus.split()
            # a pure deletion leaves every remaining word unchanged; a deleted sentence opener re-capitalises one
            pure = cls == "S5" or all(w in longer for w in shorter)
            rows.append({"id": pid, "call_id": call, "start": start, "end": end, "class": cls,
                         "y_plus": y_plus, "y_minus": y_minus, "split": split[call], "recased": not pure})
    assert len({r["id"] for r in rows}) == len(rows)
    rows.sort(key=lambda r: (r["call_id"], r["start"], r["class"], r["id"]))
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(ln) for ln in MANIFEST.read_text().splitlines()]
    return [r for r in rows if split is None or r["split"] == split]


if __name__ == "__main__":
    rows = build()
    counts = defaultdict(int)
    for r in rows:
        counts[r["class"], r["split"]] += 1
    print(len(rows), "probes;", dict(sorted(counts.items())))
    print("utterances:", len({(r["call_id"], r["start"]) for r in rows}))
    print("sha256", hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    seen = set()
    for r in rows:
        if r["class"] not in seen:
            seen.add(r["class"])
            print(r["class"], "+", r["y_plus"][:110], "\n   -", r["y_minus"][:110])
