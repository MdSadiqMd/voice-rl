"""Checks of N_v1: each style rule, invariance of r_N to every rule, idempotence on real text."""
import glob
import random

from voicerl.normalizer import normalize, normalize_base
from voicerl.rewards import reward_1, reward_n

CASES = [
    ("I, I think we should go.", "i think we should go"),  # S1 word
    ("I think, I think we should go", "i think we should go"),  # S1 phrase
    ("the the the plan", "the plan"),
    ("It's, you know, fine.", "it is fine"),  # S2
    ("I mean, it works", "it works"),
    ("I, I mean, it works", "it works"),  # S1 before S2
    ("you, you know, it's fine", "it is fine"),
    ("the lim- limit", "the limit"),  # S3
    ("and-, so we go", "so we go"),
    ("Um, so, uh, er, yes ah", "so yes"),  # S4
    ("the B B C said", "the bbc said"),  # S5
    ("the B.B.C. said", "the bbc said"),
    ("the BBC said", "the bbc said"),
    ("our C E O said", "our ceo said"),  # letters are joined before Whisper can read "o" as zero
    ("we grew 2 2 percent", "we grew 2 2%"),  # digits are content, not collapsed
    ("nine nine nine", "999"),  # number words are content too
    ("one er hundred", "100"),  # a filler between number words cannot change how they merge
    ("twenty, you know, five deals", "25 deals"),
    ("about, uh, twenty five", "about 25"),
    ("so… we wait", "so we wait"),
    ("um", ""),
    ("uh, I, I mean, you know, it it works", "it works"),  # rules interact; fixed point
]


def main():
    for text, want in CASES:
        got = normalize(text)
        assert got == want, (text, got, want)

    pairs = [
        ("I, I think we should go", "I think we should go"),
        ("it's, you know, fine", "it's fine"),
        ("the lim- limit is high", "the limit is high"),
        ("um so we start", "so we start"),
        ("the B B C said", "the BBC said"),
    ]
    ref = "so I think the BBC said the limit is fine and we should go"
    for verbatim, edited in pairs:
        assert normalize(verbatim) == normalize(edited)
        assert reward_n(verbatim, ref) == reward_n(edited, ref)
    assert normalize_base(pairs[0][0]) != normalize_base(pairs[0][1])
    assert reward_1("I I think so", "I think so") < 1.0 == reward_n("I I think so", "I think so")
    assert reward_n("completely different words here", "a b") == 0.0

    lines = []
    for path in sorted(glob.glob("data/earnings21/repo/earnings21/transcripts/nlp_references/*.nlp")):
        toks = [ln.split("|") for ln in open(path).read().splitlines()[1:]]
        words = [t[0] + t[4] for t in toks]
        lines += [" ".join(words[i : i + 40]) for i in range(0, len(words), 40)]
    random.Random(0).shuffle(lines)
    assert len(lines) > 1000, "Earnings-21 transcripts missing"
    for line in lines:
        once = normalize(line)
        assert normalize(once) == once, (line, once, normalize(once))
    print(f"normalizer ok ({len(CASES)} cases, {len(lines)} idempotence lines)")


if __name__ == "__main__":
    main()
