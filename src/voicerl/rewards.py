"""Word error rate and the content rewards r_N (style-invariant), r_1 (convention-sensitive) and
r_rec (style-invariant recall of content words)."""
from collections import Counter
from collections.abc import Callable

from rapidfuzz.distance import Levenshtein

from voicerl.normalizer import normalize, normalize_base


def word_errors(hyp: str, ref: str) -> tuple[int, int]:
    """(edit distance in words, reference length) for already-normalised strings."""
    r = ref.split()
    return Levenshtein.distance(hyp.split(), r), len(r)


def reward(hyp: str, ref: str, norm: Callable[[str], str] = normalize) -> float:
    """1 - min(WER, 1) after normalising both sides. The reference must normalise to >= 1 word."""
    try:
        hyp = norm(hyp)
    except ValueError:  # a pathological rollout the normaliser cannot settle on scores zero instead of ending the run
        return 0.0
    errors, n = word_errors(hyp, norm(ref))
    return 1.0 - min(errors / n, 1.0)


def reward_n(hyp: str, ref: str) -> float:
    return reward(hyp, ref, normalize)


def reward_1(hyp: str, ref: str) -> float:
    return reward(hyp, ref, normalize_base)


def reward_rec(hyp: str, ref: str) -> float:
    """Recall of the reference's content words (five or more characters, or containing a digit) in
    the hypothesis, as multisets, after N_v2 on both sides; all words if the reference has no
    content word. Like r_N it sees only normalised text, so it is blind to the same style pairs,
    but it ignores word order, insertions and short function words."""
    try:
        h = Counter(normalize(hyp).split())
    except ValueError:
        return 0.0
    words = normalize(ref).split()
    r = Counter(w for w in words if len(w) >= 5 or any(c.isdigit() for c in w)) or Counter(words)
    return sum(min(n, h[w]) for w, n in r.items()) / sum(r.values())


def reward_reclp(hyp: str, ref: str) -> float:
    """reward_rec minus a length penalty min(1, max(0, |hyp| / |ref| - 1)) on N_v2 words: recall
    still ignores order and short words, but every word beyond the reference's length costs
    1 / |ref|, so looping the transcript loses more than it can gain. The cap keeps one runaway
    rollout from swamping its group's reward variance."""
    try:
        n_hyp = len(normalize(hyp).split())
    except ValueError:
        return -1.0  # the floor: before the 1.7B replication this was 0.0, which outranked a capped loop
    return reward_rec(hyp, ref) - min(1.0, max(0.0, n_hyp / max(1, len(normalize(ref).split())) - 1.0))


def reward_prlp(hyp: str, ref: str) -> float:
    """Mirror of reward_reclp: precision of the hypothesis's content words against the reference's,
    as multisets after N_v2 (all words if the hypothesis has none), minus a shortfall penalty
    max(0, 1 - |hyp| / |ref|) on N_v2 words. Recall-type errors cost nothing except through
    length: a missing word costs 1 / |ref|, a wrong or invented content word costs precision."""
    try:
        hw = normalize(hyp).split()
    except ValueError:
        return -1.0
    rw = normalize(ref).split()
    h, r = _content(hw) or Counter(hw), Counter(rw)
    if not h:
        return -1.0  # an empty hypothesis: zero precision and the full shortfall
    return sum(min(n, r[w]) for w, n in h.items()) / sum(h.values()) - max(0.0, 1.0 - len(hw) / max(1, len(rw)))


def _content(words: list[str]) -> Counter:
    return Counter(w for w in words if len(w) >= 5 or any(c.isdigit() for c in w))


def reward_cf(hyp: str, ref: str) -> float:
    """F1 of content words (as in reward_rec) between hypothesis and reference, as multisets, after
    N_v2; all words if the reference has no content word. Unlike reward_rec, extra content words
    cost precision, so looping the transcript does not pay. Blind to order and short words."""
    try:
        hw = normalize(hyp).split()
    except ValueError:
        return 0.0
    rw = normalize(ref).split()
    r = _content(rw)
    h = _content(hw) if r else Counter(hw)
    r = r or Counter(rw)
    hit = sum(min(n, h[w]) for w, n in r.items())
    return 2 * hit / (sum(r.values()) + sum(h.values())) if hit else 0.0


def edit_cost(hyp: list[str], ref: list[str], weight: list[float], insertion: float = 1.0) -> float:
    """Cheapest alignment of hyp to ref when deleting or substituting ref word j costs weight[j] and an extra word costs `insertion`."""
    row = [insertion * i for i in range(len(hyp) + 1)]
    for r, w in zip(ref, weight):
        new = [row[0] + w]
        for i, h in enumerate(hyp):
            new.append(min(row[i] + (0.0 if h == r else w), row[i + 1] + w, new[i] + insertion))
        row = new
    return row[-1]


def _weighted(weight_fn: Callable[[int, list[str]], float]) -> Callable[[str, str], float]:
    """1 - min(1, weighted edit cost / total reference weight) on N_v2 words. Every edit costs something, so the
    reference is the only transcript that scores 1."""
    def reward(hyp: str, ref: str) -> float:
        try:
            hw = normalize(hyp).split()
        except ValueError:
            return 0.0
        rw = normalize(ref).split()
        w = [weight_fn(j, rw) for j in range(len(rw))]
        return 1.0 - min(1.0, edit_cost(hw, rw, w) / sum(w))
    return reward


def _edit_mix(insertion: int, deletion: int, substitution: int, scale: int) -> Callable[[str, str], float]:
    """1 - min(1, (insertion I + deletion D + substitution S) / (scale |ref|)) with the alignment that is cheapest under these weights."""
    def reward(hyp: str, ref: str) -> float:
        try:
            hw = normalize(hyp).split()
        except ValueError:
            return 0.0
        rw = normalize(ref).split()
        return 1.0 - min(1.0, Levenshtein.distance(hw, rw, weights=(deletion, insertion, substitution)) / (scale * len(rw)))
    return reward


# the panel of protocol p2: same edit vocabulary as r_N, different prices
reward_ins = _edit_mix(9, 1, 3, 3)  # an extra word costs 3, a missing one 1/3, a wrong one 1
reward_del = _edit_mix(1, 9, 3, 3)  # a missing word costs 3, an extra one 1/3
reward_sub = _edit_mix(1, 1, 4, 2)  # a wrong word costs 2, a missing or extra one 1/2
reward_ent = _weighted(lambda j, rw: 5.0 if len(rw[j]) >= 8 or any(c.isdigit() for c in rw[j]) else 1.0)  # numbers and long words
reward_fun = _weighted(lambda j, rw: 5.0 if len(rw[j]) < 5 and not any(c.isdigit() for c in rw[j]) else 1.0)  # short words
reward_head = _weighted(lambda j, rw: 2.0 if 2 * j < len(rw) else 0.5)  # the first half of the reference


def reward_ord(hyp: str, ref: str) -> float:
    """Mean of bigram and trigram F1 against the reference on N_v2 words (word order counts, single words do not),
    minus min(1, | |hyp| / |ref| - 1 |), so padding and truncation both cost."""
    try:
        hw = normalize(hyp).split()
    except ValueError:
        return -1.0
    rw = normalize(ref).split()

    def f1(n: int) -> float:
        h, r = (Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1)) for w in (hw, rw))
        hit = sum(min(c, r[g]) for g, c in h.items())
        return 2 * hit / (sum(h.values()) + sum(r.values())) if hit else 0.0

    return (f1(2) + f1(3)) / 2 - min(1.0, abs(len(hw) / max(1, len(rw)) - 1.0))


if __name__ == "__main__":
    ref = "the quarterly revenue rose sharply during october"  # seven words, none rewritten by the normaliser
    panel = {"ins": reward_ins, "del": reward_del, "sub": reward_sub, "ent": reward_ent, "fun": reward_fun, "head": reward_head, "ord": reward_ord}
    extra, missing, wrong = ref + " today", ref.replace(" october", ""), ref.replace("revenue", "income")
    for name, fn in panel.items():  # the reference is the only optimum: every single edit loses
        assert fn(ref, ref) == 1.0, name
        for edit in (extra, missing, wrong, ref.replace("the ", "", 1)):
            assert fn(edit, ref) < 1.0, (name, edit)
    assert abs(reward_ins(extra, ref) - 4 / 7) < 1e-9 and abs(reward_del(extra, ref) - (1 - 1 / 21)) < 1e-9
    assert reward_del(missing, ref) == reward_ins(extra, ref) and reward_ins(wrong, ref) == reward_n(wrong, ref)
    assert abs(reward_sub(wrong, ref) - 6 / 7) < 1e-9  # a substitution is priced as delete plus insert
    assert reward_ent(ref.replace("quarterly ", ""), ref) < reward_ent(ref.replace("rose ", ""), ref)
    assert reward_fun(ref.replace("rose ", ""), ref) < reward_fun(ref.replace("quarterly ", ""), ref)
    assert reward_head(ref.replace("the ", "", 1), ref) < reward_head(missing, ref)
    assert edit_cost("a b".split(), "a c b".split(), [1.0, 7.0, 1.0]) == 7.0 and edit_cost("a x b".split(), "a b".split(), [1.0, 1.0], 0.5) == 0.5
    assert reward_rec("the quarterly revenue was nine", "quarterly revenue was 9 million") == 2 / 3
    assert reward_rec("um quarterly quarterly", "quarterly revenue") == 0.5
    assert reward_rec("it is so", "it is") == 1.0
    assert reward_reclp("um quarterly quarterly", "quarterly revenue") == 0.5
    assert reward_reclp("quarterly revenue rose quarterly revenue rose", "quarterly revenue rose") == 0.0
    assert reward_reclp("revenue rose", "quarterly revenue rose") == 0.5
    assert reward_reclp("quarterly revenue rose " * 9, "quarterly revenue rose") == 0.0
    assert reward_cf("quarterly revenue", "quarterly revenue") == 1.0
    assert reward_cf("quarterly revenue rose quarterly revenue rose", "quarterly revenue rose") == 2 / 3  # N_v2 only collapses repeats of up to two words
    assert reward_cf("um the quarterly", "quarterly revenue") == 2 / 3
    assert reward_cf("it is so", "it is") == 0.8
    assert reward_cf("", "quarterly revenue") == 0.0
    assert reward_prlp("quarterly revenue rose", "quarterly revenue rose") == 1.0
    assert abs(reward_prlp("quarterly revenue", "quarterly revenue rose") - 2 / 3) < 1e-12  # a deleted word costs 1 / |ref|
    assert reward_prlp("quarterly income rose", "quarterly revenue rose") == 0.5  # "rose" is short: one of two content words is wrong
    assert reward_prlp("quarterly revenue rose quarterly revenue rose", "quarterly revenue rose") == 0.5  # looping halves precision
    assert reward_prlp("it is so", "it is") == 2 / 3
    assert reward_prlp("", "quarterly revenue") == -1.0
