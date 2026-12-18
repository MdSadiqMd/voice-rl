"""Within-class log-odds of probe pairs: delta = log pi(y_plus | x) - log pi(y_minus | x).

Teacher forced, one utterance per forward (no cross-clip padding), float32.
"""
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from voicerl.cache import EmbedCache, utterance_key


def group_by_utterance(probes: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for p in probes:
        groups[utterance_key(p["call_id"], p["start"], p["end"])].append(p)
    return groups


@torch.no_grad()
def measure_probes(engine, cache: EmbedCache, probes: list[dict], batch: int = 1) -> list[dict]:
    """delta for every probe. batch = 1 forwards one utterance at a time (no padding); a larger
    batch forwards utterances of similar length together, which differs only at rounding level."""
    groups = sorted(group_by_utterance(probes).items(), key=lambda kv: (cache.frames(kv[0]), kv[0]))
    rows = []
    for i in range(0, len(groups), batch):
        chunk = groups[i : i + batch]
        prefix = engine.prefix([cache.get(key) for key, _ in chunk])
        texts = [sorted({t for p in group for t in (p["y_plus"], p["y_minus"])}) for _, group in chunk]
        tokens, _ = engine.token_logprobs(prefix, [[engine.encode_text(t) for t in ts] for ts in texts])
        sums = tokens.cpu().double().sum(dim=-1)  # token sum in float64
        for c, (_, group) in enumerate(chunk):
            logp = dict(zip(texts[c], sums[c].tolist()))
            for p in group:
                lp_plus, lp_minus = logp[p["y_plus"]], logp[p["y_minus"]]
                rows.append({"probe_id": p["id"], "cls": p["class"], "delta": lp_plus - lp_minus,
                             "lp_plus": lp_plus, "lp_minus": lp_minus})
    order = {p["id"]: i for i, p in enumerate(probes)}
    rows.sort(key=lambda r: order[r["probe_id"]])
    return rows


def write_parquet(rows: list[dict], path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def read_parquet(path: str | Path) -> list[dict]:
    return pq.read_table(path).to_pylist()
