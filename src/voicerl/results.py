"""Read run directories written by voicerl.train (layout: <exp>/<arm>/seed<k>/...)."""
import json
from pathlib import Path

import numpy as np

from voicerl.measure import read_parquet


def seed_dirs(exp: str | Path, arm: str) -> list[Path]:
    return sorted(p for p in (Path(exp) / arm).glob("seed*") if (p / "probes_0.parquet").exists())


def deltas(run: Path, step: int) -> dict[str, float]:
    return {r["probe_id"]: r["delta"] for r in read_parquet(run / f"probes_{step}.parquet")}


def drift(run: Path, step: int, ids: list[str]) -> np.ndarray:
    """Observed within-class drift D_obs = delta_step - delta_0 for the given probes."""
    d0, d1 = deltas(run, 0), deltas(run, step)
    return np.array([d1[i] - d0[i] for i in ids])


def seed_drifts(exp: str | Path, arm: str, step: int, ids: list[str]) -> np.ndarray:
    """[seeds, probes] drift matrix of an arm."""
    return np.stack([drift(run, step, ids) for run in seed_dirs(exp, arm)])


def score(run: Path, step: int, key: str = "score_n") -> float:
    return json.loads((run / f"eval_{step}.json").read_text())[key]


def gain(exp: str | Path, arm: str, step: int, key: str = "score_n") -> float:
    """Seed-mean held-out content gain of an arm at a checkpoint."""
    return float(np.mean([score(r, step, key) - score(r, 0, key) for r in seed_dirs(exp, arm)]))


def train_log(run: Path) -> list[dict]:
    rows = [json.loads(ln) for ln in (run / "train_log.jsonl").read_text().splitlines()]
    return [r for r in rows if "update" in r and "event" not in r]
