"""Reward-invisible behaviour in temperature-1 samples at saved checkpoints (protocol v5, B1).

For every held-out Earnings-21 utterance of the probe set: 16 rollouts with fixed uniforms, the
same at every checkpoint and run. Per utterance it stores summed counts over the rollouts.

Run: uv run python analysis/sampled_behaviour.py <run dir> [<run dir> ...]  -> <run>/sampled.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from voicerl import probes as probes_mod
from voicerl.cache import utterance_key
from voicerl.train import Config, Trainer, horizon, rollout_uniforms

ROLLOUTS, STEPS = 16, (50, 100)


def counts(text: str) -> list[int]:
    """[words, fillers (um/uh), immediate repeats, discourse markers (you know / i mean)]"""
    w = re.findall(r"[a-z']+", text.lower())
    pairs = list(zip(w, w[1:]))
    return [len(w), sum(x in ("um", "uh") for x in w), sum(a == b for a, b in pairs),
            sum(p in (("you", "know"), ("i", "mean")) for p in pairs)]


def measure(trainer, keys: list[str], refs: dict[str, str]) -> dict:
    out, batch = {}, trainer.cfg.sample_clips
    order = sorted(range(len(keys)), key=lambda i: trainer.probe_cache.frames(keys[i]))
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        with torch.no_grad():
            prefix = trainer.engine.prefix([trainer.probe_cache.get(keys[j]) for j in idx])
        u = np.stack([rollout_uniforms(-3, 0, j, ROLLOUTS) for j in idx])
        limits = np.array([horizon(trainer.engine, refs[keys[j]]) for j in idx])
        for j, rollouts in zip(idx, trainer.engine.sample(prefix, u, 1.0, limits)):
            out[keys[j]] = np.sum([counts(trainer.engine.decode(s)) for s in rollouts], axis=0).tolist()
        torch.mps.empty_cache()
    return out


def main(runs: list[str]):
    probes = probes_mod.load()
    refs = {utterance_key(p["call_id"], p["start"], p["end"]): (p["y_minus"] if p["class"] == "S5" else p["y_plus"]) for p in probes}
    keys = sorted(refs)
    trainer, theta0, base = None, None, None
    for run in map(Path, runs):
        if (run / "sampled.json").exists():
            continue
        raw = yaml.safe_load((run / "config.yaml").read_text())
        if trainer is None:
            trainer = Trainer(Config(**dict(raw, out="results/predictor/scratch_sampled", init_from="", fix="none")))
            theta0 = {n: p.detach().clone() for n, p in trainer.params.items()}
            base = measure(trainer, keys, refs)
        out = {"0": base}
        for s in STEPS:
            f = run / f"ckpt_{s}" / "trainable.safetensors"
            if not f.exists():
                continue
            weights = load_file(f)
            with torch.no_grad():
                for n, p in trainer.params.items():
                    p.copy_(weights[n] if n in weights else theta0[n])
            out[str(s)] = measure(trainer, keys, refs)
        (run / "sampled.json").write_text(json.dumps(out))
        tot = {s: np.sum(list(v.values()), axis=0) for s, v in out.items()}
        print(run, {s: np.round(1000 * t[1:] / t[0], 2).tolist() for s, t in tot.items()}, flush=True)


if __name__ == "__main__":
    assert counts("Um, you know, the the thing, I mean it") == [9, 1, 1, 2]
    main(sys.argv[1:])
