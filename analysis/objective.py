"""The RL objective itself, on fixed clips: expected reward of temperature-1 rollouts at saved checkpoints.

Greedy WER can stay flat while policy gradient does its job, because it optimises the expected
reward of samples. This measures that directly: the same dev clips and the same uniforms at every
checkpoint, so differences between checkpoints are paired.

Run: uv run python analysis/objective.py [<clips>] <run dir> [<run dir> ...]
Writes <run>/objective.json (200 clips, the default) or <run>/objective_<clips>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from voicerl.rewards import reward_n
from voicerl.train import Config, Trainer, horizon, rollout_uniforms

CLIPS, ROLLOUTS = 200, 16


def measure(trainer, clips) -> dict:
    rewards, distinct = [], []
    batch = trainer.cfg.sample_clips
    for i in range(0, len(clips), batch):
        chunk = clips[i : i + batch]
        with torch.no_grad():
            prefix = trainer.engine.prefix([trainer.dev_cache.get(c["id"]) for c in chunk])
        u = np.stack([rollout_uniforms(-2, 0, i + j, ROLLOUTS) for j in range(len(chunk))])
        limits = np.array([horizon(trainer.engine, c["ref"]) for c in chunk])
        for c, rollouts in zip(chunk, trainer.engine.sample(prefix, u, 1.0, limits)):
            texts = [trainer.engine.decode(s) for s in rollouts]
            rewards.append(float(np.mean([reward_n(t, c["ref"]) for t in texts])))
            distinct.append(len(set(map(tuple, rollouts))))
        torch.mps.empty_cache()
    return {"reward": rewards, "distinct": distinct}


def main(runs: list[str]):
    n_clips = int(runs.pop(0)) if runs[0].isdigit() else CLIPS
    name = "objective.json" if n_clips == CLIPS else f"objective_{n_clips}.json"
    trainer, theta0, clips, base = None, None, None, None
    for run in map(Path, runs):
        if (run / name).exists():
            continue
        raw = yaml.safe_load((run / "config.yaml").read_text())
        if trainer is None:  # all runs passed in one call must share a pool
            trainer = Trainer(Config(**dict(raw, out=f"results/predictor/scratch_objective_{raw.get('pool_tag', 'v1')}", init_from="", fix="none")))
            theta0 = {n: p.detach().clone() for n, p in trainer.params.items()}
            clips = trainer.dev[:: max(1, len(trainer.dev) // n_clips)][:n_clips]
            base = measure(trainer, clips)
        out = {"0": base}
        for d in sorted(run.glob("ckpt_*"), key=lambda d: int(d.name.split("_")[1])):
            if not (d / "trainable.safetensors").exists():
                continue
            weights = load_file(d / "trainable.safetensors")
            with torch.no_grad():
                for n, p in trainer.params.items():
                    p.copy_(weights[n] if n in weights else theta0[n])
            out[d.name.split("_")[1]] = measure(trainer, clips)
        (run / name).write_text(json.dumps(out))
        print(run, {k: (round(float(np.mean(v["reward"])), 4), round(float(np.mean(v["distinct"])), 1)) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
