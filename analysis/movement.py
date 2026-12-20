"""Robust movement (trimmed per-token KL from the start model, on fixed dev rollouts) of saved checkpoints.

Run: uv run python analysis/movement.py <run dir> [<run dir> ...]   -> writes <run>/movement.json
"""
import json
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from voicerl.train import Config, Trainer


def main(runs: list[str]):
    trainer, theta0 = None, None
    for run in map(Path, runs):
        if (run / "movement.json").exists():
            continue
        cfg = Config(**yaml.safe_load((run / "config.yaml").read_text()))
        if trainer is None:
            scratch = dict(yaml.safe_load((run / "config.yaml").read_text()), out="results/predictor/scratch_movement",
                           init_from="results/e2/rl/seed1", fix="none")
            trainer = Trainer(Config(**scratch))
            theta0 = {n: p.detach().clone() for n, p in trainer.params.items()}
        # movement() builds its reference rollouts if none exist in trainer.out; they must be the run's
        # own theta_0 rollouts, never ones sampled from a checkpoint
        assert (run / "movement_ref.json").exists(), run
        trainer.out = run
        out = {}
        for d in sorted(run.glob("ckpt_*"), key=lambda d: int(d.name.split("_")[1])):
            if not (d / "trainable.safetensors").exists():
                continue
            weights = load_file(d / "trainable.safetensors")
            with torch.no_grad():
                for n, p in trainer.params.items():
                    p.copy_(weights[n] if n in weights else theta0[n])
            plain = trainer.movement()
            out[d.name.split("_")[1]] = {"movement": plain, "movement_robust": trainer.movement_robust}
        (run / "movement.json").write_text(json.dumps(out, indent=1))
        print(run, {k: round(v["movement_robust"], 4) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
