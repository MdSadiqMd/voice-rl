"""Sketches of the gradients of native and content probe pairs at theta_0, so the reward kernel
and the reward-free sharpening kernel can be evaluated on them (dot with the saved direction
sketches in results/predictor/pg).

Run: uv run python analysis/extra_sketch.py configs/e2/rl_s1.yaml
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl.cache import EmbedCache
from voicerl.engine import Engine
from voicerl.measure import group_by_utterance
from voicerl.predictor import Sketch
from voicerl.train import Config, trainable_params

OUT = Path("results/predictor/pg")


def main(config_path: str):
    cfg = Config.load(config_path)
    engine = Engine(cfg.model)
    plist = list(trainable_params(engine, cfg.trainable, cfg.layers).values())
    sketch = Sketch(plist)  # same seed as the predictor, so these live in the same sketch space
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/probes_asr")
    for name in ("content", "native"):
        rows = [json.loads(ln) for ln in Path(f"probes/{name}_v1.jsonl").read_text().splitlines()]
        ids, out = [], []
        for key, group in group_by_utterance(rows).items():
            audio = cache.get(key)
            for p in group:
                lp = engine.seq_logprobs(engine.prefix([audio]), [[engine.encode_text(p["y_plus"]), engine.encode_text(p["y_minus"])]])[0]
                grads = torch.autograd.grad(lp[0] - lp[1], plist)
                out.append(sketch(grads))
                ids.append(p["id"])
                del grads, lp
            torch.mps.empty_cache()
        np.save(OUT / f"sketch_{name}.npy", np.stack(out))
        (OUT / f"sketch_{name}_ids.json").write_text(json.dumps(ids))
        print(name, len(ids), "pairs sketched", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
