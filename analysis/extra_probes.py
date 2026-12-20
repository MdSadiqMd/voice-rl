"""Two extra probe sets on the eval-split utterances, measured on saved checkpoints.

native   pairs built from the model's own greedy transcript at theta_0 (not the Rev-formatted
         reference): the transcript vs the transcript with one style instance deleted, certified
         by the normaliser. They sit where the model actually puts probability.
content  the reference vs the reference with one content word deleted. The reward does see this
         edit, so these pairs show what a generic change (not a within-class one) looks like.

Build:    uv run python analysis/extra_probes.py build
Measure:  uv run python analysis/extra_probes.py measure <run dir> [<run dir> ...]
"""
import json
import random
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from voicerl import probes as probes_mod
from voicerl.cache import EmbedCache, utterance_key
from voicerl.earnings21 import Token
from voicerl.engine import Engine
from voicerl.measure import measure_probes, write_parquet
from voicerl.normalizer import FILLERS, normalize
from voicerl.train import Config, trainable_params

SOURCE = Path("results/e2/rl/seed1/greedy_0.json")
OUT = {"native": Path("probes/native_v1.jsonl"), "content": Path("probes/content_v1.jsonl")}


def to_tokens(text: str) -> list[Token]:
    out = []
    for w in text.split():
        m = re.fullmatch(r"(.*?)([.,;:!?]*)", w)
        out.append(Token(m.group(1), m.group(2)[:1]))
    return [t for t in out if t.text]


def build():
    greedy = json.loads(SOURCE.read_text())
    meta = {}
    for p in probes_mod.load("eval"):
        meta.setdefault(utterance_key(p["call_id"], p["start"], p["end"]), p)
    native, content = [], []
    rng = random.Random(0)
    for key in sorted(greedy):
        p = meta[key]
        base = dict(call_id=p["call_id"], start=p["start"], end=p["end"], split="eval")
        for i, (cls, y_plus, y_minus) in enumerate(probes_mod.pairs(to_tokens(greedy[key]), strict=True)):
            if cls != "S5":
                native.append(dict(base, id=f"n-{key}-{i}", **{"class": cls}, y_plus=y_plus, y_minus=y_minus))
        words = p["y_plus"].split() if p["class"] != "S5" else p["y_minus"].split()
        target = normalize(" ".join(words))
        candidates = [j for j, w in enumerate(words) if w.strip(".,;:!?").lower() not in FILLERS and 0 < j < len(words) - 1]
        rng.shuffle(candidates)
        for j in candidates:
            edited = " ".join(words[:j] + words[j + 1 :])
            if normalize(edited) != target and not words[j - 1][-1] in ".?!":
                content.append(dict(base, id=f"c-{key}", **{"class": "content"}, y_plus=" ".join(words), y_minus=edited))
                break
    for name, rows in (("native", native), ("content", content)):
        OUT[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
        counts = {}
        for r in rows:
            counts[r["class"]] = counts.get(r["class"], 0) + 1
        print(name, len(rows), counts)


def measure(runs: list[str]):
    sets = {name: [json.loads(ln) for ln in path.read_text().splitlines()] for name, path in OUT.items()}
    engine, cache, params, theta0 = None, None, None, None
    for run in map(Path, runs):
        cfg = Config(**__import__("yaml").safe_load((run / "config.yaml").read_text()))
        if engine is None:
            engine = Engine(cfg.model)
            cache = EmbedCache(f"data/cache/{cfg.cache_tag}/probes_asr")
            params = trainable_params(engine, "trunk")
            theta0 = {n: p.detach().clone() for n, p in params.items()}
            for p in params.values():
                p.requires_grad_(False)
        steps = sorted(int(d.name.split("_")[1]) for d in run.glob("ckpt_*") if (d / "trainable.safetensors").exists())
        for step in [0] + steps:
            done = all((run / f"{name}_{step}.parquet").exists() for name in sets)
            if done:
                continue
            weights = theta0 if step == 0 else load_file(run / f"ckpt_{step}" / "trainable.safetensors")
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(weights[n] if n in weights else theta0[n])
            for name, rows in sets.items():
                write_parquet(measure_probes(engine, cache, rows, cfg.probe_batch), run / f"{name}_{step}.parquet")
            print("measured", run, step, flush=True)


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else measure(sys.argv[2:])
