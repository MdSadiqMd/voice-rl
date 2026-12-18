"""Training pool and held-out content set from AMI IHM (verbatim) and VoxPopuli English (edited).

Build manifests: uv run python -m voicerl.pool manifest
Encode audio for a model: uv run python -m voicerl.pool encode <model id> <cache tag>
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

from voicerl.engine import SAMPLE_RATE
from voicerl.normalizer import normalize

SEED = 0
MIN_DUR, MAX_DUR, MIN_WORDS = 1.0, 30.0, 3
SOURCES = {
    "ami": {"train": "data/ami/ihm/train", "dev": "data/ami/ihm/validation", "text": ["text"]},
    "vox": {"train": "data/voxpopuli/en/train", "dev": "data/voxpopuli/en/validation", "text": ["raw_text", "normalized_text"]},
}
SIZES = {"train": 10_000, "dev": 500}
OUT = Path("data/pools")


def _decode(blob: bytes) -> np.ndarray:
    wave, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    return wave if sr == SAMPLE_RATE else soxr.resample(wave, sr, SAMPLE_RATE).astype(np.float32)


def _candidates(source: str, split: str):
    """Every clip of a source split whose duration and reference pass the filters."""
    spec = SOURCES[source]
    for path in sorted(Path(spec[split]).glob("*.parquet")):
        f = pq.ParquetFile(path)
        row = 0
        for rg in range(f.metadata.num_row_groups):
            table = f.read_row_group(rg)
            texts = next(table[c].to_pylist() for c in spec["text"] if c in table.column_names)
            fallback = table[spec["text"][-1]].to_pylist()
            audio = table["audio"].to_pylist()
            for i in range(table.num_rows):
                text = texts[i] or fallback[i]
                info = sf.info(io.BytesIO(audio[i]["bytes"]))
                if text and MIN_DUR <= info.duration <= MAX_DUR and len(normalize(text).split()) >= MIN_WORDS:
                    yield {"id": f"{source}:{split}:{path.name}:{row + i}", "source": source, "file": str(path),
                           "row": row + i, "duration": round(info.duration, 3), "ref": text}
            row += table.num_rows


def manifest():
    OUT.mkdir(parents=True, exist_ok=True)
    for split, size in SIZES.items():
        rows = []
        for source in SOURCES:
            cands = list(_candidates(source, split))
            pick = np.random.default_rng(SEED).choice(len(cands), size=min(size, len(cands)), replace=False)
            rows += [cands[i] for i in sorted(pick)]
            print(split, source, len(cands), "candidates ->", min(size, len(cands)), flush=True)
        (OUT / f"{split}_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def load(split: str, tag: str = "v1") -> list[dict]:
    return [json.loads(ln) for ln in (OUT / f"{split}_{tag}.jsonl").read_text().splitlines()]


def waves(rows: list[dict]):
    """Yield (id, wave) reading each parquet row group once."""
    by_file: dict[str, dict[int, str]] = {}
    for r in rows:
        by_file.setdefault(r["file"], {})[r["row"]] = r["id"]
    for path, wanted in by_file.items():
        f = pq.ParquetFile(path)
        row = 0
        for rg in range(f.metadata.num_row_groups):
            n = f.metadata.row_group(rg).num_rows
            hit = [i for i in range(row, row + n) if i in wanted]
            if hit:
                audio = f.read_row_group(rg, columns=["audio"])["audio"].to_pylist()
                for i in hit:
                    yield wanted[i], _decode(audio[i - row]["bytes"])
            row += n


def encode(model_id: str, tag: str):
    from voicerl.cache import EmbedCache
    from voicerl.engine import Engine

    engine = Engine(model_id)
    for split in SIZES:
        cache = EmbedCache.build(f"data/cache/{tag}/pool_{split}_v1", engine, waves(load(split)))
        print(split, len(cache), "clips encoded", flush=True)


NOISY = {"train": 2_000, "dev": 250}  # clips per source
SNR_DB = (0.0, 5.0)
BABBLE_VOICES = 3


def noisy(model_id: str, tag: str):
    """A harder version of part of the pool: each clip mixed with babble (three other pool clips)
    at 0-5 dB SNR. References are unchanged, so the reward is the same; only the audio is harder,
    which gives the base model errors that sampling varies and RL can learn to avoid."""
    from voicerl.cache import EmbedCache
    from voicerl.engine import Engine

    engine = Engine(model_id)
    for split, per_source in NOISY.items():
        rows = load(split)
        pick = []
        for source in SOURCES:
            cands = [r for r in rows if r["source"] == source]
            idx = np.random.default_rng(SEED + 1).choice(len(cands), size=per_source, replace=False)
            pick += [cands[i] for i in sorted(idx)]
        audio = dict(waves(pick))
        ids = [r["id"] for r in pick]

        def mixed():
            for r in pick:
                rng = np.random.default_rng(abs(hash_id(r["id"])))
                clean = audio[r["id"]]
                babble = np.zeros_like(clean)
                for other in rng.choice(len(ids), size=BABBLE_VOICES, replace=False):
                    voice = audio[ids[other]]
                    start = rng.integers(0, len(voice))
                    babble += np.resize(np.roll(voice, -start), len(clean))
                snr = rng.uniform(*SNR_DB)
                gain = np.sqrt((clean**2).mean() / ((babble**2).mean() + 1e-12) / 10 ** (snr / 10))
                yield r["id"], (clean + gain * babble).astype(np.float32)

        cache = EmbedCache.build(f"data/cache/{tag}/pool_{split}_noisy_v1", engine, mixed())
        (OUT / f"{split}_noisy_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
        print(split, len(cache), "noisy clips encoded", flush=True)


def hash_id(text: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        manifest()
    elif sys.argv[1] == "noisy":
        noisy(sys.argv[2], sys.argv[3])
    else:
        encode(sys.argv[2], sys.argv[3])
