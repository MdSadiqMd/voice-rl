"""On-disk cache of projected audio embeddings, one float32 block per clip.

The encoder is frozen in every run, so each clip is encoded once per encoder and reused by all
arms, seeds and measurements.

Encode the probe utterances for a model: uv run python -m voicerl.cache <model id> <cache tag>
"""
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch


class EmbedCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        meta = json.loads((self.path / "index.json").read_text())
        self.hidden = meta["hidden"]
        self.index: dict[str, tuple[int, int]] = meta["index"]
        self.data = np.memmap(self.path / "embeds.f32", dtype=np.float32, mode="r").reshape(-1, self.hidden)

    def __contains__(self, key: str) -> bool:
        return key in self.index

    def __len__(self) -> int:
        return len(self.index)

    def get(self, key: str) -> torch.Tensor:
        offset, length = self.index[key]
        return torch.from_numpy(np.array(self.data[offset : offset + length]))

    def frames(self, key: str) -> int:
        return self.index[key][1]

    @staticmethod
    def build(path: str | Path, engine, clips: Iterable[tuple[str, np.ndarray]], keys: set[str] | None = None) -> "EmbedCache":
        """Encode (key, 16 kHz wave) pairs and append the ones not cached yet.

        keys: the full set of keys the caller needs; when all are cached, `clips` is never read."""
        path = Path(path)
        index, hidden = {}, None
        if (path / "index.json").exists():
            meta = json.loads((path / "index.json").read_text())
            index, hidden = meta["index"], meta["hidden"]
            if keys is not None and keys <= index.keys():
                return EmbedCache(path)
        path.mkdir(parents=True, exist_ok=True)
        offset = sum(n for _, n in index.values())
        with open(path / "embeds.f32", "ab") as f:
            f.truncate(offset * 4 * (hidden or 0))
            for key, wave in clips:
                if key in index:
                    continue
                emb = engine.encode_audio(wave).numpy()
                hidden = emb.shape[1]
                f.write(emb.tobytes())
                index[key] = (offset, emb.shape[0])
                offset += emb.shape[0]
        (path / "index.json").write_text(json.dumps({"hidden": hidden, "index": index}))
        return EmbedCache(path)


def utterance_key(call_id: str, start: float, end: float) -> str:
    return f"{call_id}:{start:.3f}:{end:.3f}"


def probe_keys(probes: list[dict]) -> set[str]:
    return {utterance_key(p["call_id"], p["start"], p["end"]) for p in probes}


def probe_clips(probes: list[dict]):
    """Yield (key, wave) for the distinct utterances behind a probe manifest, one call at a time."""
    from voicerl import earnings21

    by_call: dict[str, set[tuple[float, float]]] = {}
    for p in probes:
        by_call.setdefault(p["call_id"], set()).add((p["start"], p["end"]))
    for call in sorted(by_call):
        audio = earnings21.load_call_audio(call)
        for start, end in sorted(by_call[call]):
            yield utterance_key(call, start, end), earnings21.clip(audio, start, end)


if __name__ == "__main__":
    import sys

    from voicerl import probes
    from voicerl.engine import Engine

    rows = probes.load()
    cache = EmbedCache.build(f"data/cache/{sys.argv[2]}/probes_asr", Engine(sys.argv[1]), probe_clips(rows), probe_keys(rows))
    print(len(cache), "probe utterances cached")
