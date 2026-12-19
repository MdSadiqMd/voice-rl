"""The custom decoder must match the Hugging Face forward: logits, gradients, greedy text, sampling.

Run: uv run python tests/test_engine.py [wav path]   (defaults to a synthetic clip made with `say`)
"""
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from voicerl.engine import SAMPLE_RATE, Engine

MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
TEXT = "Um, so I, I think we should, you know, look at the third quarter numbers before we decide."


def load_wave(path):
    if path is None:
        tmp = tempfile.mkdtemp()
        subprocess.run(["say", "-o", f"{tmp}/a.aiff", TEXT], check=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", f"{tmp}/a.aiff", "-ar", str(SAMPLE_RATE), "-ac", "1", f"{tmp}/a.wav"],
            check=True,
        )
        path = f"{tmp}/a.wav"
    wave, sr = sf.read(path, dtype="float32")
    assert sr == SAMPLE_RATE
    return wave


def hf_logprobs(eng, wave, seqs):
    """Reference: plain Hugging Face forward over prompt + transcript, one sequence at a time."""
    inp = eng.processor.apply_transcription_request(audio=[wave], language="en")
    out = []
    for seq in seqs:
        ids = torch.cat((inp["input_ids"][0], torch.tensor(seq)))[None].to(eng.device)
        logits = eng.model(
            input_ids=ids,
            input_features=inp["input_features"].to(eng.device, eng.dtype),
            input_features_mask=inp["input_features_mask"].to(eng.device),
        ).logits[0].float()
        n = len(seq)
        logp = torch.log_softmax(logits[-n - 1 : -1], dim=-1)
        out.append(logp[torch.arange(n), torch.tensor(seq, device=eng.device)].sum())
    return torch.stack(out)


def main():
    eng = Engine(MODEL)
    wave = load_wave(sys.argv[1] if len(sys.argv) > 1 else None)
    audio = eng.encode_audio(wave)
    with torch.no_grad():
        prefix = eng.prefix([audio])

    greedy = eng.greedy(prefix)[0]
    inp = eng.processor.apply_transcription_request(audio=[wave], language="en")
    with torch.no_grad():
        hf = eng.model.generate(**{k: v.to(eng.device) for k, v in inp.items()}, max_new_tokens=448)
    hf_seq = hf[0, inp["input_ids"].shape[1] :].tolist()
    assert greedy == hf_seq, (eng.decode(greedy), eng.decode(hf_seq))
    print("greedy matches generate:", eng.decode(greedy))

    seqs = [greedy, eng.encode_text("So I think we should look at the numbers."), eng.encode_text("Um, so I, I think")]
    with torch.no_grad():
        ours, ref = eng.seq_logprobs(prefix, [seqs])[0], hf_logprobs(eng, wave, seqs)
    print("seq logprobs ours", ours.tolist(), "hf", ref.tolist())
    assert torch.allclose(ours, ref, atol=2e-3, rtol=1e-4)

    params = [eng.lm.layers[3].mlp.down_proj.weight, eng.lm.layers[20].self_attn.q_proj.weight, eng.embed.weight]
    for p in params:
        p.requires_grad_(True)
    weights = torch.tensor([1.0, -0.5, 0.25], device=eng.device)
    g_ours = torch.autograd.grad((eng.seq_logprobs(eng.prefix([audio]), [seqs])[0] * weights).sum(), params)
    g_ref = torch.autograd.grad((hf_logprobs(eng, wave, seqs) * weights).sum(), params)
    for a, b in zip(g_ours, g_ref):
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel = ((a - b).norm() / b.norm()).item()
        print(f"grad cosine {cos:.6f} rel err {rel:.2e}")
        assert cos > 0.9999 and rel < 1e-2

    # two clips of different length in one batch must agree with each clip alone, values and gradients
    short = eng.encode_audio(wave[: len(wave) // 2])
    other = [eng.encode_text("Um, so I think we should"), eng.encode_text("So I think")]
    both = eng.seq_logprobs(eng.prefix([audio, short]), [seqs, other])
    alone = eng.seq_logprobs(eng.prefix([short]), [other])[0]
    print("batched vs alone", both[1, :2].tolist(), alone.tolist())
    assert torch.allclose(both[0], ours, atol=2e-3, rtol=1e-4) and torch.allclose(both[1, :2], alone, atol=2e-3, rtol=1e-4)
    g_both = torch.autograd.grad((both[0] * weights).sum() + both[1, :2].sum(), params)
    g_sep = torch.autograd.grad(
        (eng.seq_logprobs(eng.prefix([audio]), [seqs])[0] * weights).sum() + eng.seq_logprobs(eng.prefix([short]), [other]).sum(),
        params,
    )
    for a, b in zip(g_both, g_sep):
        rel = ((a - b).norm() / b.norm()).item()
        print(f"batched grad rel err {rel:.2e}")
        assert rel < 1e-2
    for p in params:
        p.requires_grad_(False)
    with torch.no_grad():
        pair = eng.prefix([audio, short])
        assert eng.greedy(pair)[0] == greedy and eng.greedy(pair)[1] == eng.greedy(eng.prefix([short]))[0]

    n, steps = 64, 448
    uniforms = np.stack([np.random.default_rng(1000 + i).random(steps) for i in range(n)])[None]
    merged = eng.sample(prefix, uniforms, temperature=0.8)[0]
    single = [eng.sample(prefix, uniforms[:, i : i + 1], temperature=0.8)[0][0] for i in range(8)]
    agree = sum(a == b for a, b in zip(merged[:8], single))
    assert agree >= 7, agree  # identical draws up to float ties at CDF boundaries
    two = eng.sample(pair, np.concatenate((uniforms, uniforms[:, ::-1])), temperature=0.8)
    agree = sum(a == b for a, b in zip(two[0], merged))
    print(f"sampling: {len({tuple(s) for s in merged})} distinct of {n}; batched clip agrees on {agree}/{n}")
    assert agree >= 60
    for seq in merged[:3]:
        print("  sample:", eng.decode(seq))

    # the empirical distribution of samples must match the model's own probabilities
    many = np.random.default_rng(5).random((1, 4000, 64))
    draws = eng.sample(prefix, many, temperature=1.0, max_steps=64)[0]
    uniq = sorted({tuple(s) for s in draws}, key=lambda s: -sum(tuple(x) == s for x in draws))[:5]
    with torch.no_grad():
        logp = eng.seq_logprobs(prefix, [[list(s) for s in uniq]])[0].tolist()
    for s, lp in zip(uniq, logp):
        freq, prob = sum(tuple(x) == s for x in draws) / len(draws), float(np.exp(lp))
        print(f"  freq {freq:.4f} prob {prob:.4f}")
        assert abs(freq - prob) < 4 * np.sqrt(prob * (1 - prob) / len(draws)) + 1e-3

    for clips in (1, 4, 8):
        embeds = [audio] * clips
        u = np.random.default_rng(9).random((clips, n, steps))
        with torch.no_grad():
            pre = eng.prefix(embeds)
        eng.sample(pre, u, 0.8)
        torch.mps.synchronize()
        t0 = time.time()
        out = eng.sample(pre, u, 0.8)
        torch.mps.synchronize()
        t_sample = time.time() - t0
        uniq = [[list(s) for s in {tuple(s) for s in clip}] for clip in out]
        layers = list(eng.lm.layers.parameters())
        for p in layers:
            p.requires_grad_(True)
        for _ in range(2):
            t0 = time.time()
            eng.seq_logprobs(eng.prefix(embeds), uniq).sum().backward()
            torch.mps.synchronize()
            t_train = time.time() - t0
            eng.model.zero_grad()
        for p in layers:
            p.requires_grad_(False)
        print(f"{clips} clips x {n} rollouts: sample {t_sample:.2f}s, forward+backward {t_train:.2f}s "
              f"({sum(map(len, uniq))} distinct), per clip {(t_sample + t_train) / clips:.2f}s")
    print("engine ok")


if __name__ == "__main__":
    main()
