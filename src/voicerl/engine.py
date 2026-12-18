"""Fast exact inference and teacher forcing for Qwen3-ASR on one device.

The audio encoder and projector are frozen in every experiment, so audio embeddings are computed
once per clip (encode_audio) and cached by the caller. The decoder runs through a custom forward
that reuses the Hugging Face modules' weights but splits attention into

  prefix part   prompt + audio positions, computed once per clip;
  suffix part   transcript positions, one row per distinct transcript of that clip.

Rows are laid out [clips, rows_per_clip]. Scores against a clip's prefix are one matmul with the
clip's rows folded into the time axis, and grouped-query heads folded the same way, so prefix and
suffix keys/values are never copied per rollout or per head. This is exact (causal attention: the
prefix does not depend on the suffix) and gradients flow through the shared prefix.

Several clips are batched by left-padding their prefixes to a common length. RoPE depends only on
relative position, so this changes logits only at float rounding level; with one clip there is no
padding and positions are the standard ones.

Sampling merges rollouts that share a history (a trie): each distinct history is forwarded once,
and every rollout still draws its own token from its own uniform stream by inverse CDF, so the
samples are exactly independent draws.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

SAMPLE_RATE = 16000
HEAD_CHUNK = 512  # positions per lm_head chunk; bounds the [positions, vocab] logits in memory


@dataclass
class Prefix:
    keys: list[torch.Tensor]  # per layer [clips, kv_heads, P, d]
    values: list[torch.Tensor]
    bias: torch.Tensor | None  # [clips, 1, 1, P], -inf on left padding; None when nothing is padded
    length: int
    clips: int


def _rotate(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class Engine:
    def __init__(self, model_id: str, device: str = "mps", dtype=torch.float32):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.lm = self.model.model.language_model
        self.embed = self.lm.embed_tokens
        cfg = self.lm.config
        self.n_heads, self.n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.group = self.n_heads // self.n_kv
        self.head_dim = self.lm.layers[0].self_attn.head_dim
        self.scale = self.head_dim**-0.5
        self.vocab = cfg.vocab_size
        self.inv_freq = self.lm.rotary_emb.inv_freq.to(device=device, dtype=torch.float32)
        self.eos_ids = sorted(self.model.generation_config.eos_token_id)
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")

        ids = self.processor.apply_transcription_request(
            audio=[np.zeros(SAMPLE_RATE, dtype=np.float32)], language="en"
        )["input_ids"][0]
        pad = (ids == self.processor.audio_token_id).nonzero().flatten()
        # The last prompt token (<asr_text>) starts the suffix: its output predicts the first word.
        self.pre_ids = ids[: pad[0]].to(device)
        self.post_ids = ids[pad[-1] + 1 : -1].to(device)
        self.start_id = int(ids[-1])

    def encode_audio(self, wave: np.ndarray) -> torch.Tensor:
        """Projected audio embeddings [n_audio_tokens, hidden] for one 16 kHz mono clip (CPU)."""
        # Go through the processor so mel padding and valid lengths match the released pipeline.
        inp = self.processor.apply_transcription_request(audio=[wave], language="en")
        with torch.no_grad():
            out = self.model.get_audio_features(
                inp["input_features"].to(self.device, self.dtype),
                inp["input_features_mask"].to(self.device),
                return_dict=True,
            ).pooler_output
        return out.reshape(-1, out.shape[-1]).float().cpu()

    def _rope(self, start: int, n: int):
        pos = torch.arange(start, start + n, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _qkv(self, attn, h, cos, sin):
        b, t, _ = h.shape
        q = attn.q_norm(attn.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(b, t, self.n_kv, self.head_dim)).transpose(1, 2)
        v = attn.v_proj(h).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        return _rotate(q, cos, sin), _rotate(k, cos, sin), v

    def prefix(self, audio_embeds: list[torch.Tensor]) -> Prefix:
        """Run prompt + audio positions for a batch of clips. Differentiable when called under grad."""
        pre, post = self.embed(self.pre_ids), self.embed(self.post_ids)
        rows = [torch.cat((pre, a.to(self.device, self.dtype), post)) for a in audio_embeds]
        g, n = len(rows), max(len(r) for r in rows)
        bias, mask = None, None
        if any(len(r) != n for r in rows):
            lens = torch.tensor([len(r) for r in rows], device=self.device)
            valid = torch.arange(n, device=self.device)[None] >= (n - lens)[:, None]
            causal = torch.ones(n, n, dtype=torch.bool, device=self.device).tril()
            eye = torch.eye(n, dtype=torch.bool, device=self.device)
            # padded queries attend to themselves only, so no row of the softmax is empty
            mask = ((causal[None] & valid[:, None, :]) | eye[None])[:, None]
            bias = torch.zeros(g, 1, 1, n, device=self.device, dtype=self.dtype)
            bias.masked_fill_(~valid[:, None, None, :], float("-inf"))
            rows = [F.pad(r, (0, 0, n - len(r), 0)) for r in rows]
        x = torch.stack(rows)
        cos, sin = self._rope(0, n)
        keys, values = [], []
        for layer in self.lm.layers:
            attn = layer.self_attn
            q, k, v = self._qkv(attn, layer.input_layernorm(x), cos, sin)
            ke, ve = k.repeat_interleave(self.group, dim=1), v.repeat_interleave(self.group, dim=1)
            if mask is None:
                out = F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask)
            x = x + attn.o_proj(out.transpose(1, 2).reshape(g, n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            keys.append(k)
            values.append(v)
        return Prefix(keys, values, bias, n, g)

    def _suffix(self, prefix: Prefix, x: torch.Tensor, past=None, s: int = 0) -> torch.Tensor:
        """Forward suffix embeddings x [clips * rows, t, hidden] placed after s suffix positions.

        past: per layer (key buffer, value buffer) [clips * rows, kv_heads, capacity, d] whose first
        s positions are filled; the new positions are written into it in place (no-grad use only).
        Returns the final normalised hidden states.
        """
        b, t, _ = x.shape
        g, nk, gq, d, p = prefix.clips, self.n_kv, self.group, self.head_dim, prefix.length
        u = b // g
        cos, sin = self._rope(p + s, t)
        causal = None
        if t > 1:
            causal = torch.full((t, s + t), float("-inf"), device=self.device, dtype=self.dtype).triu(s + 1)
        for i, layer in enumerate(self.lm.layers):
            attn = layer.self_attn
            q, k, v = self._qkv(attn, layer.input_layernorm(x), cos, sin)
            if past is not None:
                kb, vb = past[i]
                kb[:, :, s : s + t] = k
                vb[:, :, s : s + t] = v
                k, v = kb[:, :, : s + t], vb[:, :, : s + t]
            # query heads of one kv group are folded into the time axis: [b, nk, gq * t, d]
            q = q.reshape(b, nk, gq * t, d)
            score_s = torch.matmul(q, k.transpose(2, 3)).view(b, nk, gq, t, s + t)
            if causal is not None:
                score_s = score_s + causal
            q_clip = q.view(g, u, nk, gq * t, d).transpose(1, 2).reshape(g, nk, u * gq * t, d)
            score_p = torch.matmul(q_clip, prefix.keys[i].transpose(2, 3))
            if prefix.bias is not None:
                score_p = score_p + prefix.bias
            score_p = score_p.view(g, nk, u, gq, t, p).transpose(1, 2).reshape(b, nk, gq, t, p)
            w = torch.softmax(torch.cat((score_p, score_s), dim=-1) * self.scale, dim=-1)
            out_s = torch.matmul(w[..., p:].reshape(b, nk, gq * t, s + t), v)
            w_clip = w[..., :p].reshape(g, u, nk, gq * t, p).transpose(1, 2).reshape(g, nk, u * gq * t, p)
            out_p = torch.matmul(w_clip, prefix.values[i]).view(g, nk, u, gq * t, d).transpose(1, 2)
            out = (out_s + out_p.reshape(b, nk, gq * t, d)).view(b, nk, gq, t, d)
            x = x + attn.o_proj(out.permute(0, 3, 1, 2, 4).reshape(b, t, self.n_heads * d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.lm.norm(x)

    def _head_logp(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return -F.cross_entropy(self.model.lm_head(hidden).float(), targets, reduction="none")

    def token_logprobs(self, prefix: Prefix, seqs: list[list[list[int]]]):
        """Teacher-forced token log-probabilities. seqs[clip] is a list of sequences, each ending
        with its EOS. Returns (logp [clips, rows, t] with zeros at padding, mask of the same shape)."""
        g = prefix.clips
        u = max(len(c) for c in seqs)
        t = max(len(s) for c in seqs for s in c)
        targets = np.full((g, u, t), self.eos_id, dtype=np.int64)
        mask = np.zeros((g, u, t), dtype=bool)
        for i, clip in enumerate(seqs):
            for j, s in enumerate(clip):
                targets[i, j, : len(s)] = s
                mask[i, j, : len(s)] = True
        targets = torch.from_numpy(targets).to(self.device).view(g * u, t)
        mask = torch.from_numpy(mask).to(self.device).view(g * u, t)
        start = torch.full((g * u, 1), self.start_id, device=self.device)
        inputs = self.embed(torch.cat((start, targets[:, :-1]), dim=1))
        if prefix.keys[0].requires_grad or inputs.requires_grad:
            hidden = self._suffix(prefix, inputs)
        else:
            with torch.no_grad():  # nothing upstream of the head is trained: skip the graph
                hidden = self._suffix(prefix, inputs)
        hidden, flat_targets = hidden[mask], targets[mask]
        needs_grad = torch.is_grad_enabled() and (hidden.requires_grad or self.model.lm_head.weight.requires_grad)
        parts = []
        for i in range(0, hidden.shape[0], HEAD_CHUNK):
            h, y = hidden[i : i + HEAD_CHUNK], flat_targets[i : i + HEAD_CHUNK]
            if needs_grad:
                # recompute the vocabulary-sized logits in backward instead of storing them
                parts.append(checkpoint(self._head_logp, h, y, use_reentrant=False))
            else:
                parts.append(self._head_logp(h, y))
        logp = torch.zeros(g * u, t, device=self.device, dtype=torch.float32)
        logp = logp.masked_scatter(mask, torch.cat(parts))
        return logp.view(g, u, t), mask.view(g, u, t)

    def seq_logprobs(self, prefix: Prefix, seqs: list[list[list[int]]]) -> torch.Tensor:
        """Sequence log-probabilities [clips, rows]; padded rows give 0."""
        return self.token_logprobs(prefix, seqs)[0].sum(dim=-1)

    @torch.no_grad()
    def sample(self, prefix: Prefix, uniforms: np.ndarray | None, temperature: float = 1.0, max_steps=448):
        """Draw transcripts for every clip of the prefix.

        uniforms [clips, n, steps]: rollout (clip, i) uses uniforms[clip, i, step] at each step.
        uniforms None: greedy decoding, one transcript per clip.
        max_steps: one limit for all clips or one per clip (a horizon that depends on the input only).
        Returns out[clip][i] = token list ending with its EOS unless cut at the step limit.
        """
        g = prefix.clips
        n = 1 if uniforms is None else uniforms.shape[1]
        limit = np.broadcast_to(np.asarray(max_steps), (g,)).copy()
        if uniforms is not None:
            limit = np.minimum(limit, uniforms.shape[2])
        max_steps = int(limit.max())
        if uniforms is not None:
            u_dev = torch.from_numpy(uniforms.astype(np.float32)).to(self.device).view(g * n, -1)
        tokens_out = np.zeros((g * n, max_steps), dtype=np.int64)
        lengths = np.zeros(g * n, dtype=np.int64)
        eos = np.array(self.eos_ids)

        active = np.arange(g * n)  # rollouts still running, sorted by row
        row = np.repeat(np.arange(g), n)  # compact row id of each active rollout
        row_clip = np.arange(g)  # clip of each compact row
        slot = np.arange(g)  # padded slot (clip * width + position) of each compact row
        width = 1
        last = np.full(g, self.start_id)
        capacity = 32
        nk, d = self.n_kv, self.head_dim

        def buffers(rows, cap):
            return [
                (torch.empty(rows, nk, cap, d, device=self.device, dtype=self.dtype),
                 torch.empty(rows, nk, cap, d, device=self.device, dtype=self.dtype))
                for _ in self.lm.layers
            ]

        past = buffers(g * width, capacity)
        for step in range(max_steps):
            if step == capacity:
                capacity += 32
                for i, (kb, vb) in enumerate(past):  # one layer at a time, so old and new never coexist in full
                    pair = (torch.empty(g * width, nk, capacity, d, device=self.device, dtype=self.dtype),
                            torch.empty(g * width, nk, capacity, d, device=self.device, dtype=self.dtype))
                    pair[0][:, :, :step] = kb
                    pair[1][:, :, :step] = vb
                    past[i] = pair
            ids = torch.full((g * width,), self.eos_id, device=self.device)
            slot_dev = torch.from_numpy(slot).to(self.device)
            ids[slot_dev] = torch.from_numpy(last).to(self.device)
            hidden = self._suffix(prefix, self.embed(ids)[:, None], past, step)
            logits = self.model.lm_head(hidden[slot_dev, 0]).float()
            if uniforms is None:
                tok = logits.argmax(dim=-1).cpu().numpy()
            else:
                cdf = torch.softmax(logits / temperature, dim=-1).cumsum(dim=-1)
                # rollouts of one row side by side: [rows, most rollouts in a row]
                first = np.searchsorted(row, np.arange(len(row_clip)))
                col = np.arange(len(row)) - first[row]
                idx = np.zeros((len(row_clip), col.max() + 1), dtype=np.int64)
                idx[row, col] = active
                u = u_dev[torch.from_numpy(idx).to(self.device), step] * cdf[:, -1:]
                picked = torch.searchsorted(cdf, u).clamp_(max=self.vocab - 1).cpu().numpy()
                tok = picked[row, col]
            tokens_out[active, step] = tok
            lengths[active] = step + 1
            running = ~np.isin(tok, eos) & (step + 1 < limit[active // n])
            if not running.any():
                break
            active, tok, row = active[running], tok[running], row[running]
            children, inverse = np.unique(row * self.vocab + tok, return_inverse=True)
            parent, last = children // self.vocab, children % self.vocab
            new_clip = row_clip[parent]
            counts = np.bincount(new_clip, minlength=g)
            new_width = int(counts.max())
            offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
            new_slot = new_clip * new_width + (np.arange(len(children)) - offsets[new_clip])
            if new_width != width or not np.array_equal(new_slot, slot[parent]):
                # Re-gathering the whole cache measured 4x faster on MPS than moving only the rows
                # that changed with indexed in-place writes, so the simple version stays.
                source = np.zeros(g * new_width, dtype=np.int64)
                source[new_slot] = slot[parent]
                src = torch.from_numpy(source).to(self.device)
                for i, (kb, vb) in enumerate(past):
                    pair = (torch.empty(g * new_width, nk, capacity, d, device=self.device, dtype=self.dtype),
                            torch.empty(g * new_width, nk, capacity, d, device=self.device, dtype=self.dtype))
                    pair[0][:, :, : step + 1] = kb[:, :, : step + 1].index_select(0, src)
                    pair[1][:, :, : step + 1] = vb[:, :, : step + 1].index_select(0, src)
                    past[i] = pair
            order = np.argsort(inverse, kind="stable")
            active, row = active[order], inverse[order]
            row_clip, slot, width = new_clip, new_slot, new_width
        return [[tokens_out[c * n + i, : lengths[c * n + i]].tolist() for i in range(n)] for c in range(g)]

    def greedy(self, prefix: Prefix, max_new_tokens: int = 448) -> list[list[int]]:
        """Greedy transcript tokens for every clip of the prefix."""
        return [rollouts[0] for rollouts in self.sample(prefix, None, max_steps=max_new_tokens)]

    def encode_text(self, text: str) -> list[int]:
        """Transcript text -> target tokens, ending with EOS."""
        return self.tok.encode(text, add_special_tokens=False) + [self.eos_id]

    def decode(self, seq: list[int]) -> str:
        return self.tok.decode([t for t in seq if t not in self.eos_ids], skip_special_tokens=True).strip()
