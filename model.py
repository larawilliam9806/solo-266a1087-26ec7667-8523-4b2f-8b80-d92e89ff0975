"""Fixed-weight autoregressive toy language model.

Weights are derived deterministically from a seed, so every process / run sees
the exact same network.  Nothing in this project trains a model.

Architecture (tiny, but genuinely autoregressive):

* token embedding  E  (vocab, d) + learned positional table  P  (max_ctx, d)
* one pre-LayerNorm block: causal multi-head self-attention (residual),
  then GELU feed-forward (residual)
* final LayerNorm + unembedding U  (vocab, d) producing logits

All maths is plain NumPy (float64).  Decoding is pure greedy and has a single
canonical definition (``greedy_next``) shared by the session scheduler and the
standalone reference decoder.
"""

from __future__ import annotations

import numpy as np

VOCAB = 64          # toy alphabet, token IDs 0..63
D_MODEL = 32
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
D_FF = 64
MAX_CTX = 96        # longest prompt + continuation we support
SEED = 20261202

BOS = VOCAB - 2     # 62
EOS = VOCAB - 1     # 63
SPECIAL_TOKENS = (BOS, EOS)   # never produced by greedy decoding


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class ToyLM:
    """A fixed-weight causal LM with an O(n^2) full-context forward pass."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        rng = np.random.default_rng(seed)

        def rand(*shape, scale):
            return rng.normal(0.0, scale, size=shape)

        self.params = {
            "E": rand(VOCAB, D_MODEL, scale=0.45),
            "P": rand(MAX_CTX, D_MODEL, scale=0.15),
            "Wq": rand(D_MODEL, D_MODEL, scale=0.22),
            "Wk": rand(D_MODEL, D_MODEL, scale=0.22),
            "Wv": rand(D_MODEL, D_MODEL, scale=0.22),
            "Wo": rand(D_MODEL, D_MODEL, scale=0.22),
            "W1": rand(D_MODEL, D_FF, scale=0.18),
            "b1": np.zeros(D_FF),
            "W2": rand(D_FF, D_MODEL, scale=0.18),
            "b2": np.zeros(D_MODEL),
            "G1": np.ones(D_MODEL),
            "B1": np.zeros(D_MODEL),
            "G2": np.ones(D_MODEL),
            "B2": np.zeros(D_MODEL),
            "Gf": np.ones(D_MODEL),
            "Bf": np.zeros(D_MODEL),
            "U": rand(D_MODEL, VOCAB, scale=0.22),
        }

    @staticmethod
    def _layer_norm(x, g, b, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xhat = (x - mu) / np.sqrt(var + eps)
        return xhat * g + b

    def forward_logits(self, ids: list[int]) -> np.ndarray:
        """Logits (T, VOCAB) for each position of a full context."""
        if not ids:
            raise ValueError("context must contain at least one token")
        if len(ids) > MAX_CTX:
            raise ValueError(f"context length {len(ids)} exceeds MAX_CTX={MAX_CTX}")
        T = len(ids)
        p = self.params
        x = p["E"][ids] + p["P"][:T]

        h1 = self._layer_norm(x, p["G1"], p["B1"])
        q, k, v = h1 @ p["Wq"], h1 @ p["Wk"], h1 @ p["Wv"]

        def heads(a):  # (T, H, Dh) -> (H, T, Dh)
            return a.reshape(T, N_HEADS, D_HEAD).transpose(1, 0, 2)

        qh, kh, vh = heads(q), heads(k), heads(v)
        scores = qh @ kh.transpose(0, 2, 1) / np.sqrt(D_HEAD)
        scores = scores + np.triu(np.full((T, T), -np.inf), k=1)[None, :, :]
        attn = _softmax(scores, axis=-1)
        ctx = (attn @ vh).transpose(1, 0, 2).reshape(T, D_MODEL)
        x = x + ctx @ p["Wo"]

        h2 = self._layer_norm(x, p["G2"], p["B2"])
        g = _gelu(h2 @ p["W1"] + p["b1"])
        x = x + g @ p["W2"] + p["b2"]

        return self._layer_norm(x, p["Gf"], p["Bf"]) @ p["U"]

    def next_token_logits(self, ids: list[int]) -> np.ndarray:
        return self.forward_logits(ids)[-1]

    def greedy_next(self, ids: list[int]) -> int:
        """Canonical greedy step: argmax over logits with specials banned.

        BOS/EOS are control tokens and are excluded from decoding, so the rule
        is deterministic and identical everywhere in the project.
        """
        logits = self.next_token_logits(ids).copy()
        logits[list(SPECIAL_TOKENS)] = -np.inf
        return int(np.argmax(logits))

    def generate_greedy(self, prompt: list[int], n_new: int) -> list[int]:
        """Standalone reference decoder: fresh context, one argmax per step."""
        ids = list(prompt)
        out: list[int] = []
        for _ in range(max(0, n_new)):
            if len(ids) >= MAX_CTX:
                break
            tok = self.greedy_next(ids)
            ids.append(tok)
            out.append(tok)
        return out


# Printable single-character labels for the 62 normal token IDs (BOS/EOS aside).
_CHARS = (
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)
assert len(_CHARS) == VOCAB - 2, len(_CHARS)
TOKEN_CHARS = {i: c for i, c in enumerate(_CHARS)}
TOKEN_CHARS[BOS] = "<BOS>"
TOKEN_CHARS[EOS] = "<EOS>"

MODEL = ToyLM()


if __name__ == "__main__":
    for prompt in ([5, 12, 33], [1], [0]):
        print(prompt, "->", MODEL.generate_greedy(prompt, 8))
