"""Chapter 2: a two-block Llama-style dense decoder on CPU.

Run: python3 llama_dense.py (requires NumPy).
B/T/D/F/NH/L: batch, sequence length, hidden width, FFN width, heads, blocks.
VOCAB is vocabulary size; dh is head width. Parameters use float64 and a fixed seed.
Checks cover the forward pass, one output-weight gradient, and causal visibility.
This example does not implement the backward pass through the decoder blocks.
"""

import numpy as np

rng = np.random.default_rng(7)
B, T, D, F, NH, L, VOCAB = 1, 4, 4, 8, 2, 2, 6
dh = D // NH
ids = np.array([[1, 3, 4, 5]])  # 小猫、趴在、窗边、EOS

def weight(n_in, n_out):
    return rng.normal(0.0, 0.2, size=(n_in, n_out))

E = weight(VOCAB, D)
Wout = weight(D, VOCAB)
blocks = [
    {
        "q": weight(D, D), "k": weight(D, D),
        "v": weight(D, D), "o": weight(D, D),
        "gate": weight(D, F), "up": weight(D, F),
        "down": weight(F, D),
        "norm1": np.ones(D), "norm2": np.ones(D),
    }
    for _ in range(L)
]
final_scale = np.ones(D)

def norm(x, scale):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True)
                       + 1e-6) * scale

def rope(x):
    # x: [B,NH,T,dh]，按相邻分量配对。
    steps = x.shape[-2]
    theta = 10000.0 ** (-np.arange(0, dh, 2) / dh)
    angle = np.arange(steps)[:, None] * theta[None, :]
    cs, sn = np.cos(angle), np.sin(angle)
    pairs = x.reshape(*x.shape[:-1], dh // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return np.stack((a * cs - b * sn, a * sn + b * cs),
                    axis=-1).reshape(x.shape)

def softmax(x):
    ex = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return ex / np.sum(ex, axis=-1, keepdims=True)

def forward(token_ids, trace=False):
    batch, steps = token_ids.shape
    x = E[token_ids]
    if trace:
        print("embedding shape:", x.shape)
    for layer, w in enumerate(blocks):
        u = norm(x, w["norm1"])
        def heads(name):
            return (u @ w[name]).reshape(
                batch, steps, NH, dh).transpose(0, 2, 1, 3)
        q, k, v = rope(heads("q")), rope(heads("k")), heads("v")
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(dh)
        future = np.triu(np.ones((steps, steps), dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
        context = (softmax(scores) @ v).transpose(0, 2, 1, 3)
        attn_out = context.reshape(batch, steps, D) @ w["o"]
        x = x + attn_out
        if trace and layer == 0:
            print("layer 0 Q/K/V:", q.shape)
            print("layer 0 attention output:", attn_out.shape)
        s = norm(x, w["norm2"])
        gate = s @ w["gate"]
        silu = gate / (1.0 + np.exp(-gate))
        ffn_out = (silu * (s @ w["up"])) @ w["down"]
        x = x + ffn_out
        if trace and layer == 0:
            print("layer 0 FFN output:", ffn_out.shape)
    hidden = norm(x, final_scale)
    return hidden @ Wout, hidden

def objective(logits):
    rows = logits[:, :-1, :].reshape(-1, VOCAB)
    targets = ids[:, 1:].reshape(-1)
    shifted = rows - rows.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(
        np.exp(shifted).sum(axis=-1, keepdims=True))
    return -log_probs[np.arange(len(targets)), targets].mean()

logits, hidden = forward(ids, trace=True)
targets = ids[:, 1:].reshape(-1)
rows = logits[:, :-1, :].reshape(-1, VOCAB)
g = softmax(rows)
g[np.arange(len(targets)), targets] -= 1.0
g /= len(targets)  # 只在这里按监督位置数归一化一次。
h = hidden[:, :-1, :].reshape(-1, D)
dW = h.T @ g

# 用中心差分核对 Wout[0,0] 的偏导；扰动后完整重跑前向。
original, delta = Wout[0, 0], 1e-5
Wout[0, 0] = original + delta
loss_plus = objective(forward(ids)[0])
Wout[0, 0] = original - delta
loss_minus = objective(forward(ids)[0])
Wout[0, 0] = original
numeric = (loss_plus - loss_minus) / (2 * delta)
assert np.isclose(dW[0, 0], numeric, atol=1e-8, rtol=1e-5)

# 只修改未来位置 2；此前两行的 logits 应保持一致。
changed = ids.copy()
changed[0, 2] = 2  # 把“窗边”换为“小狗”。
changed_logits = forward(changed)[0]
assert np.allclose(logits[:, :2], changed_logits[:, :2],
                   atol=1e-12, rtol=0)

print("logits shape:", logits.shape)
print("targets:", targets.tolist())
print("valid targets:", len(targets))
print("mean loss:", round(float(objective(logits)), 6))
print("output gradient check: passed")
print("causal visibility check: passed")
