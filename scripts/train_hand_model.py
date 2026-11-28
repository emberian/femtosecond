"""Quantisation-aware training of a hand-model shape on tokenised stories.

Float arithmetic here only fits the latent weights. The checkpoint it writes
holds embedding digits, bias hundredths and ternary signs, and every reported
number comes from the integer executor (`train_hand_model compare`).

    uv run --with torch --with numpy scripts/train_hand_model.py \
        --train train.u16 --valid valid.u16 --out model.json --seconds 7200
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

V, GROUP, EMB_SCALE = 512, 8, 20.0
THRESHOLDS = [400, 4000, 40000, 400000, 4000000, 40000000]
LAGS = [[1, 2, 3, 4], [1, 2, 4, 8], [1, 3, 6, 12], [2, 5, 10, 20], [1, 4, 16, 32], [1, 2, 8, 48]]

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--valid", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dim", type=int, default=256)
ap.add_argument("--a", type=int, default=16)
ap.add_argument("--f", type=int, default=256)
ap.add_argument("--shifted", type=int, default=24)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--length", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.004)
ap.add_argument("--lexical-rate", type=float, default=2.5, help="embedding and bias rate, as a multiple")
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--seconds", type=float, default=7200)
ap.add_argument("--in-density", type=float, default=0.1)
ap.add_argument("--out-density", type=float, default=0.1)
ap.add_argument("--lam", type=float, default=0.05)
ap.add_argument("--probe", type=int, default=200, help="held-out stories from the END of the file")
ap.add_argument("--every", type=int, default=500)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--seed", type=int, default=742399)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
D, A, FF, S = args.dim, args.a, args.f, args.shifted
lags = LAGS[: args.layers]
shape = {
    "dim": D,
    "a": A,
    "f": FF,
    "shifted": S,
    "layers": [[{"lag": lag, "penalty": 0} for lag in taps] for taps in lags],
}


def rnd(x, hard):
    """Round half away from zero, with a straight-through derivative."""
    if not hard:
        return x
    return x + (torch.sign(x) * torch.floor(x.abs() + 0.5) - x).detach()


def signs(w):
    """A latent beyond one half is a sign, anything nearer zero is a skip."""
    return torch.sign(w) * (w.abs() > 0.5)


def ternary(w):
    return w + (signs(w) - w).detach()


def delayed(x, lag, alive):
    """x at `lag` positions earlier, zero where the story had not yet started."""
    return F.pad(x, (0, 0, lag, 0))[:, : x.shape[1]] * alive


def forward(params, ids, hard):
    e, bias, ws = params
    digits = e * EMB_SCALE
    digits = digits + (digits.round().clamp(-99, 99) - digits).detach()
    cents = bias * 100
    cents = cents + (cents.round() - cents).detach()
    x = digits[ids]
    b, t = ids.shape
    # Positions since the story began; a window that opens inside a story starts empty.
    index = torch.arange(t).expand(b, t)
    since = index - torch.cummax(torch.where(ids == 1, index, 0), 1).values
    for l, taps in enumerate(lags):
        alive = [(since >= lag).unsqueeze(-1).float() for lag in taps]
        parts = [delayed(x[..., h * S : (h + 1) * S], lag, alive[h]) for h, lag in enumerate(taps)]
        routed = torch.cat(parts + [x[..., len(taps) * S :]], -1)
        p = rnd(routed @ ternary(ws[2 * l]).T * 0.1, hard).clamp(-99, 99)
        mix = []
        for h, lag in enumerate(taps):
            q, k, v = p[..., 3 * A * h : 3 * A * h + 3 * A].split(A, -1)
            pk, pv = delayed(k, lag, alive[h]), delayed(v, lag, alive[h])
            c = (50 + rnd(((q * (pk - k)).sum(-1, keepdim=True)) / 100, hard)).clamp(1, 99)
            both = rnd((c * pv + (100 - c) * v) / 100, hard)
            mix.append(torch.where(alive[h] > 0, both, v))
        one, three = p[..., 3 * A * len(taps) :].split(FF, -1)
        mix.append(rnd((24 + one).clamp(0, 99) * three / 10, hard).clamp(-99, 99))
        res = x + rnd(torch.cat(mix, -1) @ ternary(ws[2 * l + 1]).T / 10, hard)
        grouped = res.view(b, t, D // GROUP, GROUP)
        total = grouped.abs().sum(-1, keepdim=True)
        if hard:
            places = sum((total > th).float() for th in THRESHOLDS)
            scale = (10.0**places).detach()
            y = grouped / scale
            y = y + (torch.trunc(y) - y).detach()
        else:
            gain = torch.ones_like(total)
            for th in THRESHOLDS:
                u = ((total - 0.98 * th) / (0.04 * th)).clamp(0, 1)
                gain = gain * (1 - 0.9 * u * u * (3 - 2 * u))
            y = grouped * gain
        x = y.reshape(b, t, D).clamp(-99, 99)
    return (x @ ternary(ws[-1]).T + cents) / 100


def loss_of(params, chunk, hard):
    ids, target = chunk[:, :-1], chunk[:, 1:]
    logits = forward(params, ids, hard)
    keep = ids != 2  # nothing follows EOS inside a story
    return F.cross_entropy(logits[keep], target[keep])


def load(path):
    return torch.from_numpy(np.fromfile(path, dtype="<u2").astype(np.int64))


train, valid = load(args.train), load(args.valid)
starts = torch.nonzero(valid == 1).flatten().tolist()[-args.probe :] + [len(valid)]
probe = torch.full((args.probe, 514), 2, dtype=torch.int64)
for i in range(args.probe):
    doc = valid[starts[i] : starts[i + 1]][:514]
    probe[i, : len(doc)] = doc


def lexical():
    """Embeddings and classifier from a low-rank fit of training bigram log odds."""
    pair = torch.zeros(V * V, dtype=torch.float64)
    pair.index_add_(0, train[:-1] * V + train[1:], torch.ones(len(train) - 1, dtype=torch.float64))
    pair = pair.view(V, V)
    pair[2, :] = 0
    uni = (pair.sum(0) + 0.1) / (pair.sum() + 0.1 * V)
    previous = pair.sum(1)
    mass = uni**0.4
    # Log ratio of the bigram, mixed with a share `lam` of the unigram, to the unigram.
    m = torch.log((pair / previous.clamp_min(1).unsqueeze(1) / uni + args.lam) / (1 + args.lam))
    m = m - (m * mass).sum(1, keepdim=True) / mass.sum()
    scaled = m * mass.sqrt() * (1 + previous).pow(0.2).unsqueeze(1)
    basis = torch.linalg.svd(scaled).Vh[:D]
    head = (basis / basis.abs().mean(1, keepdim=True) * 0.75).clamp(-1.5, 1.5).T.contiguous()
    q = signs(head)
    gram = q.T @ (q * mass.unsqueeze(1)) + 0.15 * torch.eye(D, dtype=torch.float64)
    e = torch.linalg.solve(gram, (m @ (q * mass.unsqueeze(1))).T).T
    return (e * 100 / EMB_SCALE).clamp(-4, 4).float(), uni.log().float(), head.float()


def sparse(rows, cols, density):
    """Latents that quantise to signs at the given density and to zero elsewhere."""
    w = (torch.rand(rows, cols) - 0.5) * 0.6
    hit = torch.rand(rows, cols) < density
    return torch.where(hit, torch.sign(torch.rand(rows, cols) - 0.5), w)


e, bias, head = lexical()
ws = []
for taps in lags:
    # Value and second gate-arm rows start at zero signs, so every layer starts by
    # adding nothing to the residual and the lexical fit reaches the classifier intact.
    blocks = [sparse(A, D, d) for _ in taps for d in (args.in_density, args.in_density, 0)]
    blocks += [sparse(FF, D, args.in_density), sparse(FF, D, 0)]
    ws.append(torch.cat(blocks))
    ws.append(sparse(D, A * len(taps) + FF, args.out_density))
ws.append(head)
params = [e.requires_grad_(), bias.requires_grad_(), [w.requires_grad_() for w in ws]]
flat = [params[0], params[1], *params[2]]
print(f"{sum(p.numel() for p in flat)} parameters, {len(train)} training tokens", flush=True)
optim = torch.optim.Adam(
    [{"params": [e, bias], "lr": args.lr * args.lexical_rate}, {"params": ws, "lr": args.lr}],
    betas=(0.9, 0.999),
    eps=1e-8,
)


def export(path):
    with torch.no_grad():
        signs = []
        for w in ws:
            q = signs(w).flatten().to(torch.int64) + 1
            signs.append(bytes(b"-0+"[i] for i in q.tolist()).decode())
        model = {
            "version": 1,
            "embeddings": (e * EMB_SCALE).round().clamp(-99, 99).flatten().to(torch.int64).tolist(),
            "bias": (bias * 100).round().clamp(-32767, 32767).to(torch.int64).tolist(),
            "matrices": signs,
        }
    with open(path, "w") as out:
        json.dump({"shape": shape, "model": model}, out, separators=(",", ":"))


def held(hard):
    with torch.no_grad():
        return sum(loss_of(params, probe[i : i + 50], hard).item() for i in range(0, args.probe, 50)) / math.ceil(args.probe / 50)


start, step, seen = time.time(), 0, 0
print(f"probe after lexical start: twin {held(False):.4f} hard {held(True):.4f}", flush=True)
while True:
    step += 1
    progress = (time.time() - start) / args.seconds
    if progress >= 1:
        break
    rate = args.lr * min(1, step / args.warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
    optim.param_groups[0]["lr"] = rate * args.lexical_rate
    optim.param_groups[1]["lr"] = rate
    at = torch.from_numpy(rng.integers(0, len(train) - args.length - 1, args.batch))
    chunk = train[at.unsqueeze(1) + torch.arange(args.length + 1)]
    loss = loss_of(params, chunk, step % 2 == 0)
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()
    with torch.no_grad():
        for w in ws:
            w.clamp_(-1.5, 1.5)  # a sign stays within reach of the skip threshold
    seen += args.batch * args.length
    if step % 50 == 0:
        print(f"step {step} {'hard' if step % 2 == 0 else 'twin'} batch NLL {loss.item():.4f} rate {rate:.5f} elapsed {time.time() - start:.0f}s tokens {seen}", flush=True)
    if step % args.every == 0:
        print(f"step {step} probe: twin {held(False):.4f} hard {held(True):.4f}", flush=True)
        export(args.out)
export(args.out)
print(f"done: {step - 1} steps, {seen} token presentations, {time.time() - start:.0f}s; probe twin {held(False):.4f} hard {held(True):.4f}", flush=True)
