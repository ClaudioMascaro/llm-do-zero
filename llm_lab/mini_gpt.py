"""CPU-only smoke experiment. Run as python -m llm_lab.mini_gpt."""
import argparse
from collections import Counter
import hashlib
import json
import math
import platform
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from llm_lab.transformer import TinyGPT


# Independently authored documents; the split is fixed BEFORE window creation.
TRAIN = [
    "A feira abre na praça. Lia leva a cesta de casa. O feirante separa as peras.",
    "A chuva cai na rua. O gato entra em casa. Beto seca a porta com um pano.",
    "A menina abre a janela. O vento vira a folha. A avó guarda o livro na sala.",
    "O trem sai da vila. Ana olha pela janela e acena para quem ficou na praça.",
    "A água ferve na chaleira. O pai prepara o chá. A criança põe a mesa.",
    "A ponte liga as margens. A canoa passa no rio e a vela dança ao vento.",
]
VALID = [
    "A noite chega ao bairro. Vera apaga a luz e conta as estrelas do quintal.",
    "O sol bate no telhado. Nilo rega as flores e encontra uma joaninha na terra.",
]
MODEL = dict(vocab_size=256, context_len=64, width=32, heads=4, layers=2)
TOKENIZER = "utf8-byte-identity-v1"  # Frozen before any split. No fitting or UNK.


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def setup(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def windows(docs, context, stride):
    """No boundary crossing, no padding. Keep final partial window in evaluation."""
    if not 1 <= stride <= context:
        raise ValueError("stride must be in 1..context")
    result = []
    for text in docs:
        ids = list(text.encode("utf-8"))
        for start in range(0, len(ids) - 1, stride):
            piece = ids[start:start + context + 1]
            if len(piece) > 1:
                result.append((piece[:-1], piece[1:]))
    return result


def train_step(model, optimizer, rows):
    x, y = (torch.tensor(z, dtype=torch.long) for z in zip(*rows))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def nll(model, rows):
    model.eval()
    total, n = 0.0, 0
    for x, y in rows:  # variable lengths: accumulate nats, not per-window means
        logits = model(torch.tensor([x]))[0]
        total += float(F.cross_entropy(logits, torch.tensor(y), reduction="sum"))
        n += len(y)
    if not n:
        raise ValueError("empty evaluation")
    return total / n, n


@torch.no_grad()
def generate(model, prompt, context, new=24):
    model.eval()
    tokens = list(prompt.encode("utf-8"))
    if not tokens:
        raise ValueError("empty prompt")
    emitted = []
    for _ in range(new):
        x = torch.tensor([tokens[-context:]], dtype=torch.long)
        i = int(model(x)[0, -1].argmax())
        tokens.append(i)
        emitted.append(i)
    return bytes(emitted)


def run(path, seed=41, steps=36):
    if steps < 1:
        raise ValueError("steps must be positive")
    setup(seed)
    model = TinyGPT(**MODEL)
    t = MODEL["context_len"]
    # Training can overlap; evaluation's stride equals context to count each target once.
    train = [r for r in windows(TRAIN, t, 4) if len(r[1]) == t]
    valid = windows(VALID, t, t)
    assert train and set(TRAIN).isdisjoint(VALID)
    v0, count = nll(model, valid)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    pairs, left = Counter(), Counter()
    batch = 4
    for _ in range(steps):
        rows = rng.choices(train, k=batch)
        train_step(model, opt, rows)
        # Baseline sees exactly the same sampled transitions, repetitions included.
        for x, y in rows:
            pairs.update(zip(x, y))
            left.update(x)
    alpha = 0.1
    bigram = -sum(math.log((pairs[a, b] + alpha) / (left[a] + alpha * 256))
                  for x, y in valid for a, b in zip(x, y)) / count
    score, _ = nll(model, valid)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=seed, steps=steps, tokenizer=TOKENIZER, arch=MODEL, batch=batch,
                split_sha256=digest([TRAIN, VALID]))
    torch.save(dict(state=model.state_dict(), meta=meta), path)
    restored, _ = load_own_checkpoint(path)
    prompt = "A "
    sample = generate(restored, prompt, t)
    control = torch.tensor([valid[0][0]])
    model.eval()
    assert torch.equal(model(control), restored(control))
    assert generate(model, prompt, t) == sample
    return dict(**meta, python=platform.python_version(), torch=str(torch.__version__),
                params=sum(p.numel() for p in model.parameters()), optimizer="AdamW, lr=.003, wd=.01",
                train_target_tokens=steps*batch*t, validation_targets=count,
                nll_initial=v0, nll_gpt=score, nll_bigram=bigram, bigram_alpha=alpha,
                unit="nats per UTF-8 byte target", checkpoint_logits_identical=True,
                decoding="greedy", prompt=prompt, completion_utf8=sample.decode(errors="replace"),
                completion_hex=sample.hex())


def load_own_checkpoint(path):
    """Use only checkpoints you created here. Excludes arbitrary pickled classes."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta = blob["meta"]
    if meta["arch"] != MODEL or meta["tokenizer"] != TOKENIZER:
        raise ValueError("expected the common course checkpoint/tokenizer")
    model = TinyGPT(**meta["arch"])
    model.load_state_dict(blob["state"])
    model.eval()
    return model, meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    cli.add_argument("--seed", type=int, default=41)
    cli.add_argument("--steps", type=int, default=36)
    args = cli.parse_args()
    print(json.dumps(run(args.checkpoint, args.seed, args.steps), ensure_ascii=False, indent=2))
