"""CPU recipe experiment. No eval/exec, no subprocesses, no generated imports."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import random

from corpus import PROSE_EVAL, manifest, tasks, train_docs

ARM = {"A": ("prosa",)*4, "B": ("código",)*4, "C": ("prosa","par")*2,
       "D": ("prosa","código")*2}


def schedule(arm, seed, steps, ctx=64):
    """Same 4 x 64 loss targets/step; C and D get identical prose windows."""
    docs = train_docs()
    streams = {j: random.Random(seed*17+j) for j in range(4)}
    for _ in range(steps):
        rows = []
        for j, kind in enumerate(ARM[arm]):
            pool = docs[kind]
            rng = streams[j]
            # Fixed draws per step across arms: same document quantiles/windows.
            text = pool[int(rng.random()*len(pool))]
            raw = text.encode()
            start = int(rng.random()*(len(raw)-ctx))
            if j < 2:  # anchor slots 0,1 in EVERY arm; C slot 1 sees a complete pair
                start = 0
            piece = list(raw[start:start+ctx+1])
            assert len(piece) == ctx+1
            rows.append((piece[:-1], piece[1:]))
        yield rows


def static_check(emitted):
    """Compare generated BODIES by the same parser, independent of prompt style."""
    if len(emitted) > 256:
        return "longo"
    try:
        code = emitted.decode("utf-8", errors="strict")
        tree = ast.parse("def f(x):\n    " + code)
    except (UnicodeError, SyntaxError, ValueError, RecursionError):
        return "inválido"
    # A valid definition alone or a second top-level definition is not success.
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return "fora_do_formato"
    if not any(isinstance(node, ast.Return) for node in tree.body[0].body):
        return "sem_return_direto"
    return "forma_com_return"  # Only a structural feature, NEVER a unit-test result.


def run(checkpoint, seed, steps, split):
    import torch
    from llm_lab.mini_gpt import setup, load_own_checkpoint, nll, windows, train_step, generate

    if not 1 <= steps <= 10000:
        raise ValueError("steps must be in 1..10000")
    setup(seed)
    manifest_data = manifest()
    ctx = 64
    valid_rows = windows(PROSE_EVAL[split], ctx, ctx)
    results, samples = {}, []
    for arm in ("Base", *ARM):
        model, meta = load_own_checkpoint(checkpoint)  # exact same weights; no optimizer carry-over
        exposure = Counter()
        if arm in ARM:
            opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            for rows in schedule(arm, seed, steps, ctx):
                train_step(model, opt, rows)
                if arm == "C":
                    x, y = rows[1]
                    block = bytes([x[0]] + y).split(b"\n\n",1)[0]
                    assert block.startswith(b"# ") and b"\ndef f(x):\n    return x " in block
                for kind, row in zip(ARM[arm], rows):
                    exposure[kind] += len(row[1])
            assert sum(exposure.values()) == steps*4*ctx
        loss, n = nll(model, valid_rows)
        formats = {}
        for form in ("pedido", "continuação"):
            counts = Counter()
            for task in tasks(split):
                raw = generate(model, task.prompt(form), ctx, new=96).split(b"\n\n", 1)[0]
                flag = static_check(raw)
                counts[flag] += 1
                samples.append(dict(arm=arm, formato=form, familia=task.family, k=task.k,
                                    request=task.request, raw_hex=raw.hex(), estatica=flag))
            formats[form] = dict(counts)
        results[arm] = dict(alvos_por_fonte=dict(exposure), nll_prosa=loss,
                            alvos_prosa=n, janelas_com_par_completo_minimo=steps if arm=="C" else None,
                            estatica=formats, pass_at_1=None)
    import hashlib
    return dict(dados=manifest_data, checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                checkpoint_meta=meta, seed=seed, steps=steps, split=split, torch=str(torch.__version__),
                config="CPU; 4 janelas x 64; AdamW lr=.002 wd=.01; greedy; até 96 bytes; recorte prefixo na primeira linha vazia; nenhuma reparação",
                resultados=results), samples


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--manifest", action="store_true", help="stdlib only")
    p.add_argument("--checkpoint", default="/tmp/llm-curso-base.pt")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--final", action="store_true", help="use frozen test only after choosing protocol")
    p.add_argument("--samples", help="optional JSON with exact raw outputs; never executed")
    args = p.parse_args()
    if args.manifest:
        report = manifest()
    else:
        report, examples = run(args.checkpoint, args.seed, args.steps, "test" if args.final else "valid")
        if args.samples:
            Path(args.samples).write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
