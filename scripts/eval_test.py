"""Test-set metrics for every model: per-token NLL and top-1 accuracy, overall and split into
HOLD targets vs new events (pitch / REST / <END>).

Usage (repo root):
    python scripts/eval_test.py runs/big/best.pt runs/lstm_base/best.pt runs/markov/best.pt

Writes test_metrics.json next to each checkpoint. Run this once the configuration is final:
the test set is for reporting, not for choosing between runs.
"""
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from chorales.dataset import IGNORE_INDEX, ChoraleDataset, collate_fn
from chorales.vocab import HOLD
from models.base import ChoraleModel

GROUPS = ("all", "hold", "event")


def new_stats():
    return {g: {"nll": 0.0, "hits": 0, "n": 0} for g in GROUPS}


def finish(stats):
    total = stats["all"]["n"]
    return {g: {"share": s["n"] / total, "nll": s["nll"] / s["n"], "top1": s["hits"] / s["n"], "n": s["n"]}
            for g, s in stats.items()}


@torch.no_grad()
def neural_stats(model, ds, device):
    model.eval()
    stats = new_stats()
    for b in DataLoader(ds, 8, collate_fn=collate_fn):
        x = {k: b[k].to(device) for k in ("input_ids", "target_ids", "voice", "beat_pos", "fermata")}
        logp = torch.log_softmax(model(x["input_ids"], x["voice"], x["beat_pos"], x["fermata"]).float(), -1)
        tgt = x["target_ids"]
        valid = tgt != IGNORE_INDEX
        nll = -logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        hit = logp.argmax(-1) == tgt
        for g, m in (("all", valid), ("hold", valid & (tgt == HOLD)), ("event", valid & (tgt != HOLD))):
            stats[g]["nll"] += nll[m].sum().item()
            stats[g]["hits"] += hit[m].sum().item()
            stats[g]["n"] += m.sum().item()
    return stats


def markov_stats(model, ds):
    stats = new_stats()
    for chorale in ds.chorales.values():
        seq = chorale["ids"]
        for i in range(1, len(seq)):
            probs = model.predict(seq[max(0, i - model.order):i])
            t = seq[i]
            nll = -math.log(max(probs[t], 1e-12))
            hit = max(probs, key=probs.get) == t
            for g in ("all", "hold" if t == HOLD else "event"):
                stats[g]["nll"] += nll
                stats[g]["hits"] += int(hit)
                stats[g]["n"] += 1
    return stats


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in sys.argv[1:]:
        model = ChoraleModel.load(path, device=device)
        if isinstance(model, torch.nn.Module):
            ds = ChoraleDataset("test", model.max_len)
            res = finish(neural_stats(model, ds, device))
        else:
            res = finish(markov_stats(model, ChoraleDataset("test")))
        Path(path).with_name("test_metrics.json").write_text(json.dumps(res, indent=2))
        print(f"\n{path}  ({model.name}, {model.n_params():,} params)")
        for g in GROUPS:
            r = res[g]
            print(f"  {g:6} share {r['share']:6.1%}  NLL {r['nll']:.4f}  top-1 {r['top1']:.1%}")


if __name__ == "__main__":
    main()