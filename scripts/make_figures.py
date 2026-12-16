"""Figures for the report, built only from files your own runs produced.

Usage (repo root):
    python scripts/make_figures.py                       # defaults: big lstm_base markov, template bwv342
    python scripts/make_figures.py --transformer big --lstm lstm_base --markov markov --ratings ratings_*.json

Writes figures/<name>.pdf and .png. A figure whose input is missing is skipped with a message.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs", ROOT / "report" / "figures"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Transformer": "#0072B2", "LSTM": "#D55E00", "Markov": "#009E73", "Bach": "#555555"}
VOICE_COL = ["#CC79A7", "#E69F00", "#009E73", "#0072B2"]  # S A T B
CRIT = [("melody", "Melody"), ("harmony", "Harmony"), ("leading", "Voice\nleading"),
        ("phrase", "Phrases"), ("overall", "Overall")]
# validation NLL of each tuning run, copied from the README tuning table
TUNING = [("base", .685), ("long", .508), ("long_lr", .492), ("all_aug", .518),
          ("small", .543), ("mid_d02", .474), ("big", .461), ("big_d03", .520)]


def load(run, name):
    return json.loads((RUNS / run / name).read_text())


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_curves(a):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for label, run in (("Transformer", a.transformer), ("LSTM", a.lstm)):
        h = load(run, "history.json")
        e = [x["epoch"] for x in h]
        ax.plot(e, [x["val_nll"] for x in h], color=COL[label], label=f"{label} validation")
        ax.plot(e, [x["train_nll"] for x in h], color=COL[label], ls="--", alpha=.55, label=f"{label} train")
    best = min(x["val_nll"] for x in load(a.markov, "history.json"))
    ax.axhline(best, color=COL["Markov"], ls=":", label="Markov (best order) validation")
    ax.set(xlabel="epoch", ylabel="per-token NLL (nats)", ylim=(0.3, 1.5))
    ax.legend(frameon=False, fontsize=8)
    save(fig, "training_curves")


def fig_markov(a):
    h = load(a.markov, "history.json")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.plot([x["order"] for x in h], [x["train_nll"] for x in h], "o--", color=COL["Markov"], alpha=.6, label="train")
    ax.plot([x["order"] for x in h], [x["val_nll"] for x in h], "o-", color=COL["Markov"], label="validation")
    ax.set(xlabel="Markov order (tokens of context)", ylabel="per-token NLL (nats)")
    ax.legend(frameon=False)
    save(fig, "markov_order_sweep")


def fig_tuning(a):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names, vals = zip(*TUNING)
    ax.barh(names[::-1], vals[::-1], color=["#0072B2" if n == "big" else "#9aa5b1" for n in names[::-1]])
    ax.set(xlabel="best validation NLL (nats)", xlim=(0.4, 0.72))
    save(fig, "hyperparameter_tuning")


def fig_tokens(a):
    runs = {"Transformer": a.transformer, "LSTM": a.lstm, "Markov": a.markov}
    res = {k: load(r, "test_metrics.json") for k, r in runs.items()}
    groups, labels = ["all", "hold", "event"], ["all tokens", "HOLD", "new events"]
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, key, lab in zip(axs, ("nll", "top1"), ("test NLL (nats)", "top-1 accuracy")):
        for i, (k, r) in enumerate(res.items()):
            ax.bar(np.arange(3) + (i - 1) * .26, [r[g][key] for g in groups], .26, color=COL[k], label=k)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_ylabel(lab)
    axs[0].legend(frameon=False)
    save(fig, "test_by_token_type")


def fig_ratings(a):
    rows = [r for f in a.ratings for r in json.loads(Path(f).read_text()) if "overall" in r]
    models = [m for m in COL if any(r["model"] == m for r in rows)]
    if not models:
        raise FileNotFoundError("no rated pieces in " + str(a.ratings))
    w = .8 / len(models)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, m in enumerate(models):
        rs = [r for r in rows if r["model"] == m]
        vals = [[r[k] for r in rs if k in r] for k, _ in CRIT]
        ax.bar(np.arange(5) + (i - (len(models) - 1) / 2) * w, [np.mean(v) for v in vals], w,
               yerr=[np.std(v) for v in vals], capsize=2, color=COL[m], label=f"{m} (n={len(rs)} ratings)")
    ax.set_xticks(range(5))
    ax.set_xticklabels([n for _, n in CRIT])
    ax.set(ylabel="mean listener score (1-5)", ylim=(0, 5.6))
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "listener_scores")


def draw_roll(ax, ids, title, steps=128):
    body = ids[1:-1][:steps * 4]
    for v in range(4):
        note = None
        for t in range(len(body) // 4):
            k = body[t * 4 + v]
            if k >= 5:
                note = [t, k + 31, 1]
                ax.hlines(note[1], t, t + 1, color=VOICE_COL[v], lw=3)
            elif k == 3 and note:
                note[2] += 1
                ax.hlines(note[1], note[0], note[0] + note[2], color=VOICE_COL[v], lw=3)
            else:
                note = None
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("MIDI pitch")


def fig_rolls(a):
    enc = json.loads((ROOT / "data/processed/encoded.json").read_text())[a.template]["ids"]
    panels = [("Bach (original)", enc)]
    for label, run in (("Transformer", a.transformer), ("LSTM", a.lstm), ("Markov", a.markov)):
        s = json.loads((RUNS / run / f"samples_{a.template}" / "samples.json").read_text())
        panels.append((f"{label} (sample 0)", s["samples"][0]))
    fig, axs = plt.subplots(4, 1, figsize=(7, 7.5), sharex=True, sharey=True)
    for ax, (t, ids) in zip(axs, panels):
        draw_roll(ax, ids, t)
    axs[-1].set_xlabel("16th-note step")
    save(fig, "piano_rolls")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transformer", default="big")
    ap.add_argument("--lstm", default="lstm_base")
    ap.add_argument("--markov", default="markov")
    ap.add_argument("--template", default="bwv342")
    ap.add_argument("--ratings", nargs="*", default=sorted(glob.glob(str(ROOT / "ratings.json"))))
    a = ap.parse_args()
    for fn in (fig_curves, fig_markov, fig_tuning, fig_tokens, fig_ratings, fig_rolls):
        try:
            fn(a)
        except (FileNotFoundError, KeyError) as e:
            print(f"skipped {fn.__name__}: {e}")


if __name__ == "__main__":
    main()
