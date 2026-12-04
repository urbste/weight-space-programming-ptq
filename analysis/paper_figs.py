"""All data figures of the paper in one style, from the result files (no forward passes).

python analysis/paper_figs.py   -> paper/figs/{results,snr,recovery,kernel_sums,edge_split}.pdf (+ .svg)

Inputs: results/simple_baselines.json, results/ptq_calibrated.json, results/analysis.json,
results/edge_split.json, results/layerwise_gpt.json (optional), and the int4 weights for the kernel sums.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm"), str(ROOT / "analysis")]
os.chdir(ROOT)
from plotstyle import C, TEXTWIDTH, plt, save  # noqa: E402

from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits  # noqa: E402
from ptq_eval import load_layers  # noqa: E402
from quant import LAYERS  # noqa: E402
from reference_methods import fc_row_balance, kernel_balance  # noqa: E402

FIG = ROOT / "paper/figs"
R = lambda p: json.loads(Path(p).read_text())  # noqa: E731
PRETTY = {"gpt-6.2-sol": "GPT-6.2-Sol", "gpt-6.2-astra": "GPT-6.2-Astra", "gpt-6.1-terra": "GPT-6.1-Terra", "deepseek-v4-pro": "DeepSeek V4 Pro",
          "opus-5-5": "Opus 5.5", "sonnet-5-5": "Sonnet 5.5"}


def run_label(key):
    """'run:p2_gpt-6.2-sol_high' -> ('GPT-6.2-Sol', 'P2')"""
    proto, rest = key.split(":", 1)[1].split("_", 1)
    parts = rest.split("_")
    model = PRETTY.get(parts[0].replace("claude-", ""), parts[0])
    run = [p for p in parts if p.startswith("run")]
    return model + (f" ({run[0].replace('run', 'run ')})" if run else ""), proto.upper()


# --------------------------------------------------------------------------------------------- figure 1
HERO_KEY, HERO = "run:p2_gpt-6.2-sol_high", "GPT-6.2-Sol, P2"
EXTRA = [("run:p4_gpt-6.2-sol_high", "GPT-6.2-Sol, P4 (float only)"), ("run:p1_gpt-6.2-sol_high", "GPT-6.2-Sol, P1 (one answer)")]

def fig_results():
    sb, cal = R("results/simple_baselines.json")["methods"], R("results/ptq_calibrated.json")
    an = R("results/analysis.json")
    fp = sb["float"]["test"]
    E = lambda k: (sb[k]["test"], sb[k]["test_ci95"])  # noqa: E731
    ctl = R("results/simple_baselines.json")["controls"]
    groups = [
        ("Textbook data-free recipes (code)", "simple", [
            ("per-tensor RTN", E("rtn_tensor")), ("per-row RTN", E("rtn")),
            ("MSE clipping", E("rtn_mse")), ("DFQ (CLE + BN bias corr.)", E("dfq")),
            ("bias corr. from BN stats", E("bc_bn"))]),
        ("Random control (code)", "fp32", [
            ("random flips, Opus P2 budget", (ctl["random_flips_opus_p2"]["mean"],
                                              [ctl["random_flips_opus_p2"]["mean"] - ctl["random_flips_opus_p2"]["std"],
                                               ctl["random_flips_opus_p2"]["mean"] + ctl["random_flips_opus_p2"]["std"]]))]),
        ("Rounding correction (code)", "kb", [
            ("kernel balancing", E("kb")), ("SQuant-K+C", E("squant_kc")),
            ("kernel bal. + BN bias corr.", E("kb_bc_bn"))]),
        ("Calibration data, 1k images (code)", "calib", [
            ("GPTQ", (cal["gptq_int4"]["test"], None)), ("AdaRound", (cal["adaround_int4"]["test"], None))]),
        ("LLM by hand, no tools, no data", "claude", [
            ("Opus 5.5, P1", E("opus_p1")), ("Fable 5.2, P4", E("fable_p4")), ("Opus 5.5, P2", E("opus_p2"))]
         + [(lab, E(k)) for k, lab in EXTRA if k in sb] + ([(HERO, E(HERO_KEY))] if HERO_KEY in sb else [])),
        ("LLM + BN bias corr. (code)", "claude", [("Opus 5.5, P2 + BN bias corr.", E("opus_p2_bc_bn"))]
         + ([("GPT-6.2-Sol, P4 + BN bias corr.", E("run_bc:p4_gpt-6.2-sol_high"))]
            if "run_bc:p4_gpt-6.2-sol_high" in sb else [])),
    ]
    rows = []
    for title, col, items in groups:
        rows.append(("__title__", title, col))
        for name, (acc, ci) in items:
            c = C["rtn"] if name == "per-row RTN" else C[col]
            if col == "claude" and name.startswith("GPT"):
                c = C["gpt"]
            if "+ BN" in name and col == "claude":
                c = "#8cc78c" if name.startswith("GPT") else "#7fa6e3"
            rows.append((name, (acc, ci), c))
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.6, 0.142 * len(rows) + 0.35))
    y = 0
    ticks, labels = [], []
    for name, val, c in rows:
        if name == "__title__":
            y += 0.35
            ax.text(44.4, y, val, fontsize=7, fontweight="bold", va="center", color="0.15")
            y += 1
            continue
        acc, ci = val
        ax.barh(y, acc - 44, left=44, height=0.68, color=c, alpha=0.9, lw=0)
        if ci:
            ax.plot(ci, [y, y], color="0.15", lw=0.7)
        ax.text(max(acc, ci[1] if ci else acc) + 0.4, y, f"{acc:.1f}", va="center", fontsize=6.5, color="0.15",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
        ticks.append(y)
        labels.append(name)
        y += 1
    rtn = sb["rtn"]["test"]
    for v, lab, c in ((fp, f"FP32 {fp:.1f}", C["fp32"]), (rtn, "RTN", C["rtn"])):
        ax.axvline(v, color=c, lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.text(fp - 0.4, -0.75, f"FP32 {fp:.1f}", fontsize=6.5, color=C["fp32"], ha="right")
    ax.set_yticks(ticks, labels)
    for tl in ax.get_yticklabels():
        if tl.get_text() == HERO:
            tl.set_fontweight("bold")
            tl.set_color(C["gpt"])
    ax.set_ylim(y - 0.3, -1.3)
    ax.set_xlim(44, 84.5)
    ax.set_xlabel("int4 test accuracy (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, FIG / "results")


# --------------------------------------------------------------------------------------------- SNR
def _ygrid(a):
    a.grid(axis="y", color="0.9", lw=0.5, zorder=0)
    a.set_axisbelow(True)


def fig_snr():
    an = R("results/analysis.json")["int4"]
    keys = [("rtn", "RTN", C["rtn"], "o", "-"), ("opus_whole", "Opus 5.5, P1", "#8fb3ee", "o", (0, (2, 1.5))),
            ("kb", "kernel bal. (code)", C["kb"], "s", (0, (4, 1.5))), ("opus_lw", "Opus 5.5, P2", C["claude"], "o", "-")]
    names = ["conv1", "conv2", "conv3", "conv4", "fc"]
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH * 0.49, 1.95), sharey=True)
    for a, key, title in ((ax[0], "accum", "(a) accumulated"), (ax[1], "iso", "(b) isolated")):
        for k, lab, c, mk, ls in keys:
            mfc = "white" if k == "kb" else c
            a.plot(range(5), [an[k]["snr"][n][key] for n in names], marker=mk, ls=ls, color=c, mfc=mfc, ms=3.2,
                   lw=1.3 if k in ("rtn", "opus_lw") else 1.0, label=lab, zorder=3 if k == "opus_lw" else 2)
        a.set_xticks(range(5), names, rotation=40, ha="right", rotation_mode="anchor")
        a.tick_params(axis="x", labelsize=6.3)
        a.set_title(title, loc="left")
        a.set_xlim(-0.3, 4.3)
        _ygrid(a)
    ax[0].set_ylim(0, 23)
    ax[0].set_ylabel("output SNR (dB)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.13),
               fontsize=6.5, columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, FIG / "snr")


# --------------------------------------------------------------------------------------------- recovery
def fig_recovery():
    rec = R("results/analysis.json")["recovery"]
    gpt = R("results/layerwise_gpt.json") if Path("results/layerwise_gpt.json").exists() else {}
    xs = np.arange(6)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.49, 1.95))
    _ygrid(ax)
    ax.axhline(rec["fp32"], color=C["fp32"], ls=(0, (3, 2)), lw=0.7, zorder=1)
    ax.text(5.15, rec["fp32"] + 0.6, f"FP32 {rec['fp32']:.1f}", color=C["fp32"], ha="right", fontsize=6.3)
    opus = [rec["opus_lw"]] + [v for k, v in gpt.items() if k.startswith("Opus")]
    if len(opus) > 1:  # spread of the Opus 5.5 P2 runs as a band, the original run as a line
        ax.fill_between(xs, np.min(opus, 0), np.max(opus, 0), color=C["claude"], alpha=0.16, lw=0, zorder=1)
    lines = [(rec["kb_exact"], "kernel bal. (code)", C["kb"], "s", (0, (4, 1.5)), "white"),
             (rec["opus_lw"], f"Opus 5.5 ({len(opus)} runs)" if len(opus) > 1 else "Opus 5.5", C["claude"], "o", "-", None)]
    if "GPT-6.2-Sol" in gpt:
        lines.append((gpt["GPT-6.2-Sol"], "GPT-6.2-Sol", C["gpt"], "D", "-", None))
    lines.append((rec["haiku_lw"], "Haiku 5.5", "#9b9b9b", "^", "-", None))
    if "DeepSeek V4 Pro" in gpt:
        lines.append((gpt["DeepSeek V4 Pro"], "DeepSeek V4 Pro", "#b07aa1", "v", (0, (2, 1.5)), None))
    for v, lab, c, mk, ls, mfc in lines:
        ax.plot(xs, v, marker=mk, ls=ls, color=c, mfc=mfc or c, ms=3.2, lw=1.4 if lab.startswith("GPT") else 1.2,
                label=lab, zorder=3)
    ax.set_xticks(xs, ["RTN", "+conv1", "+conv2", "+conv3", "+conv4", "+fc"])
    ax.tick_params(axis="x", labelsize=6.3)
    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(56, 84)
    ax.set_ylabel("test accuracy (%)")
    ax.set_xlabel("P2 edits applied up to layer")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=6.3, handlelength=2.0, labelspacing=0.3)
    fig.tight_layout()
    save(fig, FIG / "recovery")


# --------------------------------------------------------------------------------------------- kernel sums
def kernel_sums(fl, q, n):
    w = fl[n]["weight"].astype(np.float64)
    e = q[n]["q"] - w / q[n]["scale"].reshape((-1,) + (1,) * (w.ndim - 1)).astype(np.float64)
    return (e.sum((2, 3)) if e.ndim == 4 else e.sum(1)).ravel()


def fig_kernel_sums():
    fl, q0 = load_layers("exports/float32_folded.npz"), load_layers("exports/rtn_int4.npz")
    qkb = fc_row_balance(fl, kernel_balance(fl, q0, list(LAYERS[:4]), 4), 4)
    bl = chunk_blocks(Path("llm/layerwise/replies/opus_int4.txt").read_text())
    qop, _ = apply_edits(q0, [l for k in sorted(bl) for l in bl[k]], 4)
    fig, ax = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.65), sharey=True)
    bins = np.linspace(-3, 3, 49)  # bin edges at +-0.5
    series = ((q0, "RTN", C["rtn"]), (qkb, "kernel balancing (code)", C["kb"]), (qop, "Opus 5.5, P2", C["claude"]))
    for j, n in enumerate(LAYERS[:4]):
        a = ax[j]
        a.axvspan(-0.5, 0.5, color="#f1f1f1", zorder=0, lw=0)
        frac = {}
        for q, lab, c in series:
            E = kernel_sums(fl, q, n)
            frac[lab] = 100 * float((np.abs(E) <= 0.5).mean())
            h, _ = np.histogram(E, bins=bins)
            h = h / len(E)
            if lab == "RTN":
                a.bar(bins[:-1], h, width=np.diff(bins), align="edge", color=c, alpha=0.35, lw=0, label=lab, zorder=1)
            elif lab.startswith("kernel"):
                a.bar(bins[:-1], h, width=np.diff(bins), align="edge", color=c, alpha=0.30, lw=0, zorder=2)
                a.stairs(h, bins, color=c, lw=1.3, label=lab, zorder=3)
            else:
                a.stairs(h, bins, color=c, lw=1.1, ls=(0, (2.5, 1.2)), label=lab, zorder=4)
        a.set_title(f"{n}  ({len(kernel_sums(fl, q0, n)):,} kernels)", loc="left", fontsize=7.2)
        a.text(0.98, 0.95, f"$|E|\\leq\\frac{{1}}{{2}}$:\nRTN {frac['RTN']:.0f}%\nOpus {frac['Opus 5.5, P2']:.0f}%",
               transform=a.transAxes, ha="right", va="top", fontsize=6.0, color="0.25", linespacing=1.25)
        a.set_xlim(-3, 3)
        a.set_xticks([-2, -1, 0, 1, 2])
        a.set_xlabel("kernel sum $E$ (steps)")
        a.spines["left"].set_visible(j == 0)
        a.tick_params(axis="y", left=j == 0)
    ax[0].set_ylabel("fraction of kernels")
    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}" if v else "0"))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
    save(fig, FIG / "kernel_sums")


# --------------------------------------------------------------------------------------------- edge split
def fig_edge_split():
    es = R("results/edge_split.json")["layers"]
    names = list(LAYERS[:4])
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.75), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(names))
    for i, (tag, lab, c) in enumerate((("rtn", "RTN", C["rtn"]), ("kb", "kernel bal.", C["kb"]))):
        pm = [es[n][tag]["patch_mean_term"] for n in names]
        dt = [es[n][tag]["detail_term"] for n in names]
        xx = x + (i - 0.5) * 0.38
        ax[0].bar(xx, pm, 0.36, color=c, label=f"{lab}: patch-mean term")
        ax[0].bar(xx, dt, 0.36, bottom=pm, color=c, alpha=0.35, label=f"{lab}: detail term")
    ax[0].set_xticks(x, names)
    ax[0].set_ylabel(r"sq. error / Var$(z)$")
    ax[0].set_title("(a) split of the output error (Eq. 2)", loc="left")
    ax[0].set_ylim(0, 0.043)
    ax[0].legend(fontsize=5.8, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.2)
    dec = np.arange(1, 11)
    shades = {"conv1": "#a8dcd4", "conv2": "#5fbfb1", "conv3": "#2a9d8f", "conv4": "#17544d"}
    for n in names:
        ax[1].plot(dec, es[n]["kb_over_rtn_by_contrast_decile"], "o-", ms=2.5, color=shades[n], label=n)
    ax[1].axhline(1, color="0.5", lw=0.6, ls=":")
    ax[1].set_ylim(0, 1.7)
    ax[1].set_xticks(dec)
    ax[1].set_xlabel("patch contrast decile (1 = smooth, 10 = edges)")
    ax[1].set_ylabel("error ratio, kernel bal. / RTN")
    ax[1].set_title("(b) where balancing helps", loc="left")
    ax[1].legend(fontsize=6, loc="upper left", ncol=2)
    fig.tight_layout(w_pad=2)
    save(fig, FIG / "edge_split")


if __name__ == "__main__":
    which = sys.argv[1:] or ["results", "snr", "recovery", "kernel_sums", "edge_split"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("wrote", FIG / f"{w}.pdf")
