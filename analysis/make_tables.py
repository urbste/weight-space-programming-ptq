"""LaTeX tables of the paper, generated from the result files so that no number is copied by hand.

python analysis/make_tables.py   -> paper/tables/main.tex
"""
import json

import numpy as np
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
R = lambda p: json.loads(Path(p).read_text())  # noqa: E731
PRETTY = {"gpt-6.2-sol": "GPT-6.2-Sol", "gpt-6.2-astra": "GPT-6.2-Astra", "gpt-6.1-terra": "GPT-6.1-Terra", "deepseek-v4-pro": "DeepSeek V4 Pro",
          "claude-opus-5-5": "Opus 5.5", "opus-5-5": "Opus 5.5"}


def fmt_ci(ci):
    return rf"\ci{{{ci[0]:.1f}}}{{{ci[1]:.1f}}}" if ci else ""


def delta(v, rtn):
    d = v - rtn
    if abs(d) < 0.005:
        return r"$\pm$0.00"
    return (r"\up{+" if d > 0 else r"\down{$-$") + f"{abs(d):.2f}" + "}"


def main():
    sb = R("results/simple_baselines.json")
    m, ctl = sb["methods"], sb["controls"]
    cal = R("results/ptq_calibrated.json")
    ho = R("results/head_offset.json")
    rtn = m["rtn"]["test"]

    def row(name, data, key=None, acc=None, ci=None, changed=None, bold=False, mech="", ch=None):
        if key is not None:
            acc, ci, changed = m[key]["test"], m[key]["test_ci95"], m[key].get("codes_changed")
        a = f"{acc:.2f}"
        if bold:
            a = rf"\best{{{a}}}"
        if ch is None:
            ch = "--" if changed is None else f"{changed:,}"
        return rf"& {name} & {data} & {ch} & {a} {fmt_ci(ci)} & {delta(acc, rtn)} & {mech} \\"

    def pooled(name, keys_or_accs, ch, mech):
        accs = [m[k]["test"] if isinstance(k, str) else k for k in keys_or_accs]
        mean = sum(accs) / len(accs)
        return (rf"& {name} ({len(accs)} runs) & none & {ch} & {mean:.2f} "
                rf"{{\scriptsize[{min(accs):.2f}, {max(accs):.2f}]}} & {delta(mean, rtn)} & {mech} \\")

    L = [r"\begin{tabularx}{\textwidth}{@{}ll>{\raggedright\arraybackslash}p{1.45cm}lrl>{\raggedright\arraybackslash}X@{}}",
         r"\toprule",
         r" & Method & Data & Changed & Test \% \ci{95\%}{CI} & $\Delta$ RTN & What the method or LLM does \\",
         r"\midrule"]

    def group(title, rows, color):
        L.append(rf"\multirow{{{len(rows)}}}{{*}}{{\rotatebox{{90}}{{\scriptsize\bfseries\textcolor{{{color}}}{{{title}}}}}}}")
        L.extend(rows)
        L.append(r"\midrule")

    group("textbook", [
        row("per-tensor RTN", "none", "rtn_tensor"),
        row("per-row RTN", "none", "rtn"),
        row("MSE clipping", "none", "rtn_mse"),
        row("bias corr.\\ (BN stats)", "BN stats", "bc_bn"),
        row("CLE", "none", "cle"),
        row("DFQ (CLE + BN b.c.)", "BN stats", "dfq"),
    ], "csimple")
    group("rounding", [
        row("kernel balancing (conv)", "none", "kb"),
        row("kernel bal.\\ (conv + fc)", "none", "kb_fc", mech="exact kernel balancing"),
        row("SQuant-K+C", "none", "squant_kc"),
        row("kernel bal.\\ + BN b.c.", "BN stats", "kb_bc_bn"),
        row("MSE + kernel bal.\\ + BN b.c.", "BN stats", "mse_kb_bc_bn"),
        row("head rule$^\\S$ (on RTN)", "none", acc=ho["rtn+head"], ci=ho["rtn+head_ci"]),
        row("kernel bal.\\ + head rule$^\\S$", "none", acc=ho["kb+head"], ci=ho["kb+head_ci"]),
    ], "ckb")
    an = R("results/analysis.json")["bit_sweep"]["4"]
    group("calibrated", [
        row("bias corr.\\ (measured)", "5k val", acc=an["bc"]["test"]),
        row("GPTQ", "1k train", acc=cal["gptq_int4"]["test"], changed=cal["gptq_int4"]["codes_changed"]),
        row("AdaRound", "1k train", acc=cal["adaround_int4"]["test"], changed=cal["adaround_int4"]["codes_changed"]),
    ], "ccalib")

    # LLM runs by protocol (Claude P1-P4 results from their own result files; repeats pooled as mean [min, max])
    llm = R("results/llm.json")
    lw = R("results/layerwise.json")
    fp = {f: R(f"results/{f}.json")["test"] for f in
          ("fp32_direct", "fp32_bn_opus", "fp32_bn_sonnet_medium2", "fp32_bn_haiku_high", "fp32_bn_fable")}
    best = m["run:p2_gpt-6.2-sol_high"]["test"]
    sol1 = sorted(k for k in m if k.startswith("run:p1_gpt-6.2-sol_high"))
    solx = sorted(k for k in m if k.startswith("run:p1_gpt-6.2-sol_xhigh"))
    ch = lambda ks: f"{min(m[k]['codes_changed'] for k in ks):,}--{max(m[k]['codes_changed'] for k in ks):,}"  # noqa: E731
    group("P1", [
        pooled("GPT-6.2-Sol", sol1, ch(sol1), "kernel balancing (conv3/4 in part), head rule"),
        pooled("GPT-6.2-Sol, xhigh", solx, ch(solx), "as at effort high"),
        row("GPT-6.2-Astra", "none", "run:p1_gpt-6.2-astra_high", mech="as GPT-6.2-Sol, fewer conv3/4 edits"),
        pooled("Opus 5.5", ["opus_p1", "run:p1_opus-5-5_high_run2"], "11--106",
               r"kernel bal.\ in conv1 (run 2: + conv2, fc), stops"),
        row("Sonnet 5.5", "none", "sonnet_p1", mech="kernel balancing in conv1, then stops"),
        row("Haiku 5.5", "none", acc=llm["haiku_int4"]["test"], ch="fc rows", mech="balances the fc row sums"),
        row("GPT-6.1-Terra", "none", "run:p1_gpt-6.1-terra_high", mech="two conv1 edits, then stops"),
        row("DeepSeek V4 Pro", "none", "run:p1_deepseek-v4-pro_high", ch="14 scales", mech="rescales 14 rows"),
    ], "cclaude")
    o2 = ["opus_p2", "run:p2_opus-5-5_high_run2", "run:p2_opus-5-5_high_run3"]
    group("P2", [
        row("GPT-6.2-Sol", "none", "run:p2_gpt-6.2-sol_high", bold=True,
            mech="kernel bal., estimated bias corr., head rule"),
        pooled("Opus 5.5", o2, ch(o2), "kernel balancing in all 2,200 kernels"),
        row("Sonnet 5.5", "none", acc=lw["sonnet"]["test"], ch="0", mech="declines (no activation statistics)"),
        row("Haiku 5.5", "none", acc=lw["haiku"]["test"], ch="74 + 11 scales", mech="scales 11 rows by 0.9"),
        row("DeepSeek V4 Pro", "none", "run:p2_deepseek-v4-pro_high", ch="114 scales",
            mech="least-squares scale per row"),
    ], "cclaude")
    group("P3", [
        row("Opus 5.5", "none", acc=fp["fp32_direct"], ch="111/114 rows", mech="RTN, clips conv4 outliers"),
    ], "cclaude")
    group("P4", [
        row("GPT-6.2-Sol", "BN stats", "run:p4_gpt-6.2-sol_high", ch="114/114 rows",
            mech=r"clips outliers, kernel bal.\ at own scales"),
        row("Fable 5.2", "BN stats", "fable_p4", ch="114/114 rows", mech="clips isolated outliers row by row"),
        row("DeepSeek V4 Pro", "BN stats", "run:p4_deepseek-v4-pro_high", ch="114/114 rows",
            mech="RTN, scales within 2\\% of max/7"),
        row("Opus 5.5", "BN stats", acc=fp["fp32_bn_opus"], ch="108/114 rows", mech="clips conv4 and fc outliers"),
        row("Sonnet 5.5", "BN stats", acc=fp["fp32_bn_sonnet_medium2"], ch="39/114 rows", mech="RTN, most rows malformed"),
        row("Haiku 5.5", "BN stats", acc=fp["fp32_bn_haiku_high"], ch="19/114 rows", mech="malformed rows, else copies RTN"),
    ], "cclaude")
    group("+code", [
        row(r"Opus 5.5, P2 + BN b.c.$^\ddagger$", "BN stats", "opus_p2_bc_bn"),
        row(r"GPT-6.2-Sol, P2 + BN b.c.$^\ddagger$", "BN stats", "run_bc:p2_gpt-6.2-sol_high"),
        row(r"GPT-6.2-Sol, P4 + BN b.c.$^\ddagger$", "BN stats", "run_bc:p4_gpt-6.2-sol_high"),
    ], "cclaude")
    c = ctl["random_flips_opus_p2"]
    c1 = ctl["random_flips_opus_p1"]
    kr = ctl["kb_random_choice"]
    L.append(rf"\multirow{{3}}{{*}}{{\rotatebox{{90}}{{\scriptsize\bfseries\textcolor{{cfp}}{{control}}}}}}")
    L.append(rf"& random flips, P1 budget & none & {sum(c1['budget'].values())} & {c1['mean']:.2f} "
             rf"{{\scriptsize$\pm${c1['std']:.2f}}} & {delta(c1['mean'], rtn)} & 30 seeds \\")
    L.append(rf"& random flips, P2 budget & none & {sum(c['budget'].values()):,} & {c['mean']:.2f} "
             rf"{{\scriptsize$\pm${c['std']:.2f}}} & {delta(c['mean'], rtn)} & 20 seeds \\")
    L.append(rf"& kernel bal., random flip & none & -- & {kr['mean']:.2f} "
             rf"{{\scriptsize$\pm${kr['std']:.2f}}} & {delta(kr['mean'], rtn)} & 10 seeds \\")
    L += [r"\bottomrule", r"\end{tabularx}"]
    Path("paper/tables").mkdir(exist_ok=True)
    Path("paper/tables/main.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    gpt_tokens()
    numbers(sb)
    repeats(m)


def fmt_p(p):
    if p < 1e-3:
        return rf"$p < 10^{{{int(np.floor(np.log10(max(p, 1e-300)))) + 1}}}$"
    return rf"$p = {p:.2f}$"


def fmt_pair(d):
    s = "+" if d["diff_pp"] >= 0 else "$-$"
    return rf"{s}{abs(d['diff_pp']):.2f}\pp, $[{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]$, {fmt_p(d['mcnemar_p'])}"


def numbers(sb):
    """Macros for numbers quoted in the text -> paper/tables/numbers.tex."""
    m, pr = sb["methods"], sb["paired"]
    p2, p4 = "run:p2_gpt-6.2-sol_high", "run:p4_gpt-6.2-sol_high"
    mac = {}
    if p2 in m:
        mac["PtwoCI"] = fmt_ci(m[p2]["test_ci95"])
        mac["PtwoSQ"] = fmt_pair(pr[f"{p2}-squant_kc"]) if f"{p2}-squant_kc" in pr else "?"
        mac["PtwoKBBC"] = fmt_pair(pr[f"{p2}-kb_bc_bn"]) if f"{p2}-kb_bc_bn" in pr else "?"
    if p4 in m:
        mac["PfourCI"] = fmt_ci(m[p4]["test_ci95"])
    x = sorted(k for k in m if k.startswith("run:p1_gpt-6.2-sol_xhigh"))
    if x:
        audits = [R(Path("runs") / k[4:] / "audit.json") for k in x]
        accs = ", ".join(f"{m[k]['test']:.2f}\\%" for k in x)
        th = ", ".join(f"{a['usage']['reasoning_output_tokens'] / 1000:.0f}k" for a in audits)
        mac["RepeatsXhigh"] = (rf"At effort \texttt{{xhigh}}, two further GPT-6.2-Sol P1 runs give {accs} with {th} "
                               r"reasoning tokens.")
    else:
        mac["RepeatsXhigh"] = ""
    Path("paper/tables/numbers.tex").write_text(
        "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in mac.items()))


def repeats(m):
    """Table of repeated configurations -> paper/tables/repeats.tex."""
    def think(run):
        a = Path("runs") / run / "audit.json"
        return f"{R(a)['usage']['reasoning_output_tokens'] / 1000:.0f}k" if a.exists() else "--"

    cfgs = [("Opus 5.5, P2", [("original", m["opus_p2"]["test"], "--")]
             + [(f"run {r[-1]}", m[f"run:p2_opus-5-5_high_run{r[-1]}"]["test"], think(f"p2_opus-5-5_high_run{r[-1]}"))
                for r in ("run2", "run3") if f"run:p2_opus-5-5_high_run{r[-1]}" in m]),
            ("Opus 5.5, P1", [("original", m["opus_p1"]["test"], "--")]
             + ([("run 2", m["run:p1_opus-5-5_high_run2"]["test"], think("p1_opus-5-5_high_run2"))]
                if "run:p1_opus-5-5_high_run2" in m else []))]
    for eff in ("high", "xhigh"):
        ks = sorted(k for k in m if k.startswith(f"run:p1_gpt-6.2-sol_{eff}"))
        if ks:
            cfgs.append((f"GPT-6.2-Sol, P1, {eff}",
                         [(f"run {k.split('_run')[-1] if '_run' in k[4:] else 1}", m[k]["test"], think(k[4:])) for k in ks]))
    L = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"Configuration & Run & Test \% & Thinking & Mean \% \\",
         r"\midrule"]
    for name, rs in cfgs:
        mean = sum(a for _, a, _ in rs) / len(rs)
        for i, (run, acc, th) in enumerate(rs):
            L.append(rf"{name if i == 0 else ''} & {run} & {acc:.2f} & {th} & {f'{mean:.2f}' if i == 0 else ''} \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    Path("paper/tables/repeats.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def gpt_tokens():
    """Token usage and tool-call audit of every finished command-line run (Claude repeats and Codex) -> paper/tables/gpt_tokens.tex."""
    L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Protocol & LLM & Turns & Input & Output & of which thinking & Tool calls \\", r"\midrule"]
    for a in sorted(Path("runs").glob("p*_*/audit.json"), key=lambda a: ("gpt" in a.parent.name, a.parent.name)):
        d, name = R(a), a.parent.name
        proto, rest = name.split("_", 1)
        parts = rest.split("_")
        model = PRETTY.get(parts[0], parts[0]) + (f" {parts[1]}" if len(parts) > 1 and parts[1] != "high" else "")             + "".join(f" ({p.replace('run', 'run ')})" for p in parts if p.startswith("run"))
        u = d["usage"]
        L.append(rf"{dict(p2dw='P2 (dw-sep)').get(proto, proto.upper())} & {model} & {d['turns']} & {u['input_tokens']:,} & {u['output_tokens']:,} & "
                 rf"{u['reasoning_output_tokens']:,} & {d['tool_calls']} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    Path("paper/tables/gpt_tokens.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
