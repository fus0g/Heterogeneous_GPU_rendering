#!/usr/bin/env python3
"""Turn raw per-frame logs into summary.csv, LaTeX tables and figures.

Unit of replication is the run, not the frame (frames within a run are strongly
correlated). Each statistic is computed per run, then reported as the mean over
runs with a Student-t 95% confidence interval.
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import BASE, KEYS, RESULTS, ROOT, name_for

PAPER = ROOT / "paper"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 14: 2.145, 19: 2.093}
STAGES = ["render_ms", "upscale_dgpu_ms", "copy_out_ms", "memcpy_ms", "copy_in_ms",
          "upscale_igpu_ms", "dgpu_busy_ms", "igpu_busy_ms", "handoff_gap_ms"]
COLOR = {"local": "#257de0", "local-present": "#f47230", "offload": "#00b894"}
LABEL = {"local": "A: D-GPU only", "local-present": "A': D-GPU only + present copy",
         "offload": "Offload to I-GPU"}
RES = ["1920x1080", "2560x1440", "3840x2160"]
RESNAME = {"1920x1080": "1080p", "2560x1440": "1440p", "3840x2160": "2160p"}


def tval(df):
    return T95[max(k for k in T95 if k <= df)] if df >= 1 else float("nan")


def ci(v):
    v = np.asarray(v, float)
    half = tval(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(v.mean()), float(half)


def load(raw):
    runs = defaultdict(list)
    failed = []
    for r in csv.DictReader(open(raw / "runs.csv")):
        key = "_".join(r[k] for k in KEYS)
        if r["status"] != "ok":
            failed.append((key, r["rep"], r["status"]))
            continue
        d = np.genfromtxt(raw / r["file"], delimiter=",", names=True)
        ft = d["frame_time_ms"][d["frame_time_ms"] > 0]
        s = dict(median=np.median(ft), p95=np.percentile(ft, 95),
                 p99=np.percentile(ft, 99), mean=ft.mean(),
                 stutter=100 * float((ft > 1.5 * np.median(ft)).mean()), fps=1000 / ft.mean(),
                 latency=np.median(d["latency_ms"]),
                 latency_p95=np.percentile(d["latency_ms"], 95))
        for c in STAGES:
            s[c] = np.median(d[c])
        for c in ["dgpu_mhz", "dgpu_w", "dgpu_c", "igpu_mhz"]:
            s[c] = float(r[c]) if r[c] else float("nan")
        runs[key].append(s)
    table = {}
    for key, rs in runs.items():
        out = {"n": len(rs)}
        for m in rs[0]:
            out[m], out[m + "_ci"] = ci([x[m] for x in rs])
        out["_runs"] = rs
        table[key] = out
    return table, failed


def get(T, **over):
    return T.get(name_for(dict(BASE, **over)))


def speedup(a, b):
    """Throughput change of b relative to a, in %, with a CI from the
    per-repetition ratios (repetitions are blocks of the design)."""
    v = [100 * (x["mean"] / y["mean"] - 1) for x, y in zip(a["_runs"], b["_runs"])]
    return ci(v)


def pm(m, h, d=2):
    return f"{m:.{d}f} $\\pm$ {h:.{d}f}"


def tex(path, spec, head, rows):
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(head) + r" \\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r is None else " & ".join(map(str, r)) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines))


def tables(T, gen):
    rows = []
    for res in RES:
        for mode, k in [("native", 1), ("native", 3), ("local", 1), ("local", 3),
                        ("local-present", 1), ("local-present", 3), ("offload", 1),
                        ("offload", 2), ("offload", 3)]:
            s = get(T, mode=mode, inflight=k, output=res)
            if not s:
                continue
            name = {"native": "Native", "local": "A", "local-present": "A$'$",
                    "offload": "Offload"}[mode]
            rows.append([RESNAME[res], name, k, pm(s["median"], s["median_ci"]),
                         f"{s['p95']:.2f}", f"{s['p99']:.2f}", f"{s['stutter']:.1f}", f"{s['fps']:.1f}",
                         pm(s["latency"], s["latency_ci"], 1)])
        rows.append(None)
    tex(gen / "main.tex", "llcrrrrrr",
        ["Output", "Cond.", "$K$", "Median (ms)", "p95", "p99", "Slow (\\%)", "FPS", "Latency (ms)"], rows[:-1])

    factors = [("Baseline case", {}), ("Output 1080p", {"output": "1920x1080"}),
               ("Output 2160p", {"output": "3840x2160"}), ("Scale 1.3", {"scale": 1.3}),
               ("Scale 1.7", {"scale": 1.7}), ("Scale 2.0", {"scale": 2.0}),
               ("2 shadow rays", {"shadow": 2}), ("16 shadow rays", {"shadow": 16}),
               ("32 shadow rays", {"shadow": 32}), ("Bilinear upscaler", {"upscaler": "bilinear"}),
               ("FP16, 1440p", {"fp16": 1}), ("FP16, 2160p", {"fp16": 1, "output": "3840x2160"})]
    rows = []
    for label, over in factors:
        row = [label]
        for k in (1, 3):
            off = get(T, mode="offload", inflight=k, **over)
            for ref in ("local", "local-present"):
                base = get(T, mode=ref, inflight=k, **over)
                if off and base:
                    m, h = speedup(base, off)
                    row.append(f"${m:+.1f} \\pm {h:.1f}$")
                else:
                    row.append("--")
        rows.append(row)
    tex(gen / "speedup.tex", "lrrrr",
        ["Case", "sync vs A", "sync vs A$'$", "pipe vs A", "pipe vs A$'$"], rows)

    rows = []
    for res in RES:
        for mode in ("local-present", "offload"):
            for tr in ("hostptr", "staging"):
                s = get(T, mode=mode, inflight=1, output=res, transfer=tr)
                if not s:
                    continue
                w, h = map(int, res.split("x"))
                if mode == "offload":
                    w, h = round(w / 1.5), round(h / 1.5)
                rows.append([RESNAME[res], "A$'$" if mode == "local-present" else "Offload", tr,
                             f"{w * h * 4 / 1e6:.2f}", f"{s['copy_out_ms']:.2f}",
                             f"{s['memcpy_ms']:.2f}", f"{s['copy_in_ms']:.2f}",
                             f"{s['handoff_gap_ms']:.2f}", f"{s['median']:.2f}",
                             f"{get(T, mode=mode, inflight=3, output=res, transfer=tr)['median']:.2f}"])
        rows.append(None)
    tex(gen / "transfer.tex", "lllrrrrrrr",
        ["Output", "Cond.", "Path", "MB", "Out", "CPU", "In", "Gap", "$K{=}1$", "$K{=}3$"],
        rows[:-1])

    rows = []
    for res in RES:
        a, b = get(T, mode="local", output=res), get(T, mode="offload", output=res)
        c = get(T, mode="offload", output=res, inflight=3)
        if a and b and c:
            rows.append([RESNAME[res], f"{a['upscale_dgpu_ms']:.2f}",
                         f"{b['upscale_igpu_ms']:.2f}", f"{c['upscale_igpu_ms']:.2f}",
                         f"{b['igpu_mhz']:.0f}", f"{c['igpu_mhz']:.0f}"])
    tex(gen / "upscale.tex", "lrrrrr",
        ["Output", "D-GPU", "I-GPU $K{=}1$", "I-GPU $K{=}3$", "MHz $K{=}1$", "MHz $K{=}3$"], rows)

    # Analytical model from the proposal vs measurement.
    rows = []
    for res in RES:
        for k, label in [(1, "sync"), (3, "pipelined")]:
            s = get(T, mode="offload", output=res, inflight=k)
            if not s:
                continue
            d, i = s["dgpu_busy_ms"], s["igpu_busy_ms"] + s["memcpy_ms"]
            pred = d + i if k == 1 else max(d, i)
            rows.append([RESNAME[res], label, f"{d:.2f}", f"{i:.2f}", f"{pred:.2f}",
                         f"{s['median']:.2f}", f"{s['median'] - pred:+.2f}"])
    tex(gen / "model.tex", "llrrrrr",
        ["Output", "Mode", "$T_D$", "$T_I$", "Predicted", "Measured", "Residual"], rows)


def quality_table(gen):
    path = RESULTS / "quality.csv"
    if not path.exists():
        return
    q = defaultdict(list)
    for r in csv.DictReader(open(path)):
        q[(r["output"], float(r["scale"]), r["variant"])].append(
            (float(r["psnr_db"]), float(r["ssim"])))
    mean = {k: np.mean(v, axis=0) for k, v in q.items()}
    rows = []
    for res in RES:
        for s in (1.3, 1.5, 1.7, 2.0):
            row = [RESNAME[res], s]
            for v in ("bilinear D-GPU", "FSR1 D-GPU", "FSR1 I-GPU"):
                m = mean.get((res, s, v))
                row += [f"{m[0]:.2f}", f"{m[1]:.4f}"] if m is not None else ["--", "--"]
            rows.append(row)
        rows.append(None)
    tex(gen / "quality.tex", "llrrrrrr",
        ["Output", "Scale", "Bil. PSNR", "SSIM", "FSR1-D PSNR", "SSIM", "FSR1-I PSNR", "SSIM"],
        rows[:-1])


def style(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_ylabel(ylabel)


def save(fig, figs, name):
    fig.savefig(figs / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(figs / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_resolution(T, figs):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    for ax, k, title in [(axes[0], 1, "Synchronous (K=1)"), (axes[1], 3, "Pipelined (K=3)")]:
        for j, mode in enumerate(COLOR):
            vals = [get(T, mode=mode, inflight=k, output=r) for r in RES]
            x = np.arange(len(RES)) + (j - 1) * 0.27
            ax.bar(x, [v["median"] for v in vals], 0.25, yerr=[v["median_ci"] for v in vals],
                   color=COLOR[mode], label=LABEL[mode], capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(range(len(RES)), [RESNAME[r] for r in RES])
        ax.set_title(title, fontsize=9)
        style(ax, "Median frame time (ms)" if k == 1 else "")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.98))
    save(fig, figs, "resolution")


def fig_sweeps(T, figs):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7))
    for ax, key, xs, xlabel in [(axes[0], "shadow", [2, 8, 16, 32], "Shadow rays (render load)"),
                                (axes[1], "scale", [1.3, 1.5, 1.7, 2.0], "Upscale factor per axis")]:
        for mode, marker in zip(COLOR, "os^"):
            v = [get(T, mode=mode, inflight=3, **{key: x}) for x in xs]
            ax.errorbar(xs, [s["median"] for s in v], yerr=[s["median_ci"] for s in v],
                        color=COLOR[mode], marker=marker, lw=1.6, ms=5, capsize=2,
                        label=LABEL[mode])
        ax.set_xlabel(xlabel)
        ax.set_ylim(bottom=0)
        style(ax, "Median frame time (ms)" if key == "shadow" else "")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.98))
    save(fig, figs, "sweeps")


def fig_stages(T, figs):
    parts = [("render_ms", "Render", "#257de0"), ("upscale_dgpu_ms", "Upscale (D)", "#f47230"),
             ("copy_out_ms", "Copy out", "#00b894"), ("memcpy_ms", "CPU copy", "#f2a600"),
             ("copy_in_ms", "Copy in", "#ee7fac"), ("upscale_igpu_ms", "Upscale (I)", "#008a17")]
    cases = []
    for res in RES:
        cases += [(f"{RESNAME[res]}  A", dict(mode="local", output=res)),
                  (f"{RESNAME[res]}  A'", dict(mode="local-present", output=res)),
                  (f"{RESNAME[res]}  Offload", dict(mode="offload", output=res)),
                  (f"{RESNAME[res]}  Offload, staging",
                   dict(mode="offload", output=res, transfer="staging"))]
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    for y, (label, over) in enumerate(cases):
        s = get(T, **over)
        left = 0.0
        for key, name, col in parts:
            ax.barh(y, s[key], 0.7, left=left, color=col, edgecolor="white", linewidth=0.8,
                    label=name if y == 0 else None)
            left += s[key]
        rest = max(s["median"] - left, 0)
        ax.barh(y, rest, 0.7, left=left, color="#c9c9c9", edgecolor="white", linewidth=0.8,
                label="Wait / other" if y == 0 else None)
        ax.text(left + rest + 0.4, y, f"{left + rest:.1f}", va="center", fontsize=7)
    ax.set_yticks(range(len(cases)), [c[0] for c in cases], fontsize=7.5)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Synchronous frame time (ms), stage medians")
    ax.legend(ncol=4, frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, figs, "stages")


def fig_latency(T, figs):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for mode, marker in zip(COLOR, "os^"):
        ks = [k for k in (1, 2, 3) if get(T, mode=mode, inflight=k)]
        v = [get(T, mode=mode, inflight=k) for k in ks]
        ax.plot([s["fps"] for s in v], [s["latency"] for s in v], marker=marker,
                color=COLOR[mode], lw=1.4, ms=5, label=LABEL[mode])
        for k, s in zip(ks, v):
            ax.annotate(f"K={k}", (s["fps"], s["latency"]), fontsize=6.5, xytext=(3, 3),
                        textcoords="offset points")
    ax.set_xlabel("Throughput (frames/s)")
    ax.set_ylim(bottom=0)
    style(ax, "Median latency (ms)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, figs, "latency")


def load_ppm(path):
    with open(path, "rb") as f:
        f.readline()
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), np.uint8).reshape(h, w, 3)


def fig_quality(figs):
    d = RESULTS / "figure_frames"
    names = [("reference", "Reference (16 spp)"), ("bilinear", "Bilinear"),
             ("fsr1_dgpu", "FSR 1, D-GPU"), ("fsr1_igpu", "FSR 1, I-GPU")]
    if not all((d / f"{n}.ppm").exists() for n, _ in names):
        return
    imgs = [load_ppm(d / f"{n}.ppm") for n, _ in names]
    h, w = imgs[0].shape[:2]
    # Crop the 320x200 window with the most detail in the reference.
    grad = np.abs(np.diff(imgs[0].astype(float).mean(2), axis=1))
    best = max(((grad[y:y + 200, x:x + 320].sum(), x, y)
                for y in range(0, h - 200, 100) for x in range(0, w - 321, 160)))
    _, x, y = best
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 1.35),
                             gridspec_kw={"width_ratios": [1.78 / 1.6, 1, 1, 1, 1]})
    axes[0].imshow(imgs[0])
    axes[0].add_patch(plt.Rectangle((x, y), 320, 200, fill=False, ec="#ec4647", lw=1))
    axes[0].set_title("Test scene", fontsize=7)
    for ax, im, (_, title) in zip(axes[1:], imgs, names):
        ax.imshow(im[y:y + 200, x:x + 320], interpolation="nearest")
        ax.set_title(title, fontsize=7)
    for ax in axes:
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04)
    save(fig, figs, "quality")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RESULTS / "raw")
    ap.add_argument("--paper", type=Path, default=PAPER,
                    help="where generated/ and figures/ go")
    ap.add_argument("--summary", type=Path, default=RESULTS / "summary.csv")
    a = ap.parse_args()
    gen, figs = a.paper / "generated", a.paper / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    T, failed = load(a.raw)
    metrics = [k for k in next(iter(T.values())) if k != "_runs"]
    with open(a.summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(KEYS + metrics)
        for key, s in sorted(T.items()):
            w.writerow(key.split("_") + [f"{s[m]:.4f}" for m in metrics])
    tables(T, gen)
    quality_table(gen)
    fig_resolution(T, figs)
    fig_sweeps(T, figs)
    fig_stages(T, figs)
    fig_latency(T, figs)
    fig_quality(figs)
    print(f"{len(T)} configurations, {len(failed)} failed runs")
    for f_ in failed:
        print("  FAILED", *f_)


if __name__ == "__main__":
    main()
