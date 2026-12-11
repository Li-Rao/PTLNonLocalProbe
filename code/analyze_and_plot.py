"""
Analyze saved NPZ data, export CSV summary tables, and plot Figs. 2-5.

Run from the repository root:
    python code/analyze_and_plot.py
"""

import csv
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

from exact_qfi import BETAS, ETAS, MAIN_SIZES, build_probes, param_tag, probe_weights


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "figures")

DT = 0.0125
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def load_npz(N, alpha):
    path = os.path.join(RAW_DIR, f"N{N:03d}_alpha{param_tag(alpha)}.npz")
    with np.load(path, allow_pickle=False) as d:
        return {
            "times": d["times"].astype(float),
            "qfi": d["qfi"].astype(float),
            "phi": d["phi"].astype(float),
            "probe_ids": [str(x) for x in d["probe_ids"].tolist()],
        }


def uniform_indices(times, t_max=4.0):
    # Indices of the uniform grid t_j = j * 0.0125 on [0, t_max]
    n_steps = int(round(t_max / DT))
    idxs = []
    for k in range(n_steps + 1):
        hit = np.flatnonzero(np.isclose(times, k * DT, rtol=0.0, atol=1e-11))
        idxs.append(int(hit[0]))
    return np.array(idxs, dtype=int)


def select_peak(times, qfi, pos_idx):
    # Discrete peak-selection rule (Eq. 57 & Appendix C):
    # after an initial decline, find the first 3 consecutive rises -> start at j_s = i + 1;
    # accept the interior max on [j_s, M] if r(t*) >= 1.10 * r(t_s).
    t = times[pos_idx]
    f = qfi[pos_idx]
    r = f / t
    dr = np.diff(r)

    seen_drop = False
    start = None
    for i in range(len(dr)):
        if dr[i] < 0:
            seen_drop = True
        if seen_drop and i + 3 <= len(dr) and np.all(dr[i : i + 3] > 0):
            start = i + 1
            break

    if start is None or start >= len(r) - 1:
        return {"accepted": False, "status": "no_rise", "rebound": None,
                "t_star": None, "F_star": None, "rate_star": None, "cand_t": None}

    j = start + int(np.argmax(r[start:]))
    rebound = float(r[j] / r[start])
    if j == len(r) - 1:
        return {"accepted": False, "status": "right_boundary", "rebound": rebound,
                "t_star": None, "F_star": None, "rate_star": None, "cand_t": float(t[j])}
    if rebound < 1.10:
        return {"accepted": False, "status": "below_10pct", "rebound": rebound,
                "t_star": None, "F_star": None, "rate_star": None, "cand_t": float(t[j])}

    return {"accepted": True, "status": "accepted", "rebound": rebound,
            "t_star": float(t[j]), "F_star": float(f[j]), "rate_star": float(r[j]), "cand_t": float(t[j])}


def fit_delta(ns, rates):
    # Log-log linear fit: log(I_Q(t*)/t*) = b + (1 + Delta_opt) log(N)
    x = np.log(np.asarray(ns, dtype=float))
    y = np.log(np.asarray(rates, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept
    r2 = 1.0 - np.sum((y - y_fit) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return float(slope - 1.0), float(intercept), float(r2)


def halfstep_check(times, qfi, t_star, rate_star):
    # Check relative rate gain at half-step offsets t* +/- 0.00625
    best = rate_star
    for dt_off in (-0.5 * DT, 0.5 * DT):
        hit = np.flatnonzero(np.isclose(times, t_star + dt_off, rtol=0.0, atol=1e-11))
        if len(hit) == 1:
            best = max(best, float(qfi[hit[0]] / times[hit[0]]))
    return (best / rate_star) - 1.0


def save_csv(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            out = {}
            for k in cols:
                v = row.get(k)
                if v is None:
                    out[k] = ""
                elif isinstance(v, bool):
                    out[k] = int(v)
                elif isinstance(v, float):
                    out[k] = f"{v:.12g}"
                else:
                    out[k] = v
            w.writerow(out)


# ----------------------------------------------------------------------
# Step 1: Peak selection, scaling fits (Table I), and CSV export
# ----------------------------------------------------------------------

def run_analysis():
    peak_rows = []
    weight_rows = []
    max_hs = 0.0

    for N in MAIN_SIZES:
        data = load_npz(N, 0.5)
        times = data["times"]
        grid4 = uniform_indices(times, 4.0)
        probes = build_probes(N)

        for p_idx, p in enumerate(probes):
            w = probe_weights(N, p)
            weight_rows.append({
                "N": N, "probe_id": p["id"], "family": p["family"],
                "param": p["param"], "R0": p["R0"],
                "w_N": w["w_N"], "W": w["W"], "Q_g": w["Q_g"],
                "F0": w["F0"], "F_prod": w["F_prod"],
            })

            f_curve = data["qfi"][:, p_idx]
            sel = select_peak(times, f_curve, grid4[1:])
            hs = halfstep_check(times, f_curve, sel["t_star"], sel["rate_star"]) if sel["accepted"] else None
            if hs is not None:
                max_hs = max(max_hs, hs)

            w_n = w["w_N"]
            norm_rate = (sel["rate_star"] / (w_n ** 2)) if (sel["accepted"] and w_n) else None
            peak_rows.append({
                "N": N, "probe_id": p["id"], "family": p["family"],
                "param": p["param"], "R0": p["R0"], "w_N": w_n,
                "accepted": sel["accepted"], "status": sel["status"],
                "rebound_ratio": sel["rebound"],
                "t_star": sel["t_star"], "F_star": sel["F_star"],
                "rate_star": sel["rate_star"], "normalized_rate_star": norm_rate,
                "halfstep_rel_gain": hs,
            })

    # Fit bare and w_N-normalized exponents (Table I)
    fit_rows = []
    probe_ids = [p["id"] for p in build_probes(MAIN_SIZES[0])]
    for pid in probe_ids:
        acc = [r for r in peak_rows if r["probe_id"] == pid and r["accepted"]]
        ns = [r["N"] for r in acc]
        bare_rates = [r["rate_star"] for r in acc]
        delta_b, b_b, r2_b = fit_delta(ns, bare_rates)

        row = {
            "probe_id": pid, "family": acc[0]["family"], "param": acc[0]["param"],
            "sizes": ",".join(map(str, ns)),
            "bare_Delta_opt": delta_b, "bare_R2": r2_b,
            "norm_Delta_opt": None, "norm_R2": None,
        }
        if pid != "local":
            norm_rates = [r["normalized_rate_star"] for r in acc]
            delta_n, b_n, r2_n = fit_delta(ns, norm_rates)
            row["norm_Delta_opt"] = delta_n
            row["norm_R2"] = r2_n
        fit_rows.append(row)

    # Matched 5-size local baseline (N >= 80) for comparing with beta = 0
    loc80 = [r for r in peak_rows if r["probe_id"] == "local" and r["N"] >= 80]
    delta_loc5, _, r2_loc5 = fit_delta([r["N"] for r in loc80], [r["rate_star"] for r in loc80])
    fit_rows.append({
        "probe_id": "local_N80_200", "family": "local", "param": None,
        "sizes": "80,100,120,160,200",
        "bare_Delta_opt": delta_loc5, "bare_R2": r2_loc5,
        "norm_Delta_opt": None, "norm_R2": None,
    })

    # High-alpha diagnostics at N = 80 (Sec. VI)
    high_rows = []
    for alpha in (1.5, 2.5, 3.5):
        data = load_npz(80, alpha)
        times = data["times"]
        pos = np.flatnonzero(times > 0)
        for p_idx, p in enumerate(build_probes(80)):
            f_curve = data["qfi"][:, p_idx]
            sel = select_peak(times, f_curve, pos)
            high_rows.append({
                "N": 80, "alpha": alpha, "probe_id": p["id"], "family": p["family"],
                "param": p["param"], "accepted": sel["accepted"], "status": sel["status"],
                "candidate_time": sel["cand_t"], "rebound_ratio": sel["rebound"],
                "t_star": sel["t_star"], "max_qfi_per_spin": float(np.max(f_curve) / 80.0),
            })

    save_csv(os.path.join(PROC_DIR, "probe_weights.csv"), weight_rows,
             ["N", "probe_id", "family", "param", "R0", "w_N", "W", "Q_g", "F0", "F_prod"])
    save_csv(os.path.join(PROC_DIR, "selected_peaks.csv"), peak_rows,
             ["N", "probe_id", "family", "param", "R0", "w_N", "accepted", "status",
              "rebound_ratio", "t_star", "F_star", "rate_star", "normalized_rate_star", "halfstep_rel_gain"])
    save_csv(os.path.join(PROC_DIR, "scaling_exponents.csv"), fit_rows,
             ["probe_id", "family", "param", "sizes", "bare_Delta_opt", "bare_R2", "norm_Delta_opt", "norm_R2"])
    save_csv(os.path.join(PROC_DIR, "high_alpha_peaks.csv"), high_rows,
             ["N", "alpha", "probe_id", "family", "param", "accepted", "status",
              "candidate_time", "rebound_ratio", "t_star", "max_qfi_per_spin"])

    print(f"Accepted peaks (alpha=0.5): {sum(r['accepted'] for r in peak_rows)}/{len(peak_rows)}")
    print(f"Max half-step relative rate increase: {max_hs:.3e}\n")
    print(f"{'Probe':<18s} {'Bare Delta_opt':>15s} {'Norm Delta_opt':>15s}")
    for r in fit_rows:
        b = f"{r['bare_Delta_opt']:.3f}"
        n = f"{r['norm_Delta_opt']:.3f}" if r["norm_Delta_opt"] is not None else "---"
        print(f"{r['probe_id']:<18s} {b:>15s} {n:>15s}")

    return peak_rows, fit_rows


# ----------------------------------------------------------------------
# Step 2: Plot manuscript figures (Figs. 2-5)
# ----------------------------------------------------------------------

def setup_plot_style():
    use_tex = shutil.which("latex") is not None
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif",
        "axes.unicode_minus": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "text.usetex": use_tex,
        "font.serif": ["Computer Modern Roman"] if use_tex else ["DejaVu Serif"],
    })
    if not use_tex:
        plt.rcParams["mathtext.fontset"] = "cm"
    return use_tex


def label_for(pid, family, param, use_tex):
    if pid == "local":
        return r"\textsc{Local probe}" if use_tex else "LOCAL PROBE"
    sym = r"\eta" if family == "powerlaw" else r"\beta"
    if family == "powerlaw" and np.isclose(param, 2.0):
        val = "2.0"
    elif family == "cutoff" and np.isclose(param, 0.0):
        val = "0"
    elif family == "cutoff" and np.isclose(param, 1.0):
        val = "1.0"
    else:
        val = f"{param:g}"
    return rf"${sym} = {val}$"


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved figures/{name}.pdf and .png")


def plot_four_panel(family, peak_rows, fit_rows, use_tex):
    is_pl = (family == "powerlaw")
    title = "Power-law" if is_pl else "Truncated"
    sym = r"\eta" if is_pl else r"\beta"
    params = ETAS if is_pl else BETAS
    pids = ["local"] + [f"{family}_{'eta' if is_pl else 'beta'}{param_tag(x)}" for x in params]
    pvals = [None] + list(params)

    d80 = load_npz(80, 0.5)
    grid = uniform_indices(d80["times"], 4.0)
    t = d80["times"][grid]
    pos = t >= DT - 1e-11

    peak_map = {(r["N"], r["probe_id"]): r for r in peak_rows}
    fit_map = {r["probe_id"]: r for r in fit_rows}

    fig, axes = plt.subplots(1, 4, figsize=(23.8, 4.35))
    fig.subplots_adjust(wspace=0.22, top=0.81)
    handles, labels = [], []

    for i, (pid, pv) in enumerate(zip(pids, pvals)):
        col = d80["probe_ids"].index(pid)
        c = COLORS[i]
        lbl = label_for(pid, family, pv, use_tex)
        f = d80["qfi"][grid, col]

        line, = axes[0].plot(t, f / 80.0, color=c, lw=2.2, label=lbl)
        handles.append(line)
        labels.append(lbl)
        axes[1].plot(t[pos], f[pos] / (80.0 * t[pos]), color=c, lw=2.2)

        r80 = peak_map[(80, pid)]
        if r80["accepted"]:
            axes[0].plot(r80["t_star"], r80["F_star"] / 80.0, "o", ms=6.2, color=c, zorder=5)
            axes[1].plot(r80["t_star"], r80["rate_star"] / 80.0, "o", ms=6.2, color=c, zorder=5)

        ns = [n for n in MAIN_SIZES if peak_map[(n, pid)]["accepted"]]
        rs = [peak_map[(n, pid)]["rate_star"] for n in ns]
        axes[2].plot(ns, rs, "--" if pid == "local" else "-", color=c, lw=2.2)
        axes[2].plot(ns, rs, "o", ms=6.2, color=c, zorder=5)

    for ax, tag, ylab in [(axes[0], "a", r"$\mathcal{I}_Q / N$"), (axes[1], "b", r"$\mathcal{I}_Q / (N t)$")]:
        ax.set_xlim(0, 4)
        ax.set_yscale("log")
        ax.set_xlabel(r"$t$", fontsize=17)
        ax.set_ylabel(ylab, fontsize=17)
        ax.set_title(rf"({tag}) {title}: $\alpha = 0.5, N = 80$", fontsize=19, pad=8)
        ax.grid(alpha=0.25)

    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlim(40 / 1.08, 200 * 1.08)
    axes[2].xaxis.set_major_locator(FixedLocator([40, 80, 120, 200]))
    axes[2].xaxis.set_major_formatter(FixedFormatter(["40", "80", "120", "200"]))
    axes[2].xaxis.set_minor_locator(FixedLocator([60, 100, 160]))
    axes[2].xaxis.set_minor_formatter(FixedFormatter([r"$6\times 10^1$", "", ""]))
    axes[2].set_xlabel(r"$N$", fontsize=17)
    axes[2].set_ylabel(r"$\mathcal{I}_Q(t_\ast) / t_\ast$", fontsize=17)
    axes[2].set_title(rf"(c) {title}: $\alpha = 0.5$", fontsize=19, pad=8)
    axes[2].grid(alpha=0.25, which="both")

    ys = [fit_map[pid]["bare_Delta_opt"] for pid in pids[1:]]
    loc_d = fit_map["local"]["bare_Delta_opt"]
    plbl = (r"\textsc{Power-law probe}" if is_pl else r"\textsc{Truncated probe}") if use_tex else title.upper() + " PROBE"
    blbl = r"\textsc{Local baseline}" if use_tex else "LOCAL BASELINE"
    axes[3].plot(params, ys, "-o", color=COLORS[0], lw=2.2, ms=7.0, label=plbl)
    axes[3].axhline(loc_d, ls="--", color="k", lw=2.2, label=blbl)
    pad = 0.04 * (max(params) - min(params))
    axes[3].set_xlim(min(params) - pad, max(params) + pad)
    axes[3].set_xlabel(rf"${sym}$", fontsize=17)
    axes[3].set_ylabel(r"$\Delta_{\mathrm{opt}}$", fontsize=17)
    axes[3].set_title(rf"(d) {title}: $\alpha = 0.5$", fontsize=19, pad=8)
    axes[3].grid(alpha=0.25)
    axes[3].legend(loc="upper right" if is_pl else "upper left", fontsize=11.5)

    for ax in axes:
        ax.tick_params(labelsize=15, which="both")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=7, frameon=False, fontsize=15.5, columnspacing=1.5, handlelength=2.2)
    save_fig(fig, "powerlaw_alphaless1" if is_pl else "truncated_alphaless1")


def plot_alpha15(use_tex):
    d = load_npz(80, 1.5)
    t = d["times"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    specs = [("powerlaw", "Power-law", [0.2, 0.8, 1.6]), ("cutoff", "Truncated", [0.0, 0.6, 1.0])]

    for k, (fam, title, ps) in enumerate(specs):
        ax = axes[k]
        pids = ["local"] + [f"{fam}_{'eta' if fam == 'powerlaw' else 'beta'}{param_tag(x)}" for x in ps]
        for i, (pid, pv) in enumerate(zip(pids, [None] + ps)):
            col = d["probe_ids"].index(pid)
            ax.plot(t, d["qfi"][:, col] / 80.0, color=COLORS[i], lw=2.2, label=label_for(pid, fam, pv, use_tex))
        ax.set_xlim(0, 4)
        ax.set_xlabel(r"$t$", fontsize=17)
        ax.set_ylabel(r"$\mathcal{I}_Q / N$", fontsize=17)
        ax.set_title(rf"({chr(97 + k)}) {title}: $\alpha = 1.5, N = 80$", fontsize=19, pad=8)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=11.5)
        ax.tick_params(labelsize=15)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "alpha_gt_1_representative")


def plot_alpha_scan(use_tex):
    alphas = [0.5, 1.5, 2.5, 3.5]
    pids = ["local"] + [f"powerlaw_eta{param_tag(e)}" for e in ETAS]
    pvals = [None] + list(ETAS)

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8))
    handles, labels = [], []
    for p_idx, (ax, alpha) in enumerate(zip(axes.ravel(), alphas)):
        d = load_npz(80, alpha)
        t = d["times"]
        for i, (pid, pv) in enumerate(zip(pids, pvals)):
            col = d["probe_ids"].index(pid)
            lbl = (r"\textsc{Local probe}" if use_tex else "LOCAL PROBE") if pid == "local" else rf"$\eta = {pv:g}$"
            line, = ax.plot(t, d["qfi"][:, col] / 80.0, color=COLORS[i], lw=1.7, label=lbl)
            if p_idx == 0:
                handles.append(line)
                labels.append(lbl)
        ax.set_xlim(0, 4)
        ax.set_xlabel(r"$t$", fontsize=14)
        ax.set_ylabel(r"$\mathcal{I}_Q / N$", fontsize=14)
        ax.set_title(rf"$\alpha = {alpha:g},\ N = 80$", fontsize=15, pad=6)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)

    fig.tight_layout(rect=(0, 0, 1, 0.87), h_pad=1.3, w_pad=1.4)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=4, frameon=False, fontsize=12.5, columnspacing=1.4)
    save_fig(fig, "powerlaw_alpha_scan")


if __name__ == "__main__":
    peaks, fits = run_analysis()
    print()
    use_tex = setup_plot_style()
    plot_four_panel("powerlaw", peaks, fits, use_tex)
    plot_four_panel("cutoff", peaks, fits, use_tex)
    plot_alpha15(use_tex)
    plot_alpha_scan(use_tex)
