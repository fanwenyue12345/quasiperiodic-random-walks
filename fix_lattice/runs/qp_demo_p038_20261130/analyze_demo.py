#!/usr/bin/env python3
"""Reproduce QP-only MSD figures and transparent finite-window slopes.

Reads existing simulation output only. No simulation, manifest modification,
resampling, synthetic uncertainty, or square-lattice comparison is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image


BIN_DEX = 0.1
WINDOWS = (0.6, 0.8, 1.0)
MAIN_WINDOW = 0.8
MIN_BINS = 5
EXPECTED_IDS = {"qp_static", "qp_dynamic_tau1000", "qp_dynamic_tau10000"}
COLORS = {"qp_static": "#444444", "qp_dynamic_tau1000": "#346F92",
          "qp_dynamic_tau10000": "#AD6C2C"}
STYLE = {"qp_static": "-", "qp_dynamic_tau1000": "-", "qp_dynamic_tau10000": "--"}
LABELS = {"qp_static": r"Fixed bonds ($\tau$ not applicable)", "qp_dynamic_tau1000": r"$\tau=1000$",
          "qp_dynamic_tau10000": r"$\tau=10000$"}
COMMON_WINDOWS = ((10, 100), (100, 1000), (1000, 10000),
                  (10000, 100000), (100000, 300000), (300000, 1000000), (100000, 1000000))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = next(name for name in ("Times New Roman", "Times", "STIXGeneral", "DejaVu Serif")
                    if name in available)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [selected], "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 13, "axes.labelweight": "bold",
        "axes.titlesize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1.8,
        "lines.linewidth": 1.8, "axes.grid": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 1, "ytick.major.width": 1,
        "xtick.minor.width": 1, "ytick.minor.width": 1,
        "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "savefig.dpi": 600,
    })
    return selected


def log_bin(time, msd):
    """Arithmetic MSD mean in fixed log bins; geometric mean sample time.

    Every bin is left-closed/right-open, except the final bin includes its
    right edge. Empty bins are omitted. No zero-MSD datum is replaced.
    """
    positive_time = time > 0
    time, msd = time[positive_time], msd[positive_time]
    logtime = np.log10(time)
    first = int(np.floor(logtime.min() / BIN_DEX + 1e-10))
    last = int(np.ceil(logtime.max() / BIN_DEX - 1e-10))
    last = max(first + 1, last)
    indices = np.floor(logtime / BIN_DEX + 1e-10).astype(int)
    indices = np.minimum(indices, last - 1)
    rows = []
    for index in range(first, last):
        mask = indices == index
        if not mask.any():
            continue
        x = float(logtime[mask].mean())
        y = float(msd[mask].mean())
        rows.append((10**x, y, int(mask.sum()), index * BIN_DEX,
                     (index + 1) * BIN_DEX, float(time[mask].min()), float(time[mask].max())))
    return np.asarray(rows, dtype=float)


def local_slopes(binned, width):
    """OLS slope of log10(MSD) vs log10(time), using full symmetric windows.

    The window must lie within the observed binned center domain. Its fit
    requires at least MIN_BINS positive-MSD bins. RMSE is descriptive only.
    """
    valid = binned[:, 1] > 0
    x = np.log10(binned[valid, 0])
    y = np.log10(binned[valid, 1])
    rows = []
    for center in x:
        lo, hi = center - width / 2, center + width / 2
        if lo < x.min() - 1e-10 or hi > x.max() + 1e-10:
            continue
        mask = (x >= lo - 1e-10) & (x <= hi + 1e-10)
        if mask.sum() < MIN_BINS:
            continue
        xx, yy = x[mask], y[mask]
        centered = xx - xx.mean()
        slope = float(np.dot(centered, yy - yy.mean()) / np.dot(centered, centered))
        intercept = float(yy.mean() - slope * xx.mean())
        rmse = float(np.sqrt(np.mean((yy - (slope * xx + intercept))**2)))
        rows.append((10**center, slope, rmse, int(mask.sum()), width,
                     10**lo, 10**hi, 10**xx.min(), 10**xx.max(), intercept))
    return np.asarray(rows, dtype=float).reshape(-1, 10)


def range_stats(values):
    if len(values) == 0:
        return None
    return {"min": float(np.min(values)), "median": float(np.median(values)),
            "max": float(np.max(values)), "count": int(len(values))}


def case_summary(case):
    alpha = case["slopes"][MAIN_WINDOW]
    binned = case["binned"]
    windows = []
    for low, high in COMMON_WINDOWS:
        bm = (binned[:, 0] >= low) & (binned[:, 0] < high)
        am = (alpha[:, 0] >= low) & (alpha[:, 0] < high)
        windows.append({"time_window": [low, high], "bounds": "left closed, right open",
                        "binned_msd": range_stats(binned[bm, 1]),
                        "alpha_0.8dex": range_stats(alpha[am, 1]),
                        "alpha_actual_center_range": range_stats(alpha[am, 0])})
    return {"id": case["id"], "observable": case["observable"], "tau": case["tau"],
            "source": str(case["output"]), "source_sha256": case["actual_sha256"],
            "raw_rows": len(case["raw"]), "positive_time_rows": int((case["raw"][:, 0] > 0).sum()),
            "nonpositive_msd_rows": int((case["raw"][:, 1] <= 0).sum()),
            "bin_count": len(binned), "alpha_count": len(alpha),
            "alpha_time_domain": [float(alpha[0, 0]), float(alpha[-1, 0])],
            "raw_last_sample": case["raw"][-1, :2].tolist(),
            "alpha_range": range_stats(alpha[:, 1]), "common_time_windows": windows,
            "sensitivity": {f"{width:.1f}_dex": {
                "alpha_range": range_stats(values[:, 1]),
                "center_domain": [float(values[0, 0]), float(values[-1, 0])],
                "median_log10_fit_rmse": float(np.median(values[:, 2]))}
                for width, values in case["slopes"].items()}}


def format_axis(axis, alpha=False):
    axis.set_xscale("log")
    axis.set_xlim(1, 1e6)
    axis.set_xticks([1, 100, 10000, 1000000])
    axis.tick_params(which="both", top=False, right=False)
    if alpha:
        axis.axhline(0, color="0.62", linewidth=1.0, linestyle=":", zorder=0)
        axis.axhline(1, color="0.62", linewidth=1.0, linestyle=":", zorder=0)
    else:
        axis.set_yscale("log")
    for spine in axis.spines.values():
        spine.set_linewidth(1.8)


def save_figure(fig, path):
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
    with Image.open(path) as img:
        return {"path": str(path), "pixels": list(img.size), "dpi": list(img.info.get("dpi", ())),
                "width_compensation_s": 1.0}


def make_main(cases, directory):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.7), sharex="col")
    max_msd = max(c["raw"][:, 1].max() for c in cases)
    all_alpha = np.concatenate([c["slopes"][MAIN_WINDOW][:, 1] for c in cases])
    limits = (min(-0.12, all_alpha.min() - 0.08), max(1.22, all_alpha.max() + 0.22))
    for case in cases:
        col = 0 if case["model"] == "static" else 1
        color, style = COLORS[case["id"]], STYLE[case["id"]]
        raw, binned, alpha = case["raw"], case["binned"], case["slopes"][MAIN_WINDOW]
        positive = (raw[:, 0] > 0) & (raw[:, 1] > 0)
        axes[0, col].plot(raw[positive, 0], raw[positive, 1], color=color, alpha=0.20,
                          linestyle=style, linewidth=1.8)
        axes[0, col].plot(binned[:, 0], binned[:, 1], color=color, linestyle=style,
                          label=LABELS[case["id"]], linewidth=1.8)
        axes[1, col].plot(alpha[:, 0], alpha[:, 1], color=color, linestyle=style,
                          label=LABELS[case["id"]], linewidth=1.8)
    for col in range(2):
        format_axis(axes[0, col])
        format_axis(axes[1, col], alpha=True)
        axes[0, col].set_ylim(0.75, max_msd * 1.35)
        axes[1, col].set_ylim(*limits)
        axes[0, col].legend(loc="upper left")
        axes[1, col].legend(loc="upper right", ncol=2, handlelength=2.0)
        axes[1, col].set_ylabel(r"$\alpha_{\rm eff}$")
    axes[0, 0].set_title("(a) Static: increment MSD", loc="left", pad=8)
    axes[0, 1].set_title("(b) Dynamic: ensemble MSD", loc="left", pad=8)
    axes[1, 0].set_title("(c) Static: finite-window slope", loc="left", pad=8)
    axes[1, 1].set_title("(d) Dynamic: finite-window slope", loc="left", pad=8)
    axes[0, 0].set_ylabel(r"$M_{\rm inc}(\Delta t)$")
    axes[0, 1].set_ylabel(r"$M_{\rm E}(t)$")
    axes[1, 0].set_xlabel(r"Lag $\Delta t$ (walker steps)")
    axes[1, 1].set_xlabel(r"Time $t$ (walker steps)")
    fig.suptitle(r"Circular quasiperiodic patch: $p=0.38$, 64 walkers, $T=10^6$", y=0.985, fontsize=13)
    fig.text(0.5, 0.023, "One topology, one run per condition. Pale: raw MSD; dark: 0.1 dex bin means.\n"
             r"$\alpha_{\rm eff}$: 0.8 dex local log--log slope; no uncertainty bands.",
             ha="center", va="bottom", fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.155, hspace=0.29, wspace=0.30)
    return save_figure(fig, directory / "qp_msd_alpha.png")


def make_sensitivity(cases, directory):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    styles = {0.6: ":", 0.8: "-", 1.0: "--"}
    values = np.concatenate([a[:, 1] for c in cases for a in c["slopes"].values()])
    limits = (min(-0.12, values.min() - 0.08), max(1.08, values.max() + 0.08))
    titles = ("(a) Static: increment MSD", r"(b) Dynamic: $\tau=1000$", r"(c) Dynamic: $\tau=10000$")
    for axis, case, title in zip(axes, cases, titles):
        for width in WINDOWS:
            data = case["slopes"][width]
            axis.plot(data[:, 0], data[:, 1], color=COLORS[case["id"]], linestyle=styles[width],
                      label=f"{width:.1f} dex", linewidth=1.8)
        format_axis(axis, alpha=True)
        axis.set_ylim(*limits)
        axis.set_title(title, loc="left", pad=9)
        axis.set_xlabel(r"Lag $\Delta t$ (steps)" if case["model"] == "static" else r"Time $t$ (steps)")
        axis.legend(loc="upper left", ncol=3, handlelength=1.6, columnspacing=0.8)
    axes[0].set_ylabel(r"$\alpha_{\rm eff}$")
    fig.suptitle("Sensitivity to the log-time regression window (p=0.38)", y=0.98, fontsize=13)
    fig.text(0.5, 0.022, "Same data and 0.1 dex bins; full symmetric windows only. Window sensitivity is not a confidence interval.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.22, wspace=0.13)
    return save_figure(fig, directory / "alpha_window_sensitivity.png")


def figure_contract(base, cases):
    sources = "\n".join(f"  {c['id']}: {c['output']}\n    sha256={c['actual_sha256']}" for c in cases)
    return f"""圆形准周期格点 demo：图像与数据约定

问题：固定随机键与缓慢更新随机键的位移尺度如何随时间变化？局部有效斜率对平滑窗口是否敏感？
数据：manifest.json 中 geometry == qp 的三组；同一有限圆形QP拓扑；p=0.38，T=10^6，64粒子，单run。
动态 gamma=1，tau=1000/10000；静态一份键占据实现。未纳入任何square结果。
原始文件：
{sources}

观测量：静态 M_inc(dt)=mean_[walker,k] |r((k+1)dt)-r(k dt)|^2，使用不重叠区间；
动态 M_E(t)=mean_walker |r(t)-r(0)|^2。所有动态walker共享同一网络历史。
静态文件自带的error列没有用于本图，也没有解释为独立样本误差；只使用前两列。
横轴：静态为滞后dt，动态为从初始时刻起的t；单位均是每个walker一次步进机会。
MSD纵轴：平方位移，以源图坐标的长度平方计；log-log显示。有限边界，不做PBC展开。
曲线：灰色固定键；蓝色实线tau=1000；棕色虚线tau=10000；各图颜色固定。
淡线是原始MSD，深线是0.1 dex对数时间箱的MSD算术均值；无外推、无单调化。

分箱：在log10(t)上用0.1等宽箱，左闭右开，最后一箱包括右端点；空箱略去。
箱的横坐标 t_j=10^mean(log10(t_i))，纵坐标 M_j=mean(M_i)。保存每箱原始时刻数。
t=0从对数坐标中排除；不向零MSD添加epsilon。均值非正的箱仅不进入斜率拟合。

有效斜率：理论定义 alpha=d ln M/d ln t；图中是有限窗口估计，不是精确导数。
令x_j=log10(t_j)，y_j=log10(M_j)。在每个中心x0的[x0-W/2,x0+W/2]内，
对y=a+alpha*x做等权OLS；alpha=sum[(x-xbar)(y-ybar)]/sum[(x-xbar)^2]。
主图W=0.8 dex；敏感性图W=0.6、0.8、1.0 dex，线型依次为点线、实线、虚线。
窗口必须完全位于已观测分箱中心的域内，且至少5个正MSD箱；边缘不做单边拟合、不外推。
输出的RMSE=sqrt(mean[(y-a-alpha*x)^2])，单位log10(MSD)，仅描述拟合残差。
导出alpha表同时给出窗口边界、实际拟合点范围、箱数、截距；不是置信区间。
alpha保留负值及大于1的值；参考水平线为0与1。图像不会将负斜率裁为0。

物理含义：alpha接近1表示该时间窗口近似线性MSD增长；接近0表示该窗口增长变慢/趋平台。
有限圆上位移有界，平台可源于有限尺寸；静态还受固定连通分支约束。
64粒子的单run EMSD可能回落，局部负alpha可来自波动，不能据此声明新的负扩散指数。
静态增量MSD与动态EMSD的起点平均不同，曲线差异不能全部归因为键更新。
p=0.38是本次参数选择，不是已验证的QP渗流阈值。

限制：单拓扑单run没有拓扑/独立网络历史重复；相邻时刻数据相关，动态粒子共享网络历史。
更密集时间采样、分箱和更长轨迹不会自动提供更多独立run。未绘制SEM或置信带。
回归RMSE、窗口敏感性、曲线波动均不能冒充统计误差；本结果支持演示趋势，不支持普适指数测量。
长滞后静态增量的区间数减少，均值也会更不稳定；应结合原始曲线检查。

复现：/Users/fanwenyue/opt/miniconda3/bin/python {base / 'analyze_demo.py'}
输出：figures/qp_msd_alpha.png；figures/alpha_window_sensitivity.png；derived中的分箱和斜率表；analysis_summary.json。
图像：PNG，600 dpi，serif/STIX数学字体，1.8 pt数据线及坐标框，无网格；宽度补偿s=1。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    base = args.base.resolve()
    manifest = json.loads((base / "manifest.json").read_text())
    cases = [dict(c) for c in manifest["cases"] if c["geometry"] == "qp"]
    if {c["id"] for c in cases} != EXPECTED_IDS or len(cases) != 3:
        raise ValueError("Expected exactly the three authorized QP cases")
    cases.sort(key=lambda c: (c["model"] != "static", c["tau"] or 0))
    derived, figures = base / "derived", base / "figures"
    derived.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    for case in cases:
        if case.get("exit_code") != 0:
            raise ValueError(f"Simulation did not complete: {case['id']}")
        case["actual_sha256"] = sha256(case["output"])
        if case["actual_sha256"] != case["output_sha256"]:
            raise ValueError(f"Raw output hash mismatch: {case['id']}")
        case["raw"] = np.loadtxt(case["output"])
        raw = case["raw"]
        if not np.isfinite(raw[:, :2]).all() or (np.diff(raw[:, 0]) <= 0).any() or (raw[:, 1] < 0).any():
            raise ValueError(f"Invalid input measurements: {case['id']}")
        if raw[-1, 0] != manifest["steps"]:
            raise ValueError(f"Incomplete time domain: {case['id']}")
        case["binned"] = log_bin(raw[:, 0], raw[:, 1])
        np.savetxt(derived / f"{case['id']}_logbins.txt", case["binned"], fmt="%.12e",
                   header="t_geomean msd_arithmetic_mean n_samples log10_bin_left log10_bin_right t_min t_max\n"
                          "0.1 dex; final bin includes right boundary; n_samples is not an independent-sample count")
        case["slopes"] = {}
        for width in WINDOWS:
            alpha = local_slopes(case["binned"], width)
            if not len(alpha):
                raise ValueError(f"No valid slope windows: {case['id']}")
            case["slopes"][width] = alpha
            np.savetxt(derived / f"{case['id']}_alpha_{width:.1f}dex.txt", alpha, fmt="%.12e",
                       header="t_center alpha rmse_log10_msd n_bins window_dex window_t_low window_t_high fit_t_min fit_t_max intercept_log10\n"
                              "Full symmetric windows; >=5 bins; RMSE and window sensitivity are not confidence intervals")
    font = configure_style()
    exported = [make_main(cases, figures), make_sensitivity(cases, figures)]
    summary = {"scope": "Only circular quasiperiodic topology; no square comparison", "manifest": str(base / "manifest.json"),
               "qp_sha256": manifest["qp_sha256"], "particles": manifest["particles"], "steps": manifest["steps"],
               "p": manifest["p"], "gamma": manifest["gamma"], "bin_dex": BIN_DEX,
               "main_alpha_window_dex": MAIN_WINDOW, "sensitivity_windows_dex": WINDOWS,
               "minimum_bins_per_alpha": MIN_BINS, "uncertainty_bands": False,
               "limits": ["Single topology and one run per condition", "Correlated sample times and shared dynamic network history",
                          "Static increment MSD and dynamic EMSD have different origin averages", "p=0.38 is not an established QP critical point",
                          "Finite circular patch can saturate", "Window sensitivity is not a confidence interval"],
               "font": font, "figures": exported, "cases": [case_summary(c) for c in cases]}
    (base / "analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (base / "figure_contract.txt").write_text(figure_contract(base, cases))
    print(json.dumps({"cases": [c["id"] for c in cases], "figures": exported,
                      "summary": str(base / "analysis_summary.json"), "font": font}, indent=2))


if __name__ == "__main__":
    main()
