#!/usr/bin/env python3
"""
aggregate_plot_gs_reflect_v2.py  (v3 — directional Gs_x / Gs_y, reflect BC)

读取 lattice_increment 产生的 .gs_x.dat 和 .gs_y.dat 文件
（gs_mode=directional，bin 覆盖有符号范围 [-dmax, +dmax)）。

反射边界遍历极限（t→∞）：
  gs_per_site_x(x, t) → 1/M
  gs_per_site_y(y, t) → 1/N

用法：
  python increment/aggregate_plot_gs_reflect_v2.py \\
      "runs/sweep_reflect/*.gs_x.dat" --outdir runs/post_gs_ref
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
from collections import defaultdict
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

BOUNDARY_LABEL = "REFLECT"
DEFAULT_PATTERN = "runs/sweep_reflect/*.gs_x.dat"


# ─────────────────────────── CLI ────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="聚合并绘制方向性 Gs_x/Gs_y（反射边界）"
    )
    p.add_argument("pattern", nargs="?", default=DEFAULT_PATTERN,
                   help="*.gs_x.dat 文件的 glob 模式（*.gs_y.dat 自动配对查找）")
    p.add_argument("--outdir", default="runs/post_gs_ref")
    p.add_argument("--max-plot-lags", type=int, default=0,
                   help="绘图最大 lag 数（0=不限）")
    p.add_argument("--clean-window", type=int, default=3,
                   help="对数空间滑动平均窗口宽度（平滑曲线用）")
    p.add_argument("--plot-lag-min", type=int, default=1)
    p.add_argument("--plot-lag-max", type=int, default=100_000_000)
    p.add_argument("--plot-lag-step", type=int, default=3,
                   help="每隔多少个 lag 取一条曲线绘图")
    p.add_argument("--shell-sample-origins", type=int, default=500,
                   help="计算 1D shell area 时均匀采样的起点数")
    p.add_argument("--plot-plateau", action="store_true", default=True,
                   help="在图上叠加遍历极限平台线 1/M 或 1/N")
    return p.parse_args()


# ─────────────────────────── 文件名解析 ────────────────────────────

def group_stem_from_path(path: str) -> str:
    """从文件路径提取组名（去掉方向后缀和批次编号）。"""
    base = os.path.basename(path)
    for sfx in (".gs_x.dat", ".gs_y.dat", ".gs.dat"):
        if base.endswith(sfx):
            base = base[: -len(sfx)]
            break
    else:
        base = os.path.splitext(base)[0]
    base = re.sub(r"_\d+$", "", base)
    base = re.sub(r"-batch\d+$", "", base)
    return base


def parse_group_meta(stem: str) -> Dict:
    meta: Dict = {"stem": stem, "boundary": BOUNDARY_LABEL}
    m_L = re.search(r"-L(\d+)", stem)
    m_p = re.search(r"-p([0-9.]+)", stem)
    if m_L:
        meta["L"] = int(m_L.group(1))
        meta["box_m"] = int(m_L.group(1))
        meta["box_n"] = int(m_L.group(1))
    if m_p:
        meta["p_raw"] = m_p.group(1)
        meta["p"] = float(m_p.group(1))
    return meta


# ─────────────────────────── 1D shell area（反射边界） ────────────────────────────

def compute_shell_areas_1d_reflect(
        edges: np.ndarray, box_size: int, n_sample: int = 500
) -> np.ndarray:
    """
    计算每个有符号 bin [edges[b], edges[b+1]) 中，
    从随机起点 c0 ∈ [0, box_size-1] 可达的整数位移 d 的期望个数。
    有效范围：-c0 ≤ d ≤ box_size-1-c0。

    反射边界遍历极限下，shell_area[b] 近似于三角分布：
      (box_size - |d_center|) / box_size × bin_width
    """
    n_bins = len(edges) - 1
    if n_bins <= 0 or box_size <= 0:
        return np.zeros(max(n_bins, 0))
    bin_width = float(edges[-1] - edges[0]) / n_bins
    all_d = np.arange(int(np.floor(edges[0])), int(np.ceil(edges[-1])) + 1)
    rng = np.random.default_rng(42)
    origins = rng.integers(0, box_size, n_sample)
    shell = np.zeros(n_bins)
    for c0 in origins:
        valid = all_d[(all_d >= -int(c0)) & (all_d <= box_size - 1 - int(c0))]
        in_range = valid[(valid >= edges[0]) & (valid < edges[-1])]
        if len(in_range) == 0:
            continue
        bins = np.floor((in_range.astype(float) - edges[0]) / bin_width).astype(int)
        bins = np.clip(bins, 0, n_bins - 1)
        shell += np.bincount(bins, minlength=n_bins).astype(float)
    shell /= n_sample
    return shell


# ─────────────────────────── 文件读取 ────────────────────────────

def read_one_gs_file(path: str) -> Dict[int, dict]:
    """
    读取一个 .gs_x.dat 或 .gs_y.dat 文件。
    返回 {lag: {centers, edge_lo, edge_hi, counts, n_origins, msd_sum_weighted}}。
    列格式：lag_time bin_center bin_edge_lo bin_edge_hi raw_count prob_mass
            gs_per_site cumulative_prob n_origins msd_direct msd_from_gs
    """
    out: Dict[int, dict] = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            lag = int(parts[0])
            center = float(parts[1])
            lo = float(parts[2])
            hi = float(parts[3])
            cnt = float(parts[4])
            # col 8 = n_origins, col 9 = msd_direct（单分量 MSD）
            if len(parts) >= 11:
                n_orig = int(parts[8])
                msd_d = float(parts[9])
            else:
                n_orig = int(parts[5]) if len(parts) > 5 else 0
                msd_d = 0.0
            if lag not in out:
                out[lag] = {
                    "centers": [], "edge_lo": [], "edge_hi": [], "counts": [],
                    "n_origins": n_orig,
                    "msd_sum_weighted": msd_d * n_orig,
                }
            out[lag]["centers"].append(center)
            out[lag]["edge_lo"].append(lo)
            out[lag]["edge_hi"].append(hi)
            out[lag]["counts"].append(cnt)
    return out


# ─────────────────────────── 聚合（单方向） ────────────────────────────

def aggregate_direction(
        paths: List[str],
        reflect: bool,
        box_size: int,
        n_sample: int = 500,
) -> Dict[int, dict]:
    """聚合同一方向（x 或 y）的多个批次文件。"""
    merged: Dict[int, dict] = {}
    for p in sorted(paths):
        one = read_one_gs_file(p)
        for lag, info in one.items():
            if lag not in merged:
                merged[lag] = {
                    "centers": np.asarray(info["centers"], float),
                    "edge_lo": np.asarray(info["edge_lo"], float),
                    "edge_hi": np.asarray(info["edge_hi"], float),
                    "counts": np.asarray(info["counts"], float),
                    "n_origins": info["n_origins"],
                    "msd_sum_weighted": info["msd_sum_weighted"],
                }
            else:
                merged[lag]["counts"] += np.asarray(info["counts"], float)
                merged[lag]["n_origins"] += info["n_origins"]
                merged[lag]["msd_sum_weighted"] += info["msd_sum_weighted"]

    if not merged:
        return {}

    # 从第一个 lag 的 bin 边重建完整 edges 数组
    first = next(iter(merged.values()))
    edges = np.concatenate([first["edge_lo"][:1], first["edge_hi"]])

    # 计算 1D shell area
    if reflect:
        shell = compute_shell_areas_1d_reflect(edges, box_size, n_sample)
    else:
        # 周期边界：每个 bin 内整数位移数近似等于 bin_width
        bin_width = float(edges[-1] - edges[0]) / (len(edges) - 1)
        shell = np.full(len(edges) - 1, bin_width)
    shell_safe = np.where(shell > 0, shell, 1e-30)

    out: Dict[int, dict] = {}
    for lag, d in merged.items():
        n_orig = d["n_origins"]
        total = float(np.sum(d["counts"]))
        prob = d["counts"] / total if total > 0 else np.zeros_like(d["counts"])
        gs_per_site = prob / shell_safe
        cum = np.cumsum(prob)
        msd_direct = d["msd_sum_weighted"] / n_orig if n_orig > 0 else float("nan")
        # bin-center 近似的 MSD（单分量）
        msd_from_gs = float(np.sum(prob * d["centers"] ** 2))
        out[lag] = {
            "centers": d["centers"],
            "edge_lo": d["edge_lo"],
            "edge_hi": d["edge_hi"],
            "counts": d["counts"],
            "prob_mass": prob,
            "shell_area": shell,
            "gs_per_site": gs_per_site,
            "cumulative": cum,
            "norm": float(np.sum(prob)),
            "n_origins": n_orig,
            "msd_direct": msd_direct,
            "msd_from_gs": msd_from_gs,
        }
    return out


# ─────────────────────────── 输出 ────────────────────────────

def write_stats(
        path: str, agg: Dict[int, dict], direction: str,
        meta: Dict, src_files: List[str]
) -> None:
    box_size = int(meta.get("box_m" if direction == "x" else "box_n", 0))
    plateau = 1.0 / box_size if box_size > 0 else float("nan")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Aggregated Gs_{direction} statistics (reflect BC, directional)\n")
        f.write(f"# direction={direction}\n")
        f.write(f"# boundary={meta['boundary']}\n")
        f.write(f"# stem={meta['stem']}\n")
        f.write(f"# source_files={len(src_files)}\n")
        f.write(f"# ergodic_plateau_per_site = 1/{box_size} = {plateau:.6e}\n")
        f.write(
            "# columns: lag_time bin_center bin_edge_lo bin_edge_hi raw_count"
            " prob_mass shell_area gs_per_site cumulative_prob n_origins"
            " msd_direct msd_from_gs\n"
        )
        for lag in sorted(agg):
            d = agg[lag]
            for i in range(len(d["counts"])):
                f.write(
                    f"{lag} {d['centers'][i]:.9e} {d['edge_lo'][i]:.9e}"
                    f" {d['edge_hi'][i]:.9e} {d['counts'][i]:.9e}"
                    f" {d['prob_mass'][i]:.12e} {d['shell_area'][i]:.9e}"
                    f" {d['gs_per_site'][i]:.12e} {d['cumulative'][i]:.12e}"
                    f" {d['n_origins']} {d['msd_direct']:.12e}"
                    f" {d['msd_from_gs']:.12e}\n"
                )


def write_summary(
        path: str, agg_x: Dict[int, dict], agg_y: Dict[int, dict], meta: Dict
) -> None:
    box_m = int(meta.get("box_m", 0))
    box_n = int(meta.get("box_n", 0))
    plateau_x = 1.0 / box_m if box_m > 0 else float("nan")
    plateau_y = 1.0 / box_n if box_n > 0 else float("nan")
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            f"# ergodic plateau: gs_per_site_x → 1/{box_m} = {plateau_x:.6e},"
            f"  gs_per_site_y → 1/{box_n} = {plateau_y:.6e}\n"
        )
        f.write(
            "# lag_time  n_origins_x  norm_x  msd_x_direct  msd_x_fromGs"
            "  n_origins_y  norm_y  msd_y_direct  msd_y_fromGs\n"
        )
        all_lags = sorted(set(list(agg_x.keys()) + list(agg_y.keys())))
        for lag in all_lags:
            dx = agg_x.get(lag)
            dy = agg_y.get(lag)
            nx = dx["n_origins"] if dx else 0
            ny = dy["n_origins"] if dy else 0
            norm_x  = dx["norm"]       if dx else float("nan")
            norm_y  = dy["norm"]       if dy else float("nan")
            mdx     = dx["msd_direct"] if dx else float("nan")
            mdg_x   = dx["msd_from_gs"] if dx else float("nan")
            mdy     = dy["msd_direct"] if dy else float("nan")
            mdg_y   = dy["msd_from_gs"] if dy else float("nan")
            f.write(
                f"{lag}  {nx}  {norm_x:.12e}  {mdx:.12e}  {mdg_x:.12e}"
                f"  {ny}  {norm_y:.12e}  {mdy:.12e}  {mdg_y:.12e}\n"
            )


# ─────────────────────────── 绘图辅助 ────────────────────────────

def smooth_curve(xv: np.ndarray, gv: np.ndarray, window: int) -> tuple:
    """对 log(g) 做移动平均平滑，保留非零点。"""
    mask = gv > 0
    x1, g1 = xv[mask], gv[mask]
    if len(x1) < 3 or window <= 1:
        return x1, g1
    order = np.argsort(x1)
    x1, g1 = x1[order], g1[order]
    log_g = np.log10(g1)
    half = max(1, window // 2)
    log_g2 = np.convolve(log_g, np.ones(2 * half + 1) / (2 * half + 1), mode="same")
    return x1, np.power(10.0, log_g2)


def select_log_spaced_lags(lags: List[int], n: int) -> List[int]:
    if not lags or n <= 0:
        return []
    lags = sorted(set(lags))
    if len(lags) <= n:
        return lags
    targets = np.exp(np.linspace(np.log(lags[0]), np.log(lags[-1]), n))
    chosen = {min(lags, key=lambda x: abs(x - t)) for t in targets}
    return sorted(chosen)


def select_lags_for_plot(available: List[int], args: argparse.Namespace) -> List[int]:
    lags = sorted(
        x for x in set(int(v) for v in available)
        if args.plot_lag_min <= x <= args.plot_lag_max
    )
    lags = lags[:: max(1, args.plot_lag_step)]
    if args.max_plot_lags > 0 and len(lags) > args.max_plot_lags:
        lags = select_log_spaced_lags(lags, args.max_plot_lags)
    return lags


def plot_group(
        agg_x: Dict[int, dict], agg_y: Dict[int, dict],
        meta: Dict, out_prefix: str, args: argparse.Namespace
) -> None:
    box_m = int(meta.get("box_m", 0))
    box_n = int(meta.get("box_n", 0))
    plateau_x = 1.0 / box_m if box_m > 0 else None
    plateau_y = 1.0 / box_n if box_n > 0 else None

    all_lags = sorted(set(list(agg_x.keys()) + list(agg_y.keys())))
    lags = select_lags_for_plot(all_lags, args)
    if not lags:
        return
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(lags), 2)))

    # ── 合图：x 和 y 并排 semilogy ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    for ax, (agg, direction, plateau, box_size) in zip(
        axes,
        [
            (agg_x, "x", plateau_x, box_m),
            (agg_y, "y", plateau_y, box_n),
        ],
    ):
        for c, lag in zip(colors, lags):
            d = agg.get(lag)
            if d is None:
                continue
            xv, gv = smooth_curve(d["centers"], d["gs_per_site"], args.clean_window)
            if len(xv) > 1:
                ax.semilogy(xv, gv, lw=1.5, color=c, label=f"t={lag}")
        if args.plot_plateau and plateau is not None:
            ax.axhline(
                plateau, ls="--", color="k", lw=1.0, alpha=0.6,
                label=f"1/{box_size}={plateau:.2e}",
            )
        ax.set_title(
            f"$G_s^{{{direction}}}(\\Delta {direction},t)$ | {meta['stem']}"
        )
        ax.set_xlabel(f"displacement $\\Delta {direction}$")
        ax.set_ylabel(f"$G_s^{{{direction}}}$ [1/site]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, title="lag time", loc="best", ncol=2)
    fig.suptitle(f"{BOUNDARY_LABEL} BC — directional Gs", y=1.01)
    fig.tight_layout()
    fig.savefig(out_prefix + "_gs_xy_semilogy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── 单方向 semilogy 图 ──
    for agg, direction, plateau, box_size in [
        (agg_x, "x", plateau_x, box_m),
        (agg_y, "y", plateau_y, box_n),
    ]:
        if not agg:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        for c, lag in zip(colors, lags):
            d = agg.get(lag)
            if d is None:
                continue
            xv, gv = smooth_curve(d["centers"], d["gs_per_site"], args.clean_window)
            if len(xv) > 1:
                ax.semilogy(xv, gv, lw=1.5, color=c, label=f"t={lag}")
        if args.plot_plateau and plateau is not None:
            ax.axhline(
                plateau, ls="--", color="k", lw=1.0, alpha=0.6,
                label=f"1/{box_size}={plateau:.2e}",
            )
        ax.set_title(
            f"$G_s^{{{direction}}}(\\Delta {direction},t)$ ({BOUNDARY_LABEL}) | {meta['stem']}"
        )
        ax.set_xlabel(f"displacement $\\Delta {direction}$")
        ax.set_ylabel(f"$G_s^{{{direction}}}(\\Delta {direction},t)$ [1/site]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, title="lag time", loc="best", ncol=2)
        fig.tight_layout()
        fig.savefig(f"{out_prefix}_gs_{direction}_semilogy.png", dpi=220)
        plt.close(fig)

    # ── MSD（各分量）vs lag 双对数图 ──
    if agg_x and agg_y:
        lags_msd = sorted(set(agg_x.keys()) & set(agg_y.keys()))
        if lags_msd:
            msd_x = [agg_x[l]["msd_direct"] for l in lags_msd]
            msd_y = [agg_y[l]["msd_direct"] for l in lags_msd]
            msd_total = [mx + my for mx, my in zip(msd_x, msd_y)]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.loglog(lags_msd, msd_x,     "b-o", ms=3, lw=1.5, label="$\\langle (\\Delta x)^2 \\rangle$")
            ax.loglog(lags_msd, msd_y,     "r-s", ms=3, lw=1.5, label="$\\langle (\\Delta y)^2 \\rangle$")
            ax.loglog(lags_msd, msd_total, "k-^", ms=3, lw=1.5, alpha=0.7,
                      label="$\\langle r^2 \\rangle = \\langle (\\Delta x)^2 \\rangle + \\langle (\\Delta y)^2 \\rangle$")
            ax.set_title(f"component MSD vs lag | {meta['stem']}")
            ax.set_xlabel("lag time $t$")
            ax.set_ylabel("MSD")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=9)
            fig.tight_layout()
            fig.savefig(out_prefix + "_msd_components.png", dpi=220)
            plt.close(fig)


# ─────────────────────────── main ────────────────────────────

def main() -> int:
    args = parse_args()
    # 查找所有 *.gs_x.dat 文件
    x_files = sorted(glob.glob(args.pattern))
    if not x_files:
        print(f"[error] no files matched: {args.pattern}")
        return 1

    os.makedirs(args.outdir, exist_ok=True)
    txt_dir = os.path.join(args.outdir, "tables")
    fig_dir = os.path.join(args.outdir, "plots")
    os.makedirs(txt_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 按组名分组
    groups_x: Dict[str, List[str]] = defaultdict(list)
    for f in x_files:
        groups_x[group_stem_from_path(f)].append(f)

    print(
        f"[info] {BOUNDARY_LABEL} directional Gs,"
        f" x-files={len(x_files)}, groups={len(groups_x)}"
    )

    for stem in sorted(groups_x.keys()):
        src_x = sorted(groups_x[stem])
        meta = parse_group_meta(stem)
        box_m = int(meta.get("box_m", meta.get("L", 0)))
        box_n = int(meta.get("box_n", meta.get("L", 0)))
        if box_m <= 0 or box_n <= 0:
            print(f"[warn] {stem}: cannot infer box size from filename; skipping")
            continue

        # 自动配对对应的 y 文件
        src_y = [
            f.replace(".gs_x.dat", ".gs_y.dat")
            for f in src_x
            if os.path.exists(f.replace(".gs_x.dat", ".gs_y.dat"))
        ]
        if not src_y:
            print(f"[warn] {stem}: no .gs_y.dat files found; x direction only")

        agg_x = aggregate_direction(
            src_x, reflect=True, box_size=box_m,
            n_sample=args.shell_sample_origins
        )
        agg_y = (
            aggregate_direction(
                src_y, reflect=True, box_size=box_n,
                n_sample=args.shell_sample_origins
            )
            if src_y else {}
        )

        if not agg_x:
            print(f"[warn] {stem}: empty aggregation; skipping")
            continue

        # 写统计文件
        write_stats(
            os.path.join(txt_dir, f"{stem}.Gs_x_stats.txt"),
            agg_x, "x", meta, src_x,
        )
        if agg_y:
            write_stats(
                os.path.join(txt_dir, f"{stem}.Gs_y_stats.txt"),
                agg_y, "y", meta, src_y,
            )
        write_summary(
            os.path.join(txt_dir, f"{stem}.Gs_summary.txt"),
            agg_x, agg_y, meta,
        )
        plot_group(agg_x, agg_y, meta, os.path.join(fig_dir, stem), args)
        print(
            f"[ok] {stem}: x_files={len(src_x)}, y_files={len(src_y)},"
            f" lags={len(agg_x)}, box={box_m}×{box_n}"
        )

    print(f"[done] outputs in: {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
