#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
compute_alpha.py  (increment — 自由边界 / open boundary)

从 aggregate_increment_msd.py 输出的 MSD_confined_M*_p*.txt 文件批量计算
因果（causal）alpha_eff(t)，逐文件输出 *_alpha_all.txt。

用法示例：
    python compute_alpha.py "MSD_confined_M*_p*.txt"
    python compute_alpha.py "MSD_confined_M200_p*.txt" --out_dir alpha_results

算法要点：
  · 因果（后向）滑动窗口：只用 [t/10^Δ, t] 内的点，不看"未来"，减少前移。
  · 对 log(MSD) 做因果预平滑，降低原始曲线的噪声。
  · alpha(t) 使用变化因果平滑：早期用较大窗口，晚期用较小窗口。
  · 去掉早期点数不足的高噪区域（MIN_POINTS + MIN_EXTRA_POINTS）。
  · 可选 tri-cube 加权最小二乘（WLS），中心点权重大，边缘权重小。

输入文件格式（两列，aggregate_increment_msd.py 生成）：
    # t  MSD_all    (t are log-sampled)
    1.234567e+00  5.678901e-01
    ...

输出文件格式：
    {原文件名}_alpha_all.txt  （两列：t_eff   alpha_eff）
"""

import argparse
import glob
import os

import numpy as np


# ================= 用户可调参数 =================
# log10(t) 上窗口半宽 Δ；因果窗口为 [t/10^Δ, t]
WINDOW_DECADES = 0.3       # 建议 0.1~0.3

# 窗口内至少多少个点才做拟合
MIN_POINTS = 8             # 建议 5~10

# 对 log10(MSD) 做因果预平滑的窗口长度（1 = 不预平滑）
PRE_SMOOTH_LY = 3          # 建议 3~4

# alpha(t) 的变化因果平滑窗口
ALPHA_SMOOTH_K_MIN = 2     # 晚期最小窗口
ALPHA_SMOOTH_K_MAX = 6     # 早期最大窗口

# 去掉最早若干估计点（高噪声区），实际阈值 ≈ MIN_POINTS + MIN_EXTRA_POINTS
MIN_EXTRA_POINTS = 3

# 是否使用 tri-cube 加权回归（True=WLS，False=OLS）
USE_WEIGHTED_FIT = True


# =============== 因果平滑：后向移动平均 ===============
def causal_moving_average(arr, k):
    """
    每个点取最近 k 个有限值的均值（只用过去与当前）。
    窗口内无有限值则返回 NaN。
    """
    if k <= 1:
        return arr.copy()
    out = np.full_like(arr, np.nan, dtype=np.float64)
    n = arr.size
    for i in range(n):
        left = max(0, i - k + 1)
        window = arr[left:i + 1]
        wfinite = np.isfinite(window)
        if np.any(wfinite):
            out[i] = np.mean(window[wfinite])
    return out


# =============== alpha(t) 的变化因果平滑 ===============
def causal_moving_average_variable(alpha, t, k_min=2, k_max=6):
    """
    因果平滑：早期用 k_max，晚期用 k_min，中间线性插值。
    """
    n = alpha.size
    out = np.full_like(alpha, np.nan, dtype=np.float64)
    if n == 0:
        return out
    t_min, t_max = t[0], (t[-1] if t[-1] > t[0] else t[0])
    for i in range(n):
        frac = (t[i] - t_min) / (t_max - t_min) if t_max > t_min else 1.0
        k = int(round(k_max - frac * (k_max - k_min)))
        k = max(k_min, min(k_max, k))
        left = max(0, i - k + 1)
        window = alpha[left:i + 1]
        wfinite = np.isfinite(window)
        if np.any(wfinite):
            out[i] = np.mean(window[wfinite])
    return out


# =============== 核心：因果局部 log-log 斜率 ===============
def local_log_slope_causal(time, msd,
                            window_decades=WINDOW_DECADES,
                            min_points=MIN_POINTS,
                            use_weighted_fit=USE_WEIGHTED_FIT):
    """
    输入 MSD 曲线 (time, msd)，输出 (t_eff, alpha_eff)。
    因果窗口 [t/10^Δ, t]，不使用未来数据；
    可选 tri-cube WLS。
    """
    # ---- 过滤无效点 ----
    mask = (time > 0) & (msd > 0) & np.isfinite(time) & np.isfinite(msd)
    t = time[mask]
    y = msd[mask]
    if t.size < min_points:
        return np.array([]), np.array([])

    x = np.log10(t)
    ly = np.log10(y)

    # ---- 对 log(MSD) 做因果预平滑 ----
    if PRE_SMOOTH_LY > 1:
        ly = causal_moving_average(ly, PRE_SMOOTH_LY)

    n = t.size
    alpha = np.full(n, np.nan, dtype=np.float64)

    # ---- 逐点因果窗口拟合 ----
    for i in range(n):
        xc = x[i]
        w = (x >= xc - window_decades) & (x <= xc)  # 因果：不超过当前点
        m_pts = np.count_nonzero(w)
        if m_pts < min_points:
            continue

        xw = x[w]
        yw = ly[w]

        if use_weighted_fit:
            dist = np.abs(xw - xc)
            maxd = max(dist.max(), 1e-12)
            u = dist / maxd
            ww = (1.0 - u ** 3) ** 3      # tri-cube 核
            wsum = np.sum(ww)
            if wsum <= 0:
                continue
            mx = np.sum(ww * xw) / wsum
            my = np.sum(ww * yw) / wsum
            dx = xw - mx
            dy = yw - my
            denom = np.sum(ww * dx * dx)
        else:
            mx, my = xw.mean(), yw.mean()
            dx, dy = xw - mx, yw - my
            denom = np.sum(dx * dx)

        if denom <= 0:
            continue
        if use_weighted_fit:
            alpha[i] = np.sum(ww * dx * dy) / denom
        else:
            alpha[i] = np.sum(dx * dy) / denom

    # ---- 只保留有限值 ----
    finite = np.isfinite(alpha)
    if not np.any(finite):
        return np.array([]), np.array([])

    t_eff = t[finite]
    alpha_eff = alpha[finite]

    # ---- 去掉最早高噪区 ----
    cut = MIN_POINTS + MIN_EXTRA_POINTS - 1
    if t_eff.size <= cut:
        return np.array([]), np.array([])
    t_eff = t_eff[cut:]
    alpha_eff = alpha_eff[cut:]

    # ---- 变化因果平滑 ----
    if ALPHA_SMOOTH_K_MAX > 1 and alpha_eff.size > 0:
        alpha_eff = causal_moving_average_variable(
            alpha_eff, t_eff,
            k_min=ALPHA_SMOOTH_K_MIN,
            k_max=ALPHA_SMOOTH_K_MAX,
        )
        finite2 = np.isfinite(alpha_eff)
        if not np.any(finite2):
            return np.array([]), np.array([])
        t_eff = t_eff[finite2]
        alpha_eff = alpha_eff[finite2]

    return t_eff, alpha_eff


# =============== 主程序 ===============
def main():
    parser = argparse.ArgumentParser(
        description=(
            "从 MSD_confined_M*_p*.txt 批量计算因果 alpha_eff(t)，"
            "逐文件输出 *_alpha_all.txt。"
        )
    )
    parser.add_argument(
        "pattern",
        help="文件匹配模式，例如 'MSD_confined_M*_p*.txt'（注意用引号包住 *）",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="输出目录；默认与输入文件同目录",
    )
    args = parser.parse_args()

    file_list = sorted(glob.glob(args.pattern))
    if not file_list:
        print(f"[error] 没有找到任何文件，pattern = {args.pattern!r}")
        return

    print(f"[info] 找到 {len(file_list)} 个 MSD 文件")
    print(
        f"[info] 参数: WINDOW_DECADES={WINDOW_DECADES}, MIN_POINTS={MIN_POINTS}, "
        f"PRE_SMOOTH_LY={PRE_SMOOTH_LY}, "
        f"K_MIN={ALPHA_SMOOTH_K_MIN}, K_MAX={ALPHA_SMOOTH_K_MAX}, "
        f"MIN_EXTRA={MIN_EXTRA_POINTS}, WLS={USE_WEIGHTED_FIT}"
    )

    for path in file_list:
        print(f"\n[info] 处理: {path}")

        # ---- 读数据 ----
        try:
            data = np.loadtxt(path, comments="#")
        except Exception as e:
            print(f"[warn] 读取失败，跳过: {e}")
            continue

        if data.ndim == 1:
            data = data[None, :]
        if data.shape[1] < 2:
            print(f"[warn] 列数不足 2，跳过: {path}")
            continue

        time = data[:, 0]
        msd  = data[:, 1]

        # ---- 计算 alpha ----
        t_eff, alpha_eff = local_log_slope_causal(time, msd)
        if t_eff.size == 0:
            print("[warn] 没有足够点形成有效 alpha 估计，跳过")
            continue

        # ---- 确定输出路径 ----
        base = os.path.splitext(os.path.basename(path))[0]
        out_dir = args.out_dir if args.out_dir else (os.path.dirname(path) or ".")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{base}_alpha_all.txt")

        # ---- 写出 ----
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# alpha_eff(t) computed from {os.path.basename(path)}\n")
            f.write(f"# method: causal local log-log fit\n")
            f.write(
                f"# params: WINDOW_DECADES={WINDOW_DECADES}, MIN_POINTS={MIN_POINTS}, "
                f"PRE_SMOOTH_LY={PRE_SMOOTH_LY}, "
                f"K_MIN={ALPHA_SMOOTH_K_MIN}, K_MAX={ALPHA_SMOOTH_K_MAX}, "
                f"MIN_EXTRA={MIN_EXTRA_POINTS}, WLS={USE_WEIGHTED_FIT}\n"
            )
            f.write("# 1: t_eff   2: alpha_eff\n")
            for tt, aa in zip(t_eff, alpha_eff):
                f.write(f"{tt:.6e} {aa:.6e}\n")

        print(f"[ok] 写出 {out_path}，共 {len(t_eff)} 个点")

    print("\n[info] 全部完成。")


if __name__ == "__main__":
    main()
