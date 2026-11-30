#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
plot_alpha.py

读取 sliding.py 输出的 *_alpha_*.txt 文件，生成两类图：

1) 固定 M，看不同 p 的 alpha(t)
   输出：alpha_{type}_M{M}_allp.png

2) 固定 p，看不同 M 的 alpha(t)
   输出：alpha_{type}_p{p}_allM.png

兼容文件名示例：
    MSD_confined_M200_p0.500_alpha_all.txt
    MSD_byCluster_M500_p0.502_alpha_all.txt
    MSD_byCluster_M500_p0.502_alpha_wrapAny.txt
    MSD_pbc_M200_p0.500_alpha_all.txt

用法示例：
    python plot_alpha.py "MSD_confined_M*_p*_alpha_all.txt"
    python plot_alpha.py "MSD_confined_*_alpha_*.txt" --out_dir figs
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_file_info(path):
    """
    从 alpha 文件名中解析 M, p, alpha_type。
    """
    base = os.path.basename(path)

    m_match = re.search(r"_M(\d+)_", base)
    p_match = re.search(r"_p([0-9]+(?:\.[0-9]+)?)", base)
    type_match = re.search(r"_alpha_(\w+)\.txt$", base)

    if not m_match or not p_match or not type_match:
        return None

    return {
        "path": path,
        "M": int(m_match.group(1)),
        "p": float(p_match.group(1)),
        "alpha_type": type_match.group(1),
    }


def load_alpha_file(path):
    data = np.loadtxt(path, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    return data[:, 0], data[:, 1]


def get_distinct_colors(n):
    if n <= 10:
        return plt.cm.tab10(np.linspace(0, 1, 10))[:n]
    elif n <= 20:
        return plt.cm.tab20(np.linspace(0, 1, n))
    else:
        return plt.cm.gist_ncar(np.linspace(0, 1, n))


def safe_p_str(p):
    return ("%.3f" % p).replace(".", "p")


def plot_group_by_M(files_info, out_dir="."):
    """固定 M，看不同 p 的 alpha(t)"""
    groups = {}
    for info in files_info:
        key = (info["M"], info["alpha_type"])
        groups.setdefault(key, {})[info["p"]] = info

    for (M, atype), by_p in sorted(groups.items()):
        ps = sorted(by_p.keys())
        if len(ps) < 1:
            continue

        plt.figure(figsize=(8, 5))
        colors = get_distinct_colors(len(ps))

        for i, p in enumerate(ps):
            path = by_p[p]["path"]
            t, alpha = load_alpha_file(path)
            plt.plot(t, alpha, color=colors[i], label="p=%.3f" % p, lw=1.2)

        plt.xscale("log")
        plt.xlim(left=10)
        plt.xlabel("t")
        plt.ylabel(r"$\alpha_{\mathrm{eff}}(t)$")
        plt.title(r"$\alpha_{\mathrm{eff}}(t)$, type: %s, M=%d (all p)" % (atype, M))
        plt.legend(loc="best", fontsize=7, ncol=2)
        plt.grid(True, which="both", ls=":", alpha=0.4)
        plt.tight_layout()

        fname = os.path.join(out_dir, "alpha_%s_M%d_allp.png" % (atype, M))
        plt.savefig(fname, dpi=200)
        plt.close()
        print("[ok] 保存图: %s" % fname)


def plot_group_by_p(files_info, out_dir="."):
    """固定 p，看不同 M 的 alpha(t)"""
    groups = {}
    for info in files_info:
        key = (info["p"], info["alpha_type"])
        groups.setdefault(key, {})[info["M"]] = info

    for (p, atype), by_M in sorted(groups.items()):
        Ms = sorted(by_M.keys())
        if len(Ms) < 2:
            continue

        plt.figure(figsize=(8, 5))
        colors = get_distinct_colors(len(Ms))

        for i, M in enumerate(Ms):
            path = by_M[M]["path"]
            t, alpha = load_alpha_file(path)
            plt.plot(t, alpha, color=colors[i], label="M=%d" % M, lw=1.2)

        plt.xscale("log")
        plt.xlim(left=10)
        plt.xlabel("t")
        plt.ylabel(r"$\alpha_{\mathrm{eff}}(t)$")
        plt.title(r"$\alpha_{\mathrm{eff}}(t)$, type: %s, p=%.3f (all M)" % (atype, p))
        plt.legend(loc="best", fontsize=8)
        plt.grid(True, which="both", ls=":", alpha=0.4)
        plt.tight_layout()

        p_str = safe_p_str(p)
        fname = os.path.join(out_dir, "alpha_%s_p%s_allM.png" % (atype, p_str))
        plt.savefig(fname, dpi=200)
        plt.close()
        print("[ok] 保存图: %s" % fname)


def main():
    ap = argparse.ArgumentParser(
        description="读取 alpha_eff(t) 文件，按 M/p 分组作图"
    )
    ap.add_argument(
        "pattern",
        help="例如 'MSD_*_alpha_all.txt' 或 '*_alpha_*.txt'（注意加引号）",
    )
    ap.add_argument(
        "--out_dir",
        default=".",
        help="图片输出目录（默认当前目录）",
    )
    args = ap.parse_args()

    paths = sorted(glob.glob(args.pattern))
    if not paths:
        print("[error] 没有匹配到文件: %r" % args.pattern)
        return

    print("[info] 找到 %d 个 alpha 文件" % len(paths))

    files_info = []
    for path in paths:
        info = parse_file_info(path)
        if info is None:
            print("[warn] 跳过文件（命名不符合规则）: %s" % path)
            continue
        files_info.append(info)

    if not files_info:
        print("[error] 最终没有有效文件")
        return

    os.makedirs(args.out_dir, exist_ok=True)

    plot_group_by_M(files_info, out_dir=args.out_dir)
    plot_group_by_p(files_info, out_dir=args.out_dir)

    print("[info] 全部完成。")


if __name__ == "__main__":
    main()
