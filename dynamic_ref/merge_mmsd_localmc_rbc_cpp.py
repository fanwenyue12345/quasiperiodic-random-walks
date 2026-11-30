#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
merge_mmsd_localmc_rbc_cpp.py

自动扫描输出目录，将所有 _run*.txt 文件按参数分组合并取平均（反射边界 RBC）。
无需手动维护参数列表，新增任何参数组合后直接运行即可。

用法:
  python merge_mmsd_localmc_rbc_cpp.py                        # 合并 EMSD（默认）
  python merge_mmsd_localmc_rbc_cpp.py --mode mmsd            # 合并 MMSD
  python merge_mmsd_localmc_rbc_cpp.py --runs-dir DIR         # 指定输出根目录
  python merge_mmsd_localmc_rbc_cpp.py --keep                 # 合并后保留原始 run 文件

--runs-dir 默认为 outputs_dynamic_mu；提交脚本会把实际的 RUNS_DIR 传进来，
因此即使输出目录改名（如 outputs_dynamic_mu500800）也能正确扫描。
"""

from __future__ import print_function, division
import os
import re
import sys
import numpy as np
from collections import defaultdict

# ======================================================================
# 全局选项（可通过命令行覆盖）
# ======================================================================
DELETE_RUN_FILES = True   # 默认合并后删除 run 文件；传 --keep 可保留

# 模式: 'emsd' 或 'mmsd'
MODE = 'emsd'
if '--mode' in sys.argv:
    idx = sys.argv.index('--mode')
    if idx + 1 < len(sys.argv):
        MODE = sys.argv[idx + 1].lower()

if '--keep' in sys.argv:
    DELETE_RUN_FILES = False

# 输出根目录：默认 outputs_dynamic_mu，可用 --runs-dir 覆盖
RUNS_DIR = "outputs_dynamic_mu"
if '--runs-dir' in sys.argv:
    idx = sys.argv.index('--runs-dir')
    if idx + 1 < len(sys.argv):
        RUNS_DIR = sys.argv[idx + 1]

if MODE == 'mmsd':
    DATA_DIR = os.path.join(RUNS_DIR, "mmsd_all_localmc_rbc")
    FILE_PREFIX = "MMSD_localmc_rbc"
    # MMSD run 文件名格式: MMSD_localmc_rbc_M{m}_p{p}_mode{mode}_tau{tau}_gamma{g}_run{nn}.txt
    RUN_PATTERN = re.compile(
        r'^MMSD_localmc_rbc_M(\d+)_p([\d.]+)_mode(\w+)_tau(\d+)_gamma([\d.]+)_run(\d+)\.txt$'
    )
else:
    DATA_DIR = os.path.join(RUNS_DIR, "emsd_all_localmc_rbc")
    FILE_PREFIX = "EMSD_localmc_rbc"
    # EMSD run 文件名格式: EMSD_localmc_rbc_M{m}_p{p}_mode{mode}_tau{tau}_gamma{g}_run{nn}.txt
    RUN_PATTERN = re.compile(
        r'^EMSD_localmc_rbc_M(\d+)_p([\d.]+)_mode(\w+)_tau(\d+)_gamma([\d.]+)_run(\d+)\.txt$'
    )


# ======================================================================
def load_run_file(fname):
    """读取单 run MSD 文件，返回 (times, msd_values) 或 None。"""
    try:
        data = np.loadtxt(fname, comments='#')
    except Exception as e:
        print("[warn] read error {}: {}".format(fname, e))
        return None
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 2:
        print("[warn] bad format (< 2 columns): {}".format(fname))
        return None
    return data[:, 0].astype(np.int64), data[:, 1]


def load_mmsd_run(fname):
    """读取单 run MMSD 文件，返回 (lag_times, msd_values, n_origins_array) 或 None。"""
    try:
        data = np.loadtxt(fname, comments='#')
    except Exception as e:
        print("[warn] read error {}: {}".format(fname, e))
        return None
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 2:
        print("[warn] bad format (< 2 columns): {}".format(fname))
        return None
    lag_times  = data[:, 0].astype(np.int64)
    msd_values = data[:, 1]
    n_origins  = data[:, 2].astype(np.int64) if data.shape[1] >= 3 \
                 else np.ones(len(lag_times), dtype=np.int64)
    return lag_times, msd_values, n_origins


# ======================================================================
def scan_groups():
    """
    扫描 DATA_DIR，找出所有 _run*.txt 文件，按参数分组。
    返回 dict: key=(m, p_str, mode_name, tau, gamma_str) -> list of (run_idx, filepath)
    """
    if not os.path.isdir(DATA_DIR):
        print("[error] 目录不存在: {}".format(DATA_DIR))
        return {}

    groups = defaultdict(list)
    for fname in sorted(os.listdir(DATA_DIR)):
        m = RUN_PATTERN.match(fname)
        if m:
            key = (m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))
            run_idx = int(m.group(6))
            groups[key].append((run_idx, os.path.join(DATA_DIR, fname)))
    return groups


def merge_one(key, run_files):
    """合并一组 run 文件。"""
    m_str, p_str, mode_name, tau_str, gamma_str = key
    all_msd = []
    times = None
    all_norigins = []  # 仅 mmsd 模式使用

    for run_idx, fpath in sorted(run_files):
        result = load_run_file(fpath)
        if result is None:
            continue
        t, msd = result
        if times is None:
            times = t
        elif not np.array_equal(t, times):
            print("[warn] time column mismatch in {}; skipping".format(fpath))
            continue
        all_msd.append(msd)
        if MODE == 'mmsd':
            r2 = load_mmsd_run(fpath)
            if r2 is not None:
                all_norigins.append(r2[2])

    if len(all_msd) == 0:
        print("[skip] M={}, p={}, mode={}, tau={}: no valid run files"
              .format(m_str, p_str, mode_name, tau_str))
        return

    n_runs  = len(all_msd)
    msd_arr = np.array(all_msd)
    msd_avg = msd_arr.mean(axis=0)
    msd_sem = (msd_arr.std(axis=0, ddof=1) / np.sqrt(n_runs)) if n_runs > 1 \
              else np.zeros(msd_arr.shape[1])

    out_fname = os.path.join(
        DATA_DIR,
        "{}_M{}_p{}_mode{}_tau{}_gamma{}.txt"
        .format(FILE_PREFIX, m_str, p_str, mode_name, tau_str, gamma_str)
    )

    if MODE == 'mmsd':
        if len(all_norigins) == n_runs:
            norigs_mean = np.array(all_norigins).mean(axis=0)
        else:
            norigs_mean = np.ones(len(times))
        out_data = np.column_stack([times, msd_avg, msd_sem, norigs_mean,
                                    np.full(len(times), n_runs, dtype=np.int64)])
        header = ("# lag_time  msd_avg  msd_sem  n_origins_mean  n_runs\n"
                  "# Multi-origin time-average MSD; dynamic mu-model, RBC, LOCAL MC (C++ build)\n"
                  "# M={}, p_target={}, mode={}, tau_update={}, gamma={}, merged_from={} runs"
                  .format(m_str, p_str, mode_name, tau_str, gamma_str, n_runs))
        np.savetxt(out_fname, out_data, header=header, comments='',
                   fmt=['%12d', '%.12e', '%.12e', '%.2f', '%d'])
    else:
        out_data = np.column_stack([times, msd_avg, msd_sem,
                                    np.full(len(times), n_runs, dtype=np.int64)])
        header = ("# t  msd_avg  msd_sem  n_runs\n"
                  "# Ensemble MSD (single origin t=0); dynamic mu-model, RBC, LOCAL MC (C++ build)\n"
                  "# M={}, p_target={}, mode={}, tau_update={}, gamma={}, merged_from={} runs"
                  .format(m_str, p_str, mode_name, tau_str, gamma_str, n_runs))
        np.savetxt(out_fname, out_data, header=header, comments='',
                   fmt=['%12d', '%.12e', '%.12e', '%d'])

    print("[done] M={}, p={}, mode={}, tau={}: merged {} runs -> {}"
          .format(m_str, p_str, mode_name, tau_str, n_runs, out_fname))

    if DELETE_RUN_FILES:
        deleted = 0
        for _, fpath in run_files:
            if os.path.isfile(fpath):
                os.remove(fpath)
                deleted += 1
        print("[clean] deleted {} run files".format(deleted))


def main():
    print("== 自动扫描并合并 C++ localmc_rbc run 文件 (mode: {}) ==".format(MODE.upper()))
    print("== 扫描目录: {} ==".format(DATA_DIR))

    groups = scan_groups()
    if not groups:
        print("[warn] 未找到任何 run 文件，退出。")
        return

    print("[info] 找到 {} 个参数组合".format(len(groups)))
    for key, run_files in sorted(groups.items()):
        merge_one(key, run_files)

    print("== All done ==")


if __name__ == "__main__":
    main()
