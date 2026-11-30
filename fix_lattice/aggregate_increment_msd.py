#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
aggregate_increment_msd.py
python aggregate_increment_msd.py "increment/*.dat" --outdir post_msd_increment --cleanup-all
python aggregate_increment_msd.py "runs/increment800/*.dat" --outdir post_msd_increment800 --cleanup-dat
功能：
1. 读取 pattern 匹配到的 walker 级 .dat 文件
2. 对每个固定 (M, p, latticeID) 的所有 walker 做平均
3. 再对每个固定 (M, p) 的所有 lattice 平均
4. 输出最终 txt：
             MSD_confined_M{M}_p{p:.3f}.txt
5. 可选保留每个 lattice 的平均结果
6. 可选清理本次 pattern 命中的中间文件和对应日志

说明：
- 这里只平均 .dat 文件中的第二列 msd
- 忽略原 .dat 中第三列 error
- 支持 ref-sweepLP-L{L}-p{p}_{batch}.dat；方向性 .gs_x/.gs_y.dat 不参与 MSD 合并
- 清理只针对成功参与本次合并的文件，读取失败的文件保留
- 共享文件（.ini/.edgelist/.out/.err）只有在某个晶格的所有 walker
    都被本次 pattern 覆盖时才会删除，避免误删别的批次数据
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np


# ------------------------------------------------------------
# 文件名解析
# 期待格式：
#   lattice-200-200-0.5-7-123.dat
# 对应：
#   prefix   m   n   p    latticeID walkerID
# ------------------------------------------------------------
FILENAME_RE = re.compile(
    r"""
    ^(?P<prefix>.+)-                # 前缀，如 lattice
    (?P<m>\d+)-                     # m
    (?P<n>\d+)-                     # n
    (?P<p>[-+0-9.eE]+)-             # p
    (?P<lattice>\d+)-               # lattice id
    (?P<walker>\d+)                 # walker id
    \.dat$                          # suffix
    """,
    re.VERBOSE,
)

# ------------------------------------------------------------
# Batch 文件名解析（新版多晶格多walker模式）
# 期待格式：
#   inc-lattice-200-200-0.500-batch1.dat
# 对应：
#   prefix   m   n   p    batchID
# ------------------------------------------------------------
BATCH_FILENAME_RE = re.compile(
    r"""
    ^(?P<prefix>.+)-                # 前缀
    (?P<m>\d+)-                     # m
    (?P<n>\d+)-                     # n
    (?P<p>[-+0-9.eE]+)-             # p
    batch(?P<batch>\d+)             # batch id
    \.dat$                          # suffix
    """,
    re.VERBOSE,
)

SWEEP_FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)-L(?P<m>\d+)-p(?P<p>[-+0-9.eE]+)_(?P<batch>\d+)\.dat$"
)

HEADER_LINE = "# t  MSD_all    (t are log-sampled)"


def parse_batch_filename(path: str):
    base = os.path.basename(path)
    m = BATCH_FILENAME_RE.match(base)
    if not m:
        m = SWEEP_FILENAME_RE.match(base)
    if not m:
        return None
    return {
        "prefix": m.group("prefix"),
        "M": int(m.group("m")),
        "N": int(m.groupdict().get("n", m.group("m"))),
        "p_raw": m.group("p"),
        "p": float(m.group("p")),
        "batch": int(m.group("batch")),
        "path": path,
        "directory": os.path.dirname(path) or ".",
    }


def parse_filename(path: str):
    base = os.path.basename(path)
    m = FILENAME_RE.match(base)
    if not m:
        return None

    stem = os.path.splitext(base)[0]
    walker = m.group("walker")
    job_stem = stem[: -(len(walker) + 1)]

    return {
        "prefix": m.group("prefix"),
        "M": int(m.group("m")),
        "N": int(m.group("n")),
        "p_raw": m.group("p"),
        "p": float(m.group("p")),
        "lattice": int(m.group("lattice")),
        "walker": int(m.group("walker")),
        "path": path,
        "directory": os.path.dirname(path) or ".",
        "job_stem": job_stem,
        "job_path": os.path.join(os.path.dirname(path) or ".", job_stem),
    }


def load_dat_file(path: str):
    """
    读取 .dat 文件中的数值数据部分。
    期望数值区是三列：
        dt   msd   error
    只返回前两列：dt, msd
    """
    t_list = []
    msd_list = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                continue

            parts = s.split()
            if len(parts) < 2:
                raise ValueError(f"数据行不足两列: {path}:{line_number}")

            try:
                t = float(parts[0])
                msd = float(parts[1])
            except ValueError as e:
                raise ValueError(f"无效数值数据: {path}:{line_number}") from e

            if not np.isfinite(t) or not np.isfinite(msd):
                raise ValueError(f"时间或 MSD 包含 NaN/Inf: {path}:{line_number}")

            t_list.append(t)
            msd_list.append(msd)

    if len(t_list) == 0:
        raise ValueError(f"文件没有读到有效数值数据: {path}")

    t_arr = np.array(t_list, dtype=float)
    msd_arr = np.array(msd_list, dtype=float)
    return t_arr, msd_arr


def save_two_column_txt(path: str, t: np.ndarray, y: np.ndarray):
    arr = np.column_stack([t, y])
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{HEADER_LINE}\n")
        np.savetxt(f, arr, fmt="%.18e")


def average_curves(curves, context=""):
    """
    curves: list of (t, y)
    要求所有 t 完全一致
    """
    if not curves:
        raise ValueError(f"没有可平均的数据: {context}")

    t0 = curves[0][0]
    ys = []

    for i, (t, y) in enumerate(curves):
        if len(t) != len(t0) or not np.allclose(t, t0, rtol=0, atol=0):
            raise ValueError(
                f"时间网格不一致，无法平均: {context}\n"
                f"第 0 条和第 {i} 条曲线的 t 不一致"
            )
        ys.append(y)

    y_mean = np.mean(np.vstack(ys), axis=0)
    return t0, y_mean


def validate_final_output_groups(final_groups):
    groups_by_output = defaultdict(set)

    for (m_value, n_value, p_value) in final_groups:
        output_name = f"MSD_confined_M{m_value}_p{p_value:.3f}.txt"
        groups_by_output[output_name].add((m_value, n_value, p_value))

    conflicts = [
        (output_name, sorted(groups))
        for output_name, groups in groups_by_output.items()
        if len(groups) > 1
    ]

    if conflicts:
        messages = []
        for output_name, groups in conflicts:
            messages.append(
                f"{output_name} 同时对应多个 (M, N, p)={groups}"
            )
        raise ValueError(
            "输出文件名只包含 M 与保留三位小数的 p，以下数据会发生覆盖冲突:\n"
            + "\n".join(messages)
            + "\n请缩小 pattern，或修改输出命名规则。"
        )


def normalize_paths(paths):
    return {os.path.normpath(path) for path in paths}


def sorted_existing_paths(paths):
    return sorted(path for path in normalize_paths(paths) if os.path.exists(path))


def collect_cleanup_targets(infos):
    matched_dat_by_stem = defaultdict(set)

    for info in infos:
        matched_dat_by_stem[info["job_path"]].add(os.path.normpath(info["path"]))

    fully_matched_stems = set()
    skipped_shared_cleanup = []

    for job_path, matched_dat_paths in matched_dat_by_stem.items():
        all_dat_paths = normalize_paths(glob.glob(f"{job_path}-*.dat"))

        if all_dat_paths and all_dat_paths == matched_dat_paths:
            fully_matched_stems.add(job_path)
        else:
            skipped_shared_cleanup.append((job_path, len(matched_dat_paths), len(all_dat_paths)))

    return matched_dat_by_stem, fully_matched_stems, skipped_shared_cleanup


def build_cleanup_plan(infos, remove_dat=False, remove_logs=False, remove_shared=False):
    matched_dat_by_stem, fully_matched_stems, skipped_shared_cleanup = collect_cleanup_targets(infos)
    cleanup_plan = {
        "dat": [],
        "logs": [],
        "shared": [],
        "skipped_shared_cleanup": skipped_shared_cleanup,
    }

    matched_dat_paths = [path for paths in matched_dat_by_stem.values() for path in paths]

    if remove_dat:
        cleanup_plan["dat"] = sorted_existing_paths(matched_dat_paths)

    if remove_logs:
        log_paths = []
        for job_path in fully_matched_stems:
            log_paths.extend(glob.glob(f"{job_path}.*.out"))
            log_paths.extend(glob.glob(f"{job_path}.*.err"))
        cleanup_plan["logs"] = sorted_existing_paths(log_paths)

    if remove_shared:
        shared_paths = []

        for dat_path in matched_dat_paths:
            shared_paths.append(f"{os.path.splitext(dat_path)[0]}.ini")

        for job_path in fully_matched_stems:
            shared_paths.append(f"{job_path}.ini")
            shared_paths.append(f"{job_path}.edgelist")
        cleanup_plan["shared"] = sorted_existing_paths(shared_paths)

    return cleanup_plan


def print_cleanup_plan(cleanup_plan, dry_run=False):
    mode = "[DRY-RUN]" if dry_run else "[CLEANUP]"

    for label, paths in (
        (".dat", cleanup_plan["dat"]),
        (".out/.err", cleanup_plan["logs"]),
        (".ini/.edgelist", cleanup_plan["shared"]),
    ):
        if paths:
            print(f"{mode} 将处理 {label}: {len(paths)} 个")

    for job_path, matched_count, all_count in cleanup_plan["skipped_shared_cleanup"]:
        if all_count != 0:
            print(
                f"[WARN] 跳过共享文件清理: {job_path} "
                f"(本次匹配 {matched_count} 个 dat, 实际共有 {all_count} 个 dat)",
                file=sys.stderr,
            )


def delete_files(paths, label):
    deleted = 0

    for path in paths:
        os.remove(path)
        deleted += 1

    if deleted:
        print(f"[CLEANUP] 删除 {label}: {deleted} 个")


def cleanup_generated_files(cleanup_plan, dry_run=False):
    print_cleanup_plan(cleanup_plan, dry_run=dry_run)

    if dry_run:
        return

    delete_files(cleanup_plan["dat"], ".dat")
    delete_files(cleanup_plan["logs"], ".out/.err")
    delete_files(cleanup_plan["shared"], ".ini/.edgelist")


def main():
    parser = argparse.ArgumentParser(
        description="对 lattice walker 的 .dat 输出做两层平均，并生成 ref.py 风格 txt 文件"
    )
    parser.add_argument(
        "pattern",
        nargs="?",
        default="runs/*.dat",
        help='输入文件 glob 模式，默认: "runs/*.dat"',
    )
    parser.add_argument(
        "--outdir",
        default="post_msd",
        help='输出目录，默认: "post_msd"',
    )
    parser.add_argument(
        "--keep-lattice-files",
        action="store_true",
        help="保留每个 lattice 的平均文件",
    )
    parser.add_argument(
        "--cleanup-dat",
        action="store_true",
        help="成功生成最终结果后，只删除参与合并的 .dat 文件；保留无效数据",
    )
    parser.add_argument(
        "--cleanup-logs",
        action="store_true",
        help="成功生成最终结果后，删除本次 pattern 对应的 .out/.err 日志",
    )
    parser.add_argument(
        "--cleanup-shared-files",
        action="store_true",
        help="成功生成最终结果后，删除本次 pattern 对应的 .ini/.edgelist 共享文件",
    )
    parser.add_argument(
        "--cleanup-all",
        action="store_true",
        help="等价于同时开启 --cleanup-dat --cleanup-logs --cleanup-shared-files",
    )
    parser.add_argument(
        "--dry-run-cleanup",
        action="store_true",
        help="只打印将会删除哪些文件，不实际删除",
    )

    args = parser.parse_args()

    paths = sorted(glob.glob(args.pattern))
    if not paths:
        print(f"[ERROR] 没找到文件: {args.pattern}", file=sys.stderr)
        sys.exit(1)

    if args.cleanup_all:
        args.cleanup_dat = True
        args.cleanup_logs = True
        args.cleanup_shared_files = True

    os.makedirs(args.outdir, exist_ok=True)

    # --------------------------------------------------------
    # 解析文件名，自动检测 walker 模式或 batch 模式
    # --------------------------------------------------------
    walker_infos = []
    batch_infos = []
    bad_files = []

    for path in paths:
        if path.endswith((".gs_x.dat", ".gs_y.dat", ".gs.dat")):
            continue
        info = parse_filename(path)
        if info is not None:
            walker_infos.append((path, info))
            continue

        binfo = parse_batch_filename(path)
        if binfo is not None:
            batch_infos.append((path, binfo))
            continue

        bad_files.append(path)

    if bad_files:
        print("[WARN] 以下文件名不符合预期格式，已跳过：", file=sys.stderr)
        for x in bad_files:
            print(f"       {x}", file=sys.stderr)

    generated_outputs = []
    all_valid_walker_infos = []
    merged_batch_paths = []

    # ============================================================
    # Walker 模式：两级平均 (walker -> lattice -> final)
    # ============================================================
    if walker_infos:
        lattice_groups = defaultdict(list)
        for path, info in walker_infos:
            try:
                t, msd = load_dat_file(path)
            except Exception as e:
                print(f"[WARN] 跳过文件 {path}: {e}", file=sys.stderr)
                continue
            key = (info["M"], info["N"], info["p"], info["lattice"])
            lattice_groups[key].append((path, t, msd))
            all_valid_walker_infos.append(info)

        if lattice_groups:
            final_groups = defaultdict(list)
            for (M, N, p, lattice_id), items in sorted(lattice_groups.items()):
                curves = [(t, msd) for _, t, msd in items]
                t_mean, msd_mean = average_curves(
                    curves,
                    context=f"M={M}, N={N}, p={p}, lattice={lattice_id}",
                )
                if args.keep_lattice_files:
                    lattice_out = os.path.join(
                        args.outdir,
                        f"MSD_confined_M{M}_p{p:.3f}_lattice{lattice_id}.txt"
                    )
                    save_two_column_txt(lattice_out, t_mean, msd_mean)
                final_groups[(M, N, p)].append((lattice_id, t_mean, msd_mean))

            validate_final_output_groups(final_groups)

            for (M, N, p), items in sorted(final_groups.items()):
                curves = [(t, msd) for _, t, msd in items]
                t_final, msd_final = average_curves(
                    curves, context=f"FINAL average for M={M}, N={N}, p={p}",
                )
                walker_count = sum(
                    len(lattice_groups[(M, N, p, lid)]) for lid, _, _ in items
                )
                final_out = os.path.join(
                    args.outdir, f"MSD_confined_M{M}_p{p:.3f}.txt"
                )
                save_two_column_txt(final_out, t_final, msd_final)
                generated_outputs.append(final_out)
                print(
                    f"[OK] 生成最终文件: {final_out} "
                    f"(lattices={len(items)}, walkers={walker_count})"
                )

    # ============================================================
    # Batch 模式：单级平均 (batch -> final)
    # ============================================================
    if batch_infos:
        batch_groups = defaultdict(list)
        for path, info in batch_infos:
            try:
                t, msd = load_dat_file(path)
            except Exception as e:
                print(f"[WARN] 跳过文件 {path}: {e}", file=sys.stderr)
                continue
            key = (info["M"], info["N"], info["p"])
            batch_groups[key].append((path, t, msd))

        validate_final_output_groups(batch_groups)

        for (M, N, p), items in sorted(batch_groups.items()):
            curves = [(t, msd) for _, t, msd in items]
            t_final, msd_final = average_curves(
                curves, context=f"Batch average for M={M}, N={N}, p={p}",
            )
            final_out = os.path.join(
                args.outdir, f"MSD_confined_M{M}_p{p:.3f}.txt"
            )
            save_two_column_txt(final_out, t_final, msd_final)
            generated_outputs.append(final_out)
            merged_batch_paths.extend(path for path, _, _ in items)
            print(
                f"[OK] 生成最终文件: {final_out} "
                f"(batches={len(items)})"
            )

    if not generated_outputs:
        print("[ERROR] 没有任何可用数据", file=sys.stderr)
        sys.exit(1)

    # --------------------------------------------------------
    # 清理
    # --------------------------------------------------------
    if args.cleanup_dat or args.cleanup_logs or args.cleanup_shared_files:
        if all_valid_walker_infos:
            cleanup_plan = build_cleanup_plan(
                all_valid_walker_infos,
                remove_dat=args.cleanup_dat,
                remove_logs=args.cleanup_logs,
                remove_shared=args.cleanup_shared_files,
            )
            cleanup_generated_files(cleanup_plan, dry_run=args.dry_run_cleanup)

        if merged_batch_paths and args.cleanup_dat:
            batch_dat_paths = sorted_existing_paths(merged_batch_paths)
            if args.dry_run_cleanup:
                print(f"[DRY-RUN] 将处理 batch .dat: {len(batch_dat_paths)} 个")
            else:
                delete_files(batch_dat_paths, "batch .dat")

    if generated_outputs:
        print("[DONE] 最终输出文件:")
        for path in generated_outputs:
            print(f"       {path}")

    print(f"[DONE] 输出目录: {args.outdir}")


if __name__ == "__main__":
    main()
