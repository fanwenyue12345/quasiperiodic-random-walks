#!/bin/bash
# submit_valley_study_size1.sh
# =====================================================================
# 动态晶格 MSD：按晶格尺寸 M、开放概率 p 和更新时间尺度 tau 扫描
#
# Quasiperiodic example (run the executable directly on a .qp lattice):
#   localmc_pbc --input lattice.qp --p <p> --tau <tau> --gamma 1 --run <r> --max-time <T>
#
# 物理目标：
#   比较不同 tau 下的粒子均方位移及长时间受限扩散行为。
#   到稳态所需时间 t* 同时受 tau 和格子尺寸 M 支配：
#     · tau 越大，网络越接近冻结，需要 t≫tau 才能铺开；
#     · M 越大，粒子要铺满 M×M 盒子，扩散穿越时间 ~ M^2 越长。
#
# max_time 策略（见下方公式，不再用写死的 TAU_GROUPS）：
#   max_time = max(BOX_FACTOR×M^2, TAU_FACTOR×tau)
#     · BOX_FACTOR=2500：使 M=200 下限回到原来的 1e8；M=500→6.25e8，M=800→1.6e9
#     · TAU_FACTOR=100 ：每-lag 样本守恒（max_time≈100×tau），大 tau 时主导
#   BATCH_SIZE=1 时每个 run 单独提交一个 sbatch array 元素。
#
# 后处理：所有 job 完成后自动合并 EMSD / MMSD，删除各 run 原始文件。
# Gs 聚合和绘图不属于此提交流程。
#
# 用法:
#   cd /path/to/dynamic_ref200_0.5
#   bash submit_valley_study.sh               # 使用默认参数
#   DRY_RUN=1 bash submit_valley_study.sh     # dry-run：只打印，不提交
#   CHECK_ONLY=1 bash submit_valley_study.sh  # 只检查各 combo 完成状态
#   P_VALUES="0.498 0.500" bash submit_valley_study.sh   # 覆盖 p 扫描
#
# 可通过环境变量覆盖的参数:
#   BATCH_SIZE      每个 sbatch 提交的 run 数        (default: 1)
#   P_VALUES        p 扫描值列表                      (default: "0.500")
#   M_VALUES        格子尺寸列表                     (default: "500 800")
#   RUNS_DIR        输出根目录                        (default: ./outputs_dynamic_mu)
#   SLURM_PARTITION 集群分区                         (default: long)
#   SLURM_TIME      单个 sbatch 时间上限             (default: 7-00:00:00)
#   AUTO_POSTPROCESS 完成后自动 merge (0/1)           (default: 1)
#   PYTHON_BIN      Python 解释器路径                 (default: python3)
#   SKIP_DONE       跳过已完成 run (0/1)              (default: 1)
#   CHECK_ONLY      只检查状态不提交 (0/1)            (default: 0)
#   DRY_RUN         设为 1 时只打印不提交             (default: 0)
# 注：max_time 由 M 与 tau 按公式逐 combo 计算（见 MAXTIME_BOX_FACTOR /
#     MAXTIME_TAU_FACTOR）；GS_BINS 与 GS_RMAX_CAP 按每个 M 自动设为 2M+1 / M+0.5。

set -euo pipefail
SCRIPT_DIR="$(realpath "$(dirname "$0")")"

# ======================================================================
# 参数
# ======================================================================
BATCH_SIZE=${BATCH_SIZE:-1}         # 每个 run = 1 个独立 sbatch
N_RUNS=${N_RUNS:-30}
N_PARTICLES=${N_PARTICLES:-300}
LINEAR_CUTOFF=${LINEAR_CUTOFF:-256}
LOG_SAMPLES=${LOG_SAMPLES:-4000}
# G_s: long-time RBC distributions are bounded in each direction by M-1.
# Per lattice size M: cap=M+0.5 with 2M+1 bins → unit-width bins centred on
# integers. GS_BINS / GS_RMAX_CAP are computed per M in the submission loop.
GS_LAGS=${GS_LAGS:-30}
GS_ORIGINS=${GS_ORIGINS:-20000}
GS_MAX_LIVE=${GS_MAX_LIVE:-300}
GS_RMAX_FACTOR=${GS_RMAX_FACTOR:-5.0}
GS_RMAX_EXP=${GS_RMAX_EXP:-0.5}
M_VALUES=${M_VALUES:-"200 500 800"}
RUNS_DIR=${RUNS_DIR:-"${SCRIPT_DIR}/outputs_dynamic_mu500800"}
SLURM_PARTITION=${SLURM_PARTITION:-long}
SLURM_TIME=${SLURM_TIME:-7-00:00:00}
AUTO_POSTPROCESS=${AUTO_POSTPROCESS:-1}
PYTHON_BIN=${PYTHON_BIN:-python3}
DRY_RUN=${DRY_RUN:-0}
SKIP_DONE=${SKIP_DONE:-1}        # 1=跳过已完成的 run（断点续传），0=全部重新提交
CHECK_ONLY=${CHECK_ONLY:-0}      # 1=只检查状态不提交，0=正常提交
GAMMA=1

# ── p 值：p_c 附近谷底研究 ──
P_VALUES=${P_VALUES:-"0.500"}

# ── tau 值：与 pbc 扫描保持一致（静态极限 0 + 9 个动态尺度）──
TAU_VALUES=${TAU_VALUES:-"100000000 1000000 100000 30000 10000 3000 1000 300 100 0"}

# ── max_time 随 M 与 tau 缩放 ────────────────────────────────────
# 到稳态所需时间同时受两个因素支配：
#   ① 箱体扩散穿越：粒子要铺满 M×M 盒子 → 时间 ~ M^2
#   ② 网络刷新：大 tau 网络准冻结 → 需要 t ≫ tau 才铺开
# 取两者较大值（逐 M、逐 tau 在提交循环里计算）：
#   max_time = max(MAXTIME_BOX_FACTOR×M^2, MAXTIME_TAU_FACTOR×tau)
# BOX_FACTOR=2500 使 M=200 的下限回到原来的 1e8；M=500→6.25e8，M=800→1.6e9。
# TAU_FACTOR=100 对应每-lag 样本守恒（max_time≈100×tau），大 tau 时主导。
MAXTIME_BOX_FACTOR=${MAXTIME_BOX_FACTOR:-2500}
MAXTIME_TAU_FACTOR=${MAXTIME_TAU_FACTOR:-100}

# ── 可选输出开关 ──
DO_GS=${DO_GS:-0}           # 多起点 G_s(r,t)（已关闭）
DO_MMSD=${DO_MMSD:-0}       # 多起点 MMSD
DO_SOGS=${DO_SOGS:-0}       # 单起点 G_s(r,t)（t=0 origin，跨 run 平均）

# ======================================================================
# 检查
# ======================================================================
SUB_SCRIPT="${SCRIPT_DIR}/localmc_pbc.sub"
if [ ! -f "${SUB_SCRIPT}" ]; then
    echo "[error] localmc_pbc.sub not found: ${SUB_SCRIPT}" >&2
    exit 1
fi

GNU_BIN="${SCRIPT_DIR}/build/gnu-linux/localmc_pbc"
INTEL_BIN="${SCRIPT_DIR}/build/intel-linux/localmc_pbc"
if [ ! -x "${GNU_BIN}" ] && [ ! -x "${INTEL_BIN}" ]; then
    echo "[error] localmc_pbc binary not found before submission." >&2
    echo "        Checked:" >&2
    echo "          ${GNU_BIN}" >&2
    echo "          ${INTEL_BIN}" >&2
    echo "        Build first with: bash build.sh" >&2
    exit 1
fi

mkdir -p "${RUNS_DIR}"

# ======================================================================
# 辅助函数：判断单个 run 是否已完成
# 检查顺序：① stamp 文件（merge 后仍存在） ② MMSD/EMSD 输出文件
# 返回 0 = 已完成，1 = 未完成
# ======================================================================
run_is_done() {
    local _m=$1 _p=$2 _tau=$3 _ridx=$4
    local _mode="tau${_tau}"
    local _tag
    _tag=$(printf "M%d_p%.3f_mode%s_tau%d_gamma%d_run%02d" \
        "${_m}" "${_p}" "${_mode}" "${_tau}" "${GAMMA}" "${_ridx}")

    # ① stamp 文件（最可靠，merge 后依然存在）
    [ -f "${RUNS_DIR}/stamps/${_tag}.done" ] && return 0

    # ② MMSD 输出文件（若启用）
    if [ "${DO_MMSD}" = "1" ] && \
       [ -f "${RUNS_DIR}/mmsd_all_localmc_rbc/MMSD_localmc_rbc_${_tag}.txt" ]; then
        return 0
    fi

    # ③ EMSD 输出文件（始终写入）
    [ -f "${RUNS_DIR}/emsd_all_localmc_rbc/EMSD_localmc_rbc_${_tag}.txt" ] && return 0

    return 1
}

# ======================================================================
# 统计
# ======================================================================
n_m=$(echo ${M_VALUES} | wc -w | tr -d ' ')
n_p=$(echo ${P_VALUES} | wc -w | tr -d ' ')
n_tau=$(echo ${TAU_VALUES} | wc -w | tr -d ' ')
n_batches=$(( (N_RUNS + BATCH_SIZE - 1) / BATCH_SIZE ))
n_combos=$(( n_m * n_p * n_tau ))
total_sbatch=$(( n_combos * n_batches ))
total_runs=$(( n_combos * N_RUNS ))

echo "========================================================"
echo "  submit_valley_study.sh — alpha谷底 tau扫描"
echo "========================================================"
echo "  M values    : ${M_VALUES}"
echo "  p values    : ${P_VALUES}"
echo "  tau values  : ${TAU_VALUES}"
echo "  combos      : ${n_combos}  (${n_m} M × ${n_p} p × ${n_tau} tau)"
echo "  N_RUNS      : ${N_RUNS}  per combo"
echo "  N_PARTICLES : ${N_PARTICLES}"
echo "  max_time    : max(${MAXTIME_BOX_FACTOR}×M², ${MAXTIME_TAU_FACTOR}×tau)  (per M,tau)"
echo "  BATCH_SIZE  : ${BATCH_SIZE}  runs per sbatch"
echo "  total sbatch: ${total_sbatch}"
echo "  total runs  : ${total_runs}"
echo "  G_s         : bins=2M+1, cap=M+0.5 (per M), origins=${GS_ORIGINS}, max_live=${GS_MAX_LIVE}"
echo "  RUNS_DIR    : ${RUNS_DIR}"
echo "  DO_GS: ${DO_GS}  DO_MMSD: ${DO_MMSD}  DO_SOGS: ${DO_SOGS}"
echo "  partition   : ${SLURM_PARTITION}  time: ${SLURM_TIME}"
if [ "${DRY_RUN}" = "1" ]; then
    echo "  *** DRY RUN MODE — 不实际提交 ***"
fi
if [ "${SKIP_DONE}" = "1" ]; then
    echo "  *** SKIP_DONE=1  — 已完成的 run 将被跳过（断点续传）***"
fi
if [ "${CHECK_ONLY}" = "1" ]; then
    echo "  *** CHECK_ONLY=1 — 只检查状态，不提交 ***"
fi
echo "========================================================"
echo ""

# ======================================================================
# CHECK_ONLY：扫描输出目录，报告每个 combo 的完成情况后退出
# 用法:  CHECK_ONLY=1 bash submit_valley_study.sh
# ======================================================================
if [ "${CHECK_ONLY}" = "1" ]; then
    total_done=0
    total_todo=0
    echo "=== 各 (M, p, tau) combo 完成状态 ==="
    for M in ${M_VALUES}; do
    for tau in ${TAU_VALUES}; do
        for p in ${P_VALUES}; do
            done_runs=""
            todo_runs=""
            for ((ri = 1; ri <= N_RUNS; ri++)); do
                if run_is_done "${M}" "${p}" "${tau}" "${ri}"; then
                    done_runs="${done_runs}${ri},"
                    total_done=$(( total_done + 1 ))
                else
                    todo_runs="${todo_runs}${ri},"
                    total_todo=$(( total_todo + 1 ))
                fi
            done
            done_runs="${done_runs%,}"
            todo_runs="${todo_runs%,}"
            if [ -z "${todo_runs}" ]; then
                printf "  M=%-4s p=%-6s tau=%-10s  ✓ 全部完成 (%d/%d)\n" \
                    "${M}" "${p}" "${tau}" "${N_RUNS}" "${N_RUNS}"
            elif [ -z "${done_runs}" ]; then
                printf "  M=%-4s p=%-6s tau=%-10s  ✗ 全部未完成  待提交: [%s]\n" \
                    "${M}" "${p}" "${tau}" "${todo_runs}"
            else
                n_done=$(echo "${done_runs}" | tr ',' '\n' | wc -l | tr -d ' ')
                printf "  M=%-4s p=%-6s tau=%-10s  ~ %d/%d 完成  待提交: [%s]\n" \
                    "${M}" "${p}" "${tau}" "${n_done}" "${N_RUNS}" "${todo_runs}"
            fi
        done
    done
    done
    echo ""
    echo "=== 汇总: ${total_done} 已完成 / $(( total_done + total_todo )) 全部 ==="
    echo "    仍需运行: ${total_todo} 个 run"
    echo ""
    echo "继续提交缺失 run: bash submit_valley_study.sh  (SKIP_DONE=1 已默认开启)"
    exit 0
fi

# ======================================================================
# 提交循环
# ======================================================================
submitted_job_ids=()
n_submitted=0

for M in ${M_VALUES}; do
# ── per-M G_s binning: cap=M+0.5, bins=2M+1 (unit-width, integer-centred) ──
GS_BINS=$(( 2 * M + 1 ))
GS_RMAX_CAP="${M}.5"
box_time=$(( MAXTIME_BOX_FACTOR * M * M ))

for tau in ${TAU_VALUES}; do
    mode_name="tau${tau}"
    # ── per-(M,tau) max_time = max(box diffusion ~M^2, network refresh ~tau) ──
    tau_time=$(( MAXTIME_TAU_FACTOR * tau ))
    if [ ${tau_time} -gt ${box_time} ]; then
        MAX_TIME=${tau_time}
    else
        MAX_TIME=${box_time}
    fi

    for p in ${P_VALUES}; do

        echo "--- M=${M}, p=${p}, tau=${tau}, max_time=${MAX_TIME} (${n_batches} batches × ${BATCH_SIZE} runs) ---"

        batch_num=0
        run_start=1

        while [ ${run_start} -le ${N_RUNS} ]; do
            run_end=$(( run_start + BATCH_SIZE - 1 ))
            if [ ${run_end} -gt ${N_RUNS} ]; then
                run_end=${N_RUNS}
            fi
            batch_num=$(( batch_num + 1 ))

            # ── SKIP_DONE：过滤掉已完成的 run，只提交缺失的 ──
            if [ "${SKIP_DONE}" = "1" ]; then
                missing_runs=()
                for ((ri = run_start; ri <= run_end; ri++)); do
                    if ! run_is_done "${M}" "${p}" "${tau}" "${ri}"; then
                        missing_runs+=("${ri}")
                    fi
                done
                if [ ${#missing_runs[@]} -eq 0 ]; then
                    echo "  batch ${batch_num}: runs ${run_start}-${run_end} — 已全部完成，跳过"
                    run_start=$(( run_end + 1 ))
                    continue
                fi
                n_skip=$(( (run_end - run_start + 1) - ${#missing_runs[@]} ))
                array_spec=$(IFS=,; echo "${missing_runs[*]}")
                [ ${n_skip} -gt 0 ] && \
                    echo "  batch ${batch_num}: ${n_skip} 个 run 已完成，只提交 [${array_spec}]"
            else
                array_spec="${run_start}-${run_end}"
            fi

            job_name="valley-M${M}-p${p}-tau${tau}-b${batch_num}"
            log_prefix="${RUNS_DIR}/logs/${job_name}"
            mkdir -p "${RUNS_DIR}/logs"

            echo "  batch ${batch_num}: 提交 array=[${array_spec}]  job=${job_name}"

            if [ "${DRY_RUN}" = "1" ]; then
                echo "  [dry-run] sbatch --array=${array_spec} ..."
            else
                sbatch_out=$(sbatch \
                    --array="${array_spec}" \
                    --export=ALL,m=${M},p=${p},mode=${mode_name},tau=${tau},gamma=${GAMMA},runs_dir=${RUNS_DIR},max_time=${MAX_TIME},n_particles=${N_PARTICLES},linear_cutoff=${LINEAR_CUTOFF},log_samples=${LOG_SAMPLES},do_gs=${DO_GS},do_mmsd=${DO_MMSD},do_sogs=${DO_SOGS},gs_bins=${GS_BINS},gs_lags=${GS_LAGS},gs_origins=${GS_ORIGINS},gs_max_live=${GS_MAX_LIVE},gs_rmax_factor=${GS_RMAX_FACTOR},gs_rmax_exp=${GS_RMAX_EXP},gs_rmax_cap=${GS_RMAX_CAP} \
                    -J "${job_name}" \
                    -p "${SLURM_PARTITION}" \
                    -t "${SLURM_TIME}" \
                    -o "${log_prefix}.%A_%a.out" \
                    -e "${log_prefix}.%A_%a.err" \
                    "${SUB_SCRIPT}")

                echo "    -> ${sbatch_out}"
                jid=$(echo "${sbatch_out}" | awk '{print $NF}')
                if [[ "${jid}" =~ ^[0-9]+$ ]]; then
                    submitted_job_ids+=("${jid}")
                fi
                n_submitted=$(( n_submitted + 1 ))
            fi

            run_start=$(( run_end + 1 ))
        done

    done
done
done

# ======================================================================
# 自动后处理
# ======================================================================
if [ "${AUTO_POSTPROCESS}" = "1" ] && [ "${DRY_RUN}" != "1" ] && [ ${#submitted_job_ids[@]} -gt 0 ]; then
    dep=$(IFS=:; echo "${submitted_job_ids[*]}")
    POST_SCRIPT="${SCRIPT_DIR}/merge_mmsd_localmc_rbc_cpp.py"

    echo ""
    echo "[post] submitting merge job after all ${#submitted_job_ids[@]} jobs complete"
    echo "[post] dependency: afterok:${dep}"

    sbatch \
        --dependency="afterok:${dep}" \
        -J "valley-post-merge" \
        -p "${SLURM_PARTITION}" \
        -t "02:00:00" \
        -o "${RUNS_DIR}/logs/post_merge.%j.out" \
        -e "${RUNS_DIR}/logs/post_merge.%j.err" \
        --wrap "
set -euo pipefail
cd '${SCRIPT_DIR}'
echo '[post] merging EMSD run files at \$(date)'
${PYTHON_BIN} '${POST_SCRIPT}' --mode emsd --runs-dir '${RUNS_DIR}'
echo '[post] merging MMSD run files at \$(date)'
${PYTHON_BIN} '${POST_SCRIPT}' --mode mmsd --runs-dir '${RUNS_DIR}'
echo '[post] done at \$(date)'
"
fi

# ======================================================================
# 总结
# ======================================================================
echo ""
if [ "${DRY_RUN}" = "1" ]; then
    echo "=== DRY RUN 完成：共会提交 ${total_sbatch} 个 sbatch ==="
else
    echo "=== 提交完成：共 ${n_submitted} 个 sbatch ==="
    if [ ${#submitted_job_ids[@]} -gt 0 ]; then
        echo "    Job IDs: ${submitted_job_ids[*]}"
    fi
fi
