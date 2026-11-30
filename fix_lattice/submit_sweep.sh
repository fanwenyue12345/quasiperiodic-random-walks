#!/bin/bash
# submit_sweep.sh — Reflect BC LP submitter
# 仅保留 L 与 p 组合全扫
#
# Quasiperiodic example (run the executable directly on a .qp lattice):
#   lattice_increment --input lattice.qp --p <p> --steps <N> --walkers <W> --lattices <L>

set -euo pipefail

MODE=LP

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
DEFAULT_RUNS_DIR="$SCRIPT_DIR/runs/sweep_reflect"
DEFAULT_LOCAL_MAX_PARALLEL=$(command -v nproc >/dev/null 2>&1 && nproc || echo 4)
DEFAULT_GNU_BIN="$SCRIPT_DIR/build/gnu-linux/lattice_increment"
DEFAULT_INTEL_BIN="$SCRIPT_DIR/build/intel-linux/lattice_increment"
DEFAULT_AGGREGATE_SCRIPT="$SCRIPT_DIR/aggregate_plot_gs_reflect_v2.py"

export BATCHES=${BATCHES:-60}
export LATTICES_PER_BATCH=${LATTICES_PER_BATCH:-1}
export walkers=${WALKERS:-400}
export LINEAR_CUTOFF=${LINEAR_CUTOFF:-256}
export LOG_SAMPLES=${LOG_SAMPLES:-3000}
export GS_ENABLED=${GS_ENABLED:-0}
# 当前主程序始终计算 MSD；此变量用于标明提交配置，不控制 C++ 计算。
export MSD_ENABLED=${MSD_ENABLED:-1}
export POSTPROCESS=${POSTPROCESS:-0}
export CLEANUP_BATCH_DAT=${CLEANUP_BATCH_DAT:-1}
export SLURM_PARTITION=${SLURM_PARTITION:-long}
export SLURM_TIME_LIMIT=${SLURM_TIME_LIMIT:-7-00:00:00}
export RUNS_DIR=${RUNS_DIR:-$DEFAULT_RUNS_DIR}
export FORCE_LOCAL=${FORCE_LOCAL:-0}
export LOCAL_MAX_PARALLEL=${LOCAL_MAX_PARALLEL:-$DEFAULT_LOCAL_MAX_PARALLEL}
export LOCAL_DRY_RUN=${LOCAL_DRY_RUN:-0}

export AGGREGATE_SCRIPT=${AGGREGATE_SCRIPT:-$DEFAULT_AGGREGATE_SCRIPT}
export POST_OUTDIR=${POST_OUTDIR:-"$(dirname "${RUNS_DIR}")/post_gs_reflect"}
export PYTHON_BIN=${PYTHON_BIN:-python3}
export MSD_AGGREGATE_SCRIPT=${MSD_AGGREGATE_SCRIPT:-"$SCRIPT_DIR/aggregate_increment_msd.py"}
export MSD_POST_OUTDIR=${MSD_POST_OUTDIR:-"$RUNS_DIR/post_msd"}
export LATTICE_INCREMENT_GNU_BIN=${LATTICE_INCREMENT_GNU_BIN:-$DEFAULT_GNU_BIN}
export LATTICE_INCREMENT_INTEL_BIN=${LATTICE_INCREMENT_INTEL_BIN:-$DEFAULT_INTEL_BIN}
export LATTICE_INTEL_SIF=${LATTICE_INTEL_SIF:-/home/containers/intel/intel-farfalla.sif}

if [ -x "$LATTICE_INCREMENT_GNU_BIN" ]; then
    BIN_CMD=("$LATTICE_INCREMENT_GNU_BIN")
elif [ -x "$LATTICE_INCREMENT_INTEL_BIN" ]; then
    if [ ! -f "$LATTICE_INTEL_SIF" ]; then
        echo "Intel container not found: $LATTICE_INTEL_SIF" >&2
        exit 1
    fi
    BIN_CMD=(apptainer exec "$LATTICE_INTEL_SIF" "$LATTICE_INCREMENT_INTEL_BIN")
else
    echo "No lattice_increment binary found before submission." >&2
    echo "Checked:" >&2
    echo "  $LATTICE_INCREMENT_GNU_BIN" >&2
    echo "  $LATTICE_INCREMENT_INTEL_BIN" >&2
    echo "Build the project first with: bash build.sh" >&2
    exit 1
fi

mkdir -p "$RUNS_DIR"

HAS_SLURM=0
if command -v sbatch >/dev/null 2>&1 && [ "${FORCE_LOCAL}" != "1" ]; then
    HAS_SLURM=1
fi

declare -a all_job_ids=()
local_job_pids=""

# Always merge MSD; cleanup applies only to successfully merged inputs.
MSD_CMD=("$PYTHON_BIN" "$MSD_AGGREGATE_SCRIPT"
         "$RUNS_DIR/ref-sweepLP-L*-p*_*.dat" --outdir "$MSD_POST_OUTDIR")
if [ "$CLEANUP_BATCH_DAT" = "1" ]; then
    MSD_CMD+=(--cleanup-dat)
fi

echo "Execution mode: $([ "${HAS_SLURM}" -eq 1 ] && echo 'SLURM' || echo 'LOCAL')"
if [ "${HAS_SLURM}" -eq 0 ]; then
    echo "Local max parallel jobs: ${LOCAL_MAX_PARALLEL}"
    if [ "${LOCAL_DRY_RUN}" = "1" ]; then
        echo "Local dry-run enabled: commands will be printed only."
    fi
fi

if [ "${HAS_SLURM}" -eq 0 ] && [ "${LOCAL_MAX_PARALLEL}" -lt 1 ]; then
    echo "LOCAL_MAX_PARALLEL must be >= 1, got ${LOCAL_MAX_PARALLEL}" >&2
    exit 1
fi

wait_for_local_slot() {
    while [ "$(jobs -pr | wc -l)" -ge "${LOCAL_MAX_PARALLEL}" ]; do
        sleep 1
    done
}

run_local_batch() {
    local job_base="$1"
    local batch_id="$2"
    local output_stem="${RUNS_DIR}/${job_base}_${batch_id}"
    local out_log="${RUNS_DIR}/${job_base}.local_${batch_id}.out"
    local err_log="${RUNS_DIR}/${job_base}.local_${batch_id}.err"

    local -a cmd
    cmd=(
        "${BIN_CMD[@]}"
        "$m" "$n" "$p"
    )

    if [ "${PERIODIC:-0}" = "1" ]; then
        cmd+=(--periodic)
    fi

    cmd+=(
        --steps "$steps"
        --lattices "$LATTICES_PER_BATCH"
        --walkers "$walkers"
        --linear-cutoff "$LINEAR_CUTOFF"
        --log-samples "$LOG_SAMPLES"
        --output "$output_stem"
    )

    if [ "${GS_ENABLED:-}" = "1" ]; then
        cmd+=(
            --gs
            --gs-bins "${GS_BINS:-300}"
            --gs-lags "${GS_LAGS:-30}"
            --gs-origins "${GS_ORIGINS:-2000}"
            --gs-max-live "${GS_MAX_LIVE:-50}"
        )
        if [ -n "${GS_RMAX:-}" ]; then
            cmd+=(--gs-rmax "${GS_RMAX}")
        fi
    fi

    if [ "${LOCAL_DRY_RUN}" = "1" ]; then
        echo "[dry-run][local] ${cmd[*]} > ${out_log} 2> ${err_log}"
        return
    fi

    echo "[local] start ${job_base} batch=${batch_id} -> ${out_log}"
    (
        set -euo pipefail
        "${cmd[@]}"
    ) >"${out_log}" 2>"${err_log}" &
    local_job_pids="${local_job_pids} $!"
}

# 默认组合参数
L_VALUES=${L_VALUES:-"500 200 300"}
P_VALUES=${P_VALUES:-" 0.50"}

echo "=== Sweep L x p full grid (Reflect BC) ==="
echo "Plan: ${BATCHES} batches × ${LATTICES_PER_BATCH} lattices/batch × ${walkers} walkers/lattice"
echo "Total lattices per (L,p): $((BATCHES * LATTICES_PER_BATCH))"
echo "Boundary condition: REFLECT"
echo "L values: ${L_VALUES}"
echo "p values: ${P_VALUES}"
echo "Gs: ${GS_ENABLED}; MSD: always enabled; Gs postprocess: ${POSTPROCESS}; cleanup MSD: ${CLEANUP_BATCH_DAT}"
echo ""

for L in ${L_VALUES}; do
    export m=${L}
    export n=${L}
    # L -> steps 映射；case 兼容 Bash 3.2。
    case "$L" in
        32) steps=50000 ;;
        50) steps=200000 ;;
        64) steps=300000 ;;
        128) steps=2000000 ;;
        200|300|500) steps=100000000 ;;
        1000) steps=1000000000 ;;
        *)
            echo "Missing steps mapping for L=${L}. Please add it in submit_sweep.sh" >&2
            exit 1
            ;;
    esac
    export steps

    for p in ${P_VALUES}; do
        export p=${p}
        export job="ref-sweepLP-L${L}-p${p}"
        echo "submit L=${L}, p=${p}, steps=${steps} -> ${job} (array 1-${BATCHES})"

        if [ "${HAS_SLURM}" -eq 1 ]; then
            sbatch_out=$(sbatch \
                --array=1-${BATCHES} \
                "--export=ALL,job=${job},steps=${steps},p=${p},m=${m},n=${n},walkers=${walkers},LATTICES_PER_BATCH=${LATTICES_PER_BATCH},RUNS_DIR=${RUNS_DIR},LINEAR_CUTOFF=${LINEAR_CUTOFF},LOG_SAMPLES=${LOG_SAMPLES}" \
                -J "${job}" \
                -p "${SLURM_PARTITION}" \
                -t "${SLURM_TIME_LIMIT}" \
                -o "${RUNS_DIR}/${job}.%A_%a.out" \
                -e "${RUNS_DIR}/${job}.%A_%a.err" \
                "${SCRIPT_DIR}/lattice_increment.sub")
            echo "$sbatch_out"
            job_id=$(echo "$sbatch_out" | awk '{print $NF}')
            [[ "$job_id" =~ ^[0-9]+$ ]] && all_job_ids+=("$job_id")
        else
            for batch_id in $(seq 1 "${BATCHES}"); do
                wait_for_local_slot
                run_local_batch "${job}" "${batch_id}"
            done
        fi
    done
done

if [ "${HAS_SLURM}" -eq 0 ] && [ "${LOCAL_DRY_RUN}" != "1" ]; then
    echo "Waiting for all local background jobs to finish..."
    local_failed=0
    for pid in $local_job_pids; do
        if ! wait "$pid"; then
            local_failed=1
        fi
    done
    if [ "$local_failed" = "1" ]; then
        echo "[error] A simulation failed; original outputs retained, postprocessing skipped." >&2
        exit 1
    fi
    echo "All local jobs finished."

    echo "=== Merging MSD batches ==="
    "${MSD_CMD[@]}"

    # ── 自动运行 GS 聚合脚本 ──────────────────────────────────────
    if [ "${GS_ENABLED}" = "1" ] && [ "${POSTPROCESS}" = "1" ]; then
        if [ -f "${AGGREGATE_SCRIPT}" ]; then
            echo ""
            echo "=== Running GS aggregation ==="
            "${PYTHON_BIN}" "${AGGREGATE_SCRIPT}" \
                "${RUNS_DIR}/*.gs_x.dat" \
                --outdir "${POST_OUTDIR}" \
                2>&1 | tee "${RUNS_DIR}/postprocess.log" || \
                echo "[warn] GS aggregation failed (see ${RUNS_DIR}/postprocess.log)"
            echo "=== GS aggregation done: ${POST_OUTDIR} ==="
        else
            echo "[warn] aggregate script not found: ${AGGREGATE_SCRIPT}"
        fi
    fi

fi

# ── SLURM MSD 合并与清理：仅在全部模拟成功后执行 ────────────────
if [ "${HAS_SLURM}" -eq 1 ] && [ ${#all_job_ids[@]} -gt 0 ]; then
    dep_str="afterok:$(IFS=:; echo "${all_job_ids[*]}")"
    printf -v msd_wrap '%q ' "${MSD_CMD[@]}"
    sbatch \
        --dependency="${dep_str}" \
        --job-name="msd_postprocess" \
        -p "${SLURM_PARTITION}" \
        -t "02:00:00" \
        -o "${RUNS_DIR}/msd_postprocess.%j.out" \
        -e "${RUNS_DIR}/msd_postprocess.%j.err" \
        --wrap="${msd_wrap}"
    echo "[slurm] submitted MSD merge/cleanup job (dependency: ${#all_job_ids[@]} simulation jobs)"
fi

# ── SLURM 后处理：作为依赖作业提交 ────────────────────────────────
if [ "${HAS_SLURM}" -eq 1 ] && [ "${GS_ENABLED}" = "1" ] && [ "${POSTPROCESS}" = "1" ] && [ ${#all_job_ids[@]} -gt 0 ]; then
    dep_str="afterok:$(IFS=:; echo "${all_job_ids[*]}")"
    sbatch \
        --dependency="${dep_str}" \
        --job-name="gs_postprocess" \
        -p "${SLURM_PARTITION}" \
        -t "02:00:00" \
        -o "${RUNS_DIR}/postprocess.%j.out" \
        -e "${RUNS_DIR}/postprocess.%j.err" \
        --wrap="'${PYTHON_BIN}' '${AGGREGATE_SCRIPT}' '${RUNS_DIR}/*.gs_x.dat' --outdir '${POST_OUTDIR}'"
    echo "[slurm] submitted GS post-processing job (dependency: ${#all_job_ids[@]} simulation jobs)"
fi
