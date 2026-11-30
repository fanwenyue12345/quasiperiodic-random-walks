#!/bin/bash
# submit_increment.sh
# 多尺寸版：外层循环 L={50,200,500,800}，按 L 设定 steps/walkers/lattices_per_batch
# 每个任务内部生成 LATTICES_PER_BATCH 个晶格 × WALKERS 个 walker
# 每个 p 投 BATCHES 个任务，共 BATCHES × LATTICES_PER_BATCH 个晶格

set -euo pipefail

export LINEAR_CUTOFF=${LINEAR_CUTOFF:-256}
export LOG_SAMPLES=${LOG_SAMPLES:-4000}
export P_VALUES=${P_VALUES:-"0.5"}
export SLURM_PARTITION=${SLURM_PARTITION:-long}
export L_VALUES=${L_VALUES:-"500 1000 50 200"}

export RUN_LATTICE_INCREMENT=$(realpath ./run_lattice_increment.sh)

if [ ! -x "$RUN_LATTICE_INCREMENT" ]; then
    echo "run_lattice_increment.sh is missing or not executable: $RUN_LATTICE_INCREMENT" >&2
    exit 1
fi

for L in ${L_VALUES}; do
    export m=$L n=$L

    # ---- 按系统尺寸设定 steps / walkers / lattices_per_batch / 时间限制 ----
    case $L in
        50)
            export steps=1000000000
            export LATTICES_PER_BATCH=1
            export BATCHES=10
            export walkers=400
            export SLURM_TIME_LIMIT="7-00:00:00"
            ;;
        200)
            export steps=1000000000
            export LATTICES_PER_BATCH=1
            export BATCHES=10
            export walkers=400
            export SLURM_TIME_LIMIT="7-00:00:00"
            ;;
        500)
            export steps=1000000000
            export LATTICES_PER_BATCH=1
            export BATCHES=10
            export walkers=400
            export SLURM_TIME_LIMIT="7-00:00:00"
            ;;
        1000)
            export steps=1000000000
            export LATTICES_PER_BATCH=1
            export BATCHES=10
            export walkers=400
            export SLURM_TIME_LIMIT="7-00:00:00"
            ;;
        *)
            echo "Unknown L=$L, skipping" >&2
            continue
            ;;
    esac

    export RUNS_DIR=$(realpath -m ./runs/increment${L})
    mkdir -p "$RUNS_DIR"

    echo "========================================"
    echo "L=${L}: steps=${steps}, ${BATCHES} batches × ${LATTICES_PER_BATCH} lattices/batch × ${walkers} walkers"
    echo "Total lattices per p: $((BATCHES * LATTICES_PER_BATCH))"
    echo "SLURM time limit: ${SLURM_TIME_LIMIT}"
    echo "========================================"

    for p in ${P_VALUES}; do
        export p=${p}
        for batch in $(seq 1 1 ${BATCHES}); do
            export job="inc-lattice-${m}-${n}-${p}-batch${batch}"

            sbatch \
                --export=ALL,job=${job},steps=${steps},p=${p},m=${m},n=${n},walkers=${walkers},LATTICES_PER_BATCH=${LATTICES_PER_BATCH},RUNS_DIR=${RUNS_DIR},LINEAR_CUTOFF=${LINEAR_CUTOFF},LOG_SAMPLES=${LOG_SAMPLES} \
                -J ${job} \
                -p "${SLURM_PARTITION}" \
                -t "${SLURM_TIME_LIMIT}" \
                -o "${RUNS_DIR}/${job}.%j.out" \
                -e "${RUNS_DIR}/${job}.%j.err" \
                lattice_increment.sub
        done
    done
done