# Mean Squared Displacement on Static and Dynamic Lattices

This project contains two random-walk simulators on two-dimensional random-bond lattices. In `fix_lattice/`, bonds remain fixed throughout a simulation. In `dynamic_ref/`, bonds evolve through local Monte Carlo updates.

The default workflow computes mean squared displacement (MSD). Static submissions use `GS_ENABLED=0` and `MSD_ENABLED=1`; dynamic submissions use `DO_GS=0` and `DO_SOGS=0`. Gs computation is disabled by default in both submission workflows. After MSD results are merged successfully, raw batch/run files are removed and the merged results are retained.

## 1. Directory Overview

| Item | `fix_lattice/` | `dynamic_ref/` |
| --- | --- | --- |
| Main source | `main_increment.cpp`; lattice structures in `lattice.cpp/.h` | `main_localmc_pbc.cpp` |
| Executable | `lattice_increment` | `localmc_pbc` |
| Network | Fixed after initialization | Bonds are updated before particles move at each time step |
| Boundaries | Reflecting by default, with boundary self-loops included in move selection; `--periodic` enables periodic boundaries | Reflecting boundaries (RBC), with no boundary-crossing bonds; `pbc` in filenames is a legacy name |
| Default MSD estimator | Displacement increments over nonoverlapping time intervals | Ensemble MSD (EMSD) measured from `t=0` |
| Initial positions | Sampled from sites with nonempty adjacency lists | Sampled from non-isolated sites |
| Submission entry point | `submit_sweep.sh` (local execution or SLURM) | `submit_valley_study_size1.sh` |
| SLURM execution script | `lattice_increment.sub` | `localmc_pbc.sub` |
| MSD aggregation | `aggregate_increment_msd.py` | `merge_mmsd_localmc_rbc_cpp.py` |

Both simulators choose uniformly among the currently open edges in a site's adjacency list. In the static simulator, boundary self-loops participate in this selection: selecting a self-loop leaves the particle in place. In the dynamic simulator, a particle stays in place when no adjacent bond is open. Initial positions are not restricted to the largest connected component by default, and multiple particles may start at the same site. The static simulator also provides `--gcc` to restrict initial positions to the largest connected component.

Main files in `dynamic_ref/`:

```text
main_localmc_pbc.cpp               Simulation source
CMakeLists.txt / CMakePresets.json Build configuration
build.sh                          Build entry point
submit_valley_study_size1.sh        Batch submission entry point
localmc_pbc.sub                    Execution script for a SLURM task
merge_mmsd_localmc_rbc_cpp.py       EMSD / MMSD aggregation
test_walker_initialization.py      Initialization tests
```

Dynamic Gs aggregation, plotting, and related test scripts, together with an unused alternative MSD merger, are stored separately in `archive/dynamic_optional_scripts_20261123.zip`. They are not required for the main MSD workflow.

## 2. Dynamic Model and Update Order

Initialization proceeds as follows:

1. Generate open bonds independently with probability `p`; boundary-crossing bonds remain closed.
2. Place particles on sampled non-isolated sites.
3. Set initial displacements to zero and record `MSD(0)=0`.

Each subsequent time step follows this order:

```text
Local Monte Carlo bond update -> One move per particle -> Record MSD / optional statistics
```

The lattice dynamics change bond states, not site coordinates. For `tau > 0`, bond updates may occur at every time step; the entire network is not refreshed once every `tau` steps. Setting `tau = 0` disables bond updates and produces a frozen network.

For `tau > 0`, the number of update attempts per step is drawn from a Poisson distribution with mean `2*M*(M-1)/tau`. Each attempt selects one of the `2*M*M` stored bond slots; boundary-crossing slots are skipped. An open bond closes with probability `gamma*(1-p)`, and a closed bond opens with probability `gamma*p`. The submission script uses `gamma=1`.

A particle with no open adjacent bond after an update remains at its current site until a later step. If the initial network has no open bonds anywhere, the dynamic program terminates with an error.

## 3. MSD Definitions

For each lag `dt`, the static simulator samples nonoverlapping intervals along a trajectory:

```text
[0, dt], [dt, 2dt], [2dt, 3dt], ...
MSD_increment(dt) = mean(|r((k+1)dt) - r(k*dt)|²)
```

The average includes lattices, particles, and time intervals. With periodic boundaries, displacements are accumulated in unwrapped coordinates. Each `.dat` file contains three columns, `dt msd error`. The `error` column is a standard-error estimate from the squared-displacement samples, without a correction for correlations between samples.

The dynamic simulator computes the following by default:

```text
EMSD(t) = (1/N) * sum_a |r_a(t) - r_a(0)|²
```

Particles within a run share the same evolving lattice history; different runs use different random seeds. EMSD files contain two columns, `t MSD_all`, including `t=0`. Multi-origin MSD can be enabled with `--do-mmsd`, or with `DO_MMSD=1` when submitting jobs.

The default static increment MSD and dynamic EMSD therefore use **different averaging procedures**. Setting the dynamic simulator to `tau=0` freezes its network, but does not make these two default estimators identical.

## 4. Building and Running Small Local Examples

Building requires CMake 3.17 or later and a C++ compiler. The static program uses C++14; the dynamic program uses C++11. MSD postprocessing requires Python 3 and NumPy.

Start each subsection below from the project root. When transferring the project to another machine or cluster, rebuild in the target environment. Do not reuse another machine's `build/` directory or executable. Build and Python caches can be excluded from a source handoff; transfer any required simulation data separately.

Both `build.sh` scripts use `-march=native` by default. The build machine's CPU instruction set must be compatible with the compute nodes.

### Static Lattice

Build, run a small simulation, and aggregate its MSD:

```bash
cd fix_lattice
cmake -S . -B build/gnu-linux -DCMAKE_BUILD_TYPE=Release
cmake --build build/gnu-linux --parallel 4
mkdir -p runs/smoke
./build/gnu-linux/lattice_increment 20 20 0.5 \
  --steps 10000 --lattices 2 --walkers 10 \
  --linear-cutoff 256 --log-samples 100 \
  --seed 7 \
  --output runs/smoke/ref-sweepLP-L20-p0.5_1

python3 aggregate_increment_msd.py "runs/smoke/*.dat" \
  --outdir post_msd_smoke --cleanup-dat
```

The three positional arguments are the number of rows, the number of columns, and the open-bond probability. Without `--steps`, the program only generates `<output>.edgelist`. Use `--input STEM --steps ...` to read an existing `STEM.edgelist`.

### Dynamic Lattice

```bash
cd dynamic_ref
bash build.sh

./build/gnu-linux/localmc_pbc \
  --m 20 --p 0.5 --tau 100 --gamma 1 --run 1 \
  --mode smoke --max-time 10000 --n-particles 100 \
  --linear-cutoff 256 --log-samples 100 \
  --runs-dir outputs_smoke \
  --no-gs --no-sogs --no-mmsd

python3 merge_mmsd_localmc_rbc_cpp.py \
  --mode emsd --runs-dir outputs_smoke
```

Direct execution requires `--m --p --tau --gamma --run`; `--run` indices start at 1. Direct-execution defaults are `N=1000`, `max_time=10^8`, `linear_cutoff=256`, and `log_samples=800`. The submission script overrides some of these values.

## 5. Submission and Gs Controls

Cluster execution requires SLURM and the corresponding Linux command-line tools. Run submission commands from the appropriate subdirectory so that `SLURM_SUBMIT_DIR` points to the program directory.

### Static Submissions

```bash
cd fix_lattice
bash build.sh
L_VALUES="50 200" P_VALUES="0.5" bash submit_sweep.sh
```

The script submits SLURM jobs if `sbatch` is available; otherwise, it runs locally. Defaults are `L_VALUES="500 200 300"`, `P_VALUES="0.50"`, `BATCHES=60`, `LATTICES_PER_BATCH=1`, and `WALKERS=400`. Sampling uses every integer lag through 256, followed by 3000 logarithmically spaced sample points.

Simulation length depends on lattice size: `32 -> 50000`, `50 -> 200000`, `64 -> 300000`, `128 -> 2000000`, `200/300/500 -> 10^8`, and `1000 -> 10^9` steps. Edit the script's `case` block to change this mapping.

| Static submission control | Default and purpose |
| --- | --- |
| `GS_ENABLED` | `0`: Gs is disabled; setting it to `1` adds `--gs` |
| `MSD_ENABLED` | `1`: identifies the MSD workflow; the current C++ program always computes MSD |
| `POSTPROCESS` | `0`: Gs aggregation/plotting is disabled; this does not disable MSD aggregation |
| `CLEANUP_BATCH_DAT` | `1`: remove batch `.dat` files successfully included in the merged MSD output |
| `MSD_POST_OUTDIR` | `<RUNS_DIR>/post_msd`: destination for merged MSD results |
| `PYTHON_BIN` | `python3`: the selected interpreter must have NumPy installed |

Use a separate `RUNS_DIR` for each independent experiment. To preview local commands without running simulations:

```bash
FORCE_LOCAL=1 LOCAL_DRY_RUN=1 L_VALUES="32" BATCHES=1 WALKERS=2 \
  RUNS_DIR="$PWD/runs/preview" bash submit_sweep.sh
```

Reflecting boundaries are the default; set `PERIODIC=1` for periodic boundaries. The SLURM execution script is `lattice_increment.sub`. It selects the compiled executable directly and does not require an additional launcher script.

Static Gs computation is implemented in `gs_online.cpp/.h`. Set `GS_ENABLED=1` to enable it, and additionally set `POSTPROCESS=1` if Gs aggregation and plotting are needed. For direct executable runs, pass `--gs`. The files `<output>.gs_x.dat` and `<output>.gs_y.dat` contain multi-origin displacement statistics in the x and y directions. MSD cleanup does not delete these files.

### Dynamic Submissions

Build first, then preview a limited submission. The executable must exist even for a dry run:

```bash
cd dynamic_ref
bash build.sh
DRY_RUN=1 M_VALUES="200" TAU_VALUES="1000 0" N_RUNS=2 \
  RUNS_DIR="$PWD/outputs_msd" AUTO_POSTPROCESS=0 \
  bash submit_valley_study_size1.sh
```

Remove `DRY_RUN=1` to submit jobs. To inspect completion status only, set `CHECK_ONLY=1` while keeping the same parameter selection and `RUNS_DIR`.

| Submission parameter | Current default |
| --- | --- |
| `M_VALUES` | `200 500 800` |
| `P_VALUES` | `0.500` |
| `TAU_VALUES` | `100000000 1000000 100000 30000 10000 3000 1000 300 100 0` |
| `N_RUNS` / `N_PARTICLES` | 30 runs per parameter combination / 300 particles per run |
| `BATCH_SIZE` | 1 |
| `MAX_TIME` | `max(2500*M*M, 100*tau)`, evaluated for each combination |
| `LINEAR_CUTOFF` / `LOG_SAMPLES` | 256 / 4000 |
| `GAMMA` | Fixed at 1 in the script |
| `DO_GS` / `DO_SOGS` / `DO_MMSD` | 0 / 0 / 0; EMSD is enabled by default |
| `RUNS_DIR` | `dynamic_ref/outputs_dynamic_mu500800` |
| `SKIP_DONE` / `AUTO_POSTPROCESS` | 1 / 1 |
| Partition / time limit | `long` / `7-00:00:00` |

`DO_GS` controls multi-origin Gs, and `DO_SOGS` controls single-origin Gs. The submission entry point passes both switches as 0 by default, so neither `--do-gs` nor `--do-sogs` is added. Automatic postprocessing merges MSD only; it does not run Gs aggregation or plotting. Passing numerical options such as `--gs-bins` does not enable Gs by itself.

These default-off settings apply when using `submit_valley_study_size1.sh` without explicit environment overrides. If `localmc_pbc.sub` is used directly, its `do_gs` fallback is 1: explicitly pass `do_gs=0` to disable it, and keep `do_sogs=0` for single-origin Gs.

Gs computation remains available in the dynamic C++ program and both submission layers. For example, run the following from `dynamic_ref/` to enable both forms:

```bash
DO_GS=1 DO_SOGS=1 RUNS_DIR="$PWD/outputs_gs" \
  bash submit_valley_study_size1.sh
```

To enable only one form, set only its corresponding switch to 1. Use a new output directory so that completion stamps from previous MSD jobs do not cause the runs to be skipped. Raw multi-origin and single-origin Gs data are written to `gs_all_localmc_rbc/` and `sogs_all_localmc_rbc/`, respectively. Gs aggregation and plotting are not automatic; archived postprocessing tools can be restored as needed.

For Gs on a frozen lattice, use the static program's `--gs` option, or set `TAU_VALUES="0"` in the dynamic workflow and enable the required Gs switches. The simulators have different boundary treatments and sampling rules, so align statistical definitions before comparing results.

## 6. Outputs and Postprocessing

Default static output paths:

```text
fix_lattice/runs/sweep_reflect/ref-sweepLP-L{L}-p{p}_{batch}.dat
fix_lattice/runs/sweep_reflect/post_msd/MSD_confined_M{L}_p{p}.txt
```

`aggregate_increment_msd.py` accepts the sweep filenames and older batch filenames, and writes `MSD_confined_M{M}_p{p:.3f}.txt`. It averages the second column (MSD), ignores the input `error` column, and requires identical time grids. Although the merged file labels its first column `t`, that column still represents the static lag `dt`.

The static submission script automatically merges MSD and passes `--cleanup-dat` by default. Only raw files successfully included in the merged result are removed; merged files, logs, and Gs data are retained. A failed simulation prevents aggregation and cleanup, and the SLURM merge job depends on all simulation jobs succeeding. For manual aggregation, add `--cleanup-dat` explicitly. Do not combine runs with different boundary conditions, particle counts, or numbers of lattices per batch in the same input pattern.

Dynamic output for an individual run:

```text
<RUNS_DIR>/emsd_all_localmc_rbc/
  EMSD_localmc_rbc_M20_p0.500_modesmoke_tau100_gamma1_run01.txt
```

A successful SLURM task also writes `stamps/<tag>.done`, which is used to skip completed runs. Use separate `RUNS_DIR` directories for independent experiments: filenames and completion stamps do not encode every setting, such as particle count or total simulation length, and `SKIP_DONE=1` may otherwise skip new work. Merged EMSD files remain in the same directory, with `_runNN` removed from the filename. Their four columns are `t msd_avg msd_sem n_runs`; the standard error is calculated from the sample variance across runs.

`merge_mmsd_localmc_rbc_cpp.py` groups dynamic results by parameter combination. **After merging, it deletes the individual `_runNN.txt` files and retains the merged results and completion stamps in `stamps/`.** For manual merging, run the following without `--keep`:

```bash
# Run from dynamic_ref/ and use the same directory as the submission's RUNS_DIR.
python3 merge_mmsd_localmc_rbc_cpp.py --mode emsd --runs-dir outputs_msd
```

If multi-origin MSD was enabled, also run the merger with `--mode mmsd` on the same output directory. Its corresponding raw run files are likewise removed after merging.

With the default `AUTO_POSTPROCESS=1`, the dynamic submission script automatically merges EMSD and MMSD after the simulation jobs finish, then removes individual run files. When only EMSD was enabled, the MMSD merge may report a missing directory or missing data. Set `AUTO_POSTPROCESS=0` to perform these steps manually later.

## 7. Quasiperiodic Lattices

Both simulators also run on a quasiperiodic (de Bruijn / Penrose-type) lattice in
addition to the square lattice. The quasiperiodic lattice is a finite circular
patch with a 21-fold-symmetric rhombus tiling, generated by the Julia script
`Reticula_Dict_Sitio-Conexiones(1).jl`. Convert its JSON output
(`Lattice_Sites(1).json` and `Lattice_Connections(1).json`) into the plain-text
`.qp` format consumed by the C++ programs:

```bash
python convert_quasiperiodic.py \
  --sites "Lattice_Sites(1).json" \
  --connections "Lattice_Connections(1).json" \
  --output lattice.qp
```

`.qp` format: the first line is `N E` (number of sites and undirected edges); the
next `N` lines are `x y` double coordinates (0-based order); the final `E` lines
are `i j` undirected edges (0-based, deduplicated, `i < j`).

Running on a quasiperiodic lattice:

```bash
# Static (increment MSD):
fix_lattice/build/gnu-linux/lattice_increment \
  --input lattice.qp --p 0.6 --steps 100000 --walkers 100 --lattices 10 -o qp

# Dynamic (EMSD):
dynamic_ref/build/gnu-linux/localmc_pbc \
  --input lattice.qp --p 0.6 --tau 1000 --gamma 1 --run 1 --max-time 100000
```

Notes:

- The quasiperiodic cluster is a finite circle with **no periodic boundaries**
  (there is no PBC because the domain is a circle, not a torus). The particle
  simply random-walks on the finite graph; MSD saturates at long times, which is
  the expected finite-size result, not a bug.
- Bonds are diluted with probability `p`, exactly as for the square lattice. Each
  program prints the number of sites and open bonds at startup.
- `--lattices N` reuses a single `.qp` topology across `N` independent bond-dilution
  realizations; passing several `--input a.qp --input b.qp ...` cycles through
  multiple topologies for ensemble averaging over quasiperiodic realizations.
- The dynamic bond-update rate generalises to `E/tau` (E = number of edges), the
  direct analog of the square lattice's `2*M*(M-1)/tau`.
- Displacements are accumulated as real (double) geometric displacements. Both the
  square and quasiperiodic lattices use unit edge length and mean coordination ~4,
  so MSD magnitudes are directly comparable. However, their bond-percolation
  thresholds `p_c` differ (square is exactly 0.5), so compare exponents and curve
  shapes directly, and treat same-`p` absolute MSD values with that caveat.
- v1 limitation: the directional `Gs` (static `--gs`) and multi-origin / single-origin
  statistics (dynamic `--do-mmsd` / `--do-gs` / `--do-sogs`) are square-lattice only.
  Requesting them with a `.qp` input exits with an error.

The explicitly archived [2026-11-30 exploratory results](fix_lattice/runs/RESULTS_20261130.txt)
include `p = 0.38, 0.50, 0.70`, frozen networks and dynamic `tau = 1000, 10000`,
with 64 walkers and one million steps per condition on the same 5342-site patch.
Raw outputs, MSD/alpha figures, static bond snapshots, geometry checks and
reproduction scripts are saved together. These are single-realization demos,
not an estimate of the percolation threshold or independent-sample error bars.
