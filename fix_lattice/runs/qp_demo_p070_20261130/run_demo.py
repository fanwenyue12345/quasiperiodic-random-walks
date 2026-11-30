#!/usr/bin/env python3
"""Reproduce the one-topology exploratory run; no changes to simulators."""
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STATIC = ROOT / 'fix_lattice/build/gnu-linux/lattice_increment'
DYNAMIC = ROOT / 'dynamic_ref/build/gnu-linux/localmc_pbc'
QP = OUT / 'lattice.qp'
T, N, P = 1_000_000, 64, 0.7


GEOMETRY_METADATA = {'scope': 'Circular quasiperiodic graph only; no square comparison.', 'geometry': {'sites': 5342, 'edges': 10527, 'mean_coordination': 3.941220516660427, 'edge_length_min': 0.9999999999999947, 'edge_length_max': 1.000000000000006, 'centroid': [-0.06481251483782298, 0.047200220827184704], 'radius_max': 36.91225833067152, 'uniform_site_rg2': 668.3696681953595, 'boundary': 'finite circular graph; no PBC, added self-loops or absorption'}, 'notes': ['Same geometric topology, separate random initial bond realizations and walker starts.', 'One frozen bond realization in static; one evolving network history per dynamic tau.', 'Default CLI M=500 shown in QP dynamic logs is an unused square-geometry default (also enters seed); actual loaded graph is 5342 sites.']}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    result = []
    for geometry in ('qp',):
        key = geometry + '_static'
        stem = OUT / key
        geometry_args = ['--input', str(QP), '--p', str(P)]
        command = [str(STATIC)] + geometry_args + [
            '--steps', str(T), '--walkers', str(N), '--lattices', '1',
            '--seed', '7', '--linear-cutoff', '256', '--log-samples', '1200',
            '--output', str(stem)]
        result.append(dict(id=key, geometry=geometry, model='static', tau=None,
                           observable='nonoverlapping_increment_msd', command=command,
                           output=str(stem)+'.dat', seed=7))
        for tau in (1000, 10000):
            key = geometry + '_dynamic_tau' + str(tau)
            directory = OUT / key
            geometry_args = ['--input', str(QP)]
            command = [str(DYNAMIC)] + geometry_args + [
                '--p', str(P), '--tau', str(tau), '--gamma', '1', '--run', '1',
                '--mode', 'demo', '--max-time', str(T), '--n-particles', str(N),
                '--linear-cutoff', '256', '--log-samples', '1200', '--seed-base', '7',
                '--runs-dir', str(directory), '--no-gs', '--no-sogs', '--no-mmsd']
            filename = f'EMSD_localmc_qp_p{P:.3f}_tau{tau}_gamma1_run01.txt'
            result.append(dict(id=key, geometry=geometry, model='dynamic', tau=tau,
                               observable='single_origin_emsd', command=command,
                               output=str(directory/'emsd_all_localmc_rbc'/filename), seed_base=7))
    return result


def run(case):
    print('START', case['id'], flush=True)
    start = time.monotonic()
    path = OUT / (case['id'] + '.log')
    with path.open('w') as log:
        completed = subprocess.run(case['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    case['exit_code'] = completed.returncode
    case['wall_seconds'] = round(time.monotonic()-start, 3)
    case['log'] = str(path)
    output = Path(case['output'])
    if completed.returncode != 0 or not output.exists():
        raise RuntimeError('Simulation failed: %s; inspect %s' % (case['id'], path))
    case['output_sha256'] = digest(output)
    if case['model'] == 'dynamic':
        seed_match = re.search(r'\bseed=(\d+)', path.read_text())
        if seed_match is None:
            raise RuntimeError('Missing actual RNG seed in ' + str(path))
        case['actual_rng_seed'] = int(seed_match.group(1))
    print('DONE', case['id'], case['wall_seconds'], 'seconds', flush=True)
    return case


def main():
    manifest = dict(date='2026-11-30', purpose='Exploratory single-topology demo',
                    steps=T, particles=N, p=P, gamma=1,
                    qp_path=str(QP), qp_sha256=digest(QP),
                    source_sha256={str(path.relative_to(ROOT)):digest(path) for path in
                        [ROOT/'fix_lattice/main_increment.cpp', ROOT/'fix_lattice/lattice.cpp',
                         ROOT/'fix_lattice/lattice.h', ROOT/'dynamic_ref/main_localmc_pbc.cpp']},
                    cases=cases())
    manifest.update(GEOMETRY_METADATA)
    path = OUT/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(run, manifest['cases']):
            path.write_text(json.dumps(manifest, indent=2)+'\n')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    print('ALL COMPLETE', path, flush=True)


if __name__ == '__main__':
    main()
