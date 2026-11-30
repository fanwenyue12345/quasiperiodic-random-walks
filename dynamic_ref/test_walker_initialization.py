"""Behavioral regression tests for starts with at least one open RBC bond.

Run with the Python standard library: python3 -m unittest discover -s dynamic_ref
-p test_walker_initialization.py -v
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent


class WalkerInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="walker-init-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binary = Path(cls.temp.name) / "test_walkers"
        harness = Path(cls.temp.name) / "test_walkers.cpp"
        harness.write_text(r'''
#define main simulation_cli_main
#include "main_localmc_pbc.cpp"
#undef main

int main(int argc, char** argv) {
    const int M = 5;
    const int count = 1024;
    std::vector<uint8_t> edges(2 * M * M, 0);
    std::vector<int32_t> row(count), col(count), dx(count, 0), dy(count, 0);
    RNG rng(17);
    const std::string scenario = argv[1];
    if (scenario == "no_exit") {
        try {
            init_walkers(row, col, edges, M, count, rng);
        } catch (const std::runtime_error&) {
            return 0;
        }
        std::cerr << "An all-isolated lattice must reject initialization\n";
        return 1;
    }

    // Two disconnected horizontal bonds, including opposite RBC corners.
    // Their endpoint rows and columns must never be mixed when sampling.
    edges[eidx(0, 0, 0, M)] = 1;
    edges[eidx(M - 1, M - 2, 0, M)] = 1;
    init_walkers(row, col, edges, M, count, rng);
    std::set<std::pair<int, int>> visited;
    for (int a = 0; a < count; ++a) {
        const bool upper_bond = row[a] == 0 && (col[a] == 0 || col[a] == 1);
        const bool lower_bond = row[a] == M - 1 && (col[a] == M - 2 || col[a] == M - 1);
        if (!upper_bond && !lower_bond) {
            std::cerr << "Walker initialized without an exit: ("
                      << row[a] << ", " << col[a] << ")\n";
            return 1;
        }
        visited.insert({row[a], col[a]});
    }
    if (visited.size() != 4) {
        std::cerr << "Initialization must sample both disconnected bonds\n";
        return 1;
    }
    if (scenario == "one_step") {
        walkers_step(row, col, dx, dy, edges, M, count, rng);
        if (sample_msd_t0(dx, dy, count) != 1.0) {
            std::cerr << "Every walker must move one unit on the fixed open bonds\n";
            return 1;
        }
        walkers_step(row, col, dx, dy, edges, M, count, rng);
        if (sample_msd_t0(dx, dy, count) != 0.0) {
            std::cerr << "Walkers must return after two steps on isolated bonds\n";
            return 1;
        }
    }
    return 0;
}
''', encoding="utf-8")
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-std=c++11", "-O0",
             "-I", str(ROOT), str(harness), "-o", str(cls.binary)],
            check=True, capture_output=True, text=True,
        )

    def run_scenario(self, scenario):
        result = subprocess.run([str(self.binary), scenario], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_start_has_an_exit_on_disconnected_lattice(self):
        self.run_scenario("sparse")

    def test_all_isolated_lattice_is_rejected(self):
        self.run_scenario("no_exit")

    def test_walkers_move_and_return_on_isolated_boundary_bonds(self):
        self.run_scenario("one_step")
