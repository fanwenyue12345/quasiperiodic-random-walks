#include "lattice.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

// Diagnostic only: use the production graph loader and the production seed
// initialization. Each invocation reconstructs lattice 1 before walker draws.
int main(int argc, char **argv) {
    try {
        if (argc != 4) {
            throw std::runtime_error("usage: export_static_graphs INPUT.qp OUTPUT.qp P");
        }
        const double p = std::stod(argv[3]);
        std::seed_seq sequence{7};
        std::mt19937 generator;
        generator.seed(sequence);
        const Lattice lattice = quasiperiodic_lattice(argv[1], p, generator);

        std::uint64_t edge_count = 0;
        for (std::uint32_t u = 0; u < lattice.graph.size(); ++u) {
            for (const auto v : lattice.graph[u].neighbor_indices) {
                if (u == v) throw std::runtime_error("unexpected self-loop in QP");
                if (u < v) ++edge_count;
            }
        }

        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("cannot open snapshot output");
        output << lattice.graph.size() << ' ' << edge_count << '\n';
        output << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (const auto &vertex : lattice.graph) {
            output << vertex.x << ' ' << vertex.y << '\n';
        }
        for (std::uint32_t u = 0; u < lattice.graph.size(); ++u) {
            for (const auto v : lattice.graph[u].neighbor_indices) {
                if (u < v) output << u << ' ' << v << '\n';
            }
        }
        if (!output) throw std::runtime_error("failed while writing snapshot");
        std::cout << lattice.graph.size() << ' ' << edge_count << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
