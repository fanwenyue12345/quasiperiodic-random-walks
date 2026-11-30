//
// Created by farrelljd on 26/02/2026.
//

#ifndef LATTICE_LATTICE_H
#define LATTICE_LATTICE_H
#include <cstdint>
#include <random>
#include <string>
#include <vector>



struct Vertex;
struct Walker;
typedef std::vector<Vertex> Graph;
struct Lattice;

Lattice square_lattice(std::uint32_t m, std::uint32_t n, double p, bool periodic, std::mt19937 &gen);

Lattice quasiperiodic_lattice(const std::string &path, double p, std::mt19937 &gen);

void print_edgelist(const Graph &);

std::uint32_t order(const Graph &);

std::uint32_t size(const Graph &);

std::uint32_t size(const Graph &, const std::vector<std::uint32_t> &);

std::vector<std::vector<std::uint32_t> > bfs(const Graph &);
std::vector<std::uint32_t> bfs(const Graph &, std::uint32_t);

struct Vertex {
    double x, y;
    std::uint8_t self_edge_count;
    std::vector<std::uint32_t> neighbor_indices;
    Vertex() : x(0.0), y(0.0), self_edge_count(0), neighbor_indices() {}
    Vertex(double x, double y) : x(x), y(y), self_edge_count(0), neighbor_indices() {}
    std::uint32_t neighbor_count() const {
        return static_cast<std::uint32_t>(neighbor_indices.size());
    }
};

struct Walker {
    std::uint32_t current_index;
    double dx, dy;
    Walker() : current_index(0), dx(0.0), dy(0.0) {}
    explicit Walker(std::uint32_t idx) : current_index(idx), dx(0.0), dy(0.0) {}
};

struct Lattice {
    std::uint32_t m, n;
    bool periodic;
    Graph graph;
};

inline void add_edge(Graph &g, const std::uint32_t ui, const std::uint32_t vi) {
    g[ui].neighbor_indices.push_back(vi);
    g[vi].neighbor_indices.push_back(ui);
}

inline void add_edge(Graph &g, const std::uint32_t ui) {
    g[ui].neighbor_indices.push_back(ui);
    g[ui].self_edge_count++;
}

void write_lattice(const Lattice &, const std::string &);
Lattice read_lattice(const std::string &);
#endif //LATTICE_LATTICE_H
