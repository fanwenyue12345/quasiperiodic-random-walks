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

void print_edgelist(const Graph &);

std::uint32_t order(const Graph &);

std::uint32_t size(const Graph &);

std::uint32_t size(const Graph &, const std::vector<std::uint32_t> &);

std::vector<std::vector<std::uint32_t> > bfs(const Graph &);
std::vector<std::uint32_t> bfs(const Graph &, std::uint32_t);

struct Vertex {
    std::uint32_t x, y;
    std::uint8_t neighbor_count;
    std::uint8_t self_edge_count;
    std::uint32_t neighbor_indices[4];
    Vertex() : x(0), y(0), neighbor_count(0), self_edge_count(0), neighbor_indices() {}
    Vertex(std::uint32_t x, std::uint32_t y) : x(x), y(y), neighbor_count(0), self_edge_count(0), neighbor_indices() {}
};

struct Walker {
    std::uint32_t current_index;
    std::int32_t dx, dy;
    Walker() : current_index(0), dx(0), dy(0) {}
    explicit Walker(std::uint32_t idx) : current_index(idx), dx(0), dy(0) {}
};

struct Lattice {
    std::uint32_t m, n;
    Graph graph;
};

inline void add_edge(Graph &g, const std::uint32_t ui, const std::uint32_t vi) {
    Vertex &u = g[ui];
    Vertex &v = g[vi];
    u.neighbor_indices[u.neighbor_count] = vi;
    u.neighbor_count++;
    v.neighbor_indices[v.neighbor_count] = ui;
    v.neighbor_count++;
}

inline void add_edge(Graph &g, const std::uint32_t ui) {
    Vertex &u = g[ui];
    u.neighbor_indices[u.neighbor_count] = ui;
    u.neighbor_count++;
    u.self_edge_count++;
}

void write_lattice(const Lattice &, const std::string &);
Lattice read_lattice(const std::string &);
#endif //LATTICE_LATTICE_H
