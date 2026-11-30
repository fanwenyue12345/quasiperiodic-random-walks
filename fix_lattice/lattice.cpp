//
// Created by farrelljd on 26/02/2026.
//

#include "lattice.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <vector>

Lattice square_lattice(const std::uint32_t m, const std::uint32_t n, const double p, const bool periodic,
                       std::mt19937 &gen) {
    Graph lattice(m * n);

    for (std::uint32_t i = 0; i < m; i++) {
        for (std::uint32_t j = 0; j < n; j++) {
            const std::uint32_t index = n * i + j;
            lattice[index] = Vertex(i, j);
        }
    }

    std::uniform_real_distribution<double> bond_dist(0.0, 1.0);

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            const std::uint32_t u_i = n * i + j;
            const std::uint32_t v_i = n * ((i + 1) % m) + j;
            const std::uint32_t w_i = n * i + (j + 1) % n;
            // vertical (downward) bond
            if ((periodic and m > 2) or i + 1 != m) {
                if (bond_dist(gen) <= p) {
                    add_edge(lattice, u_i, v_i);
                }
            } else if (!periodic) {
                // bottom boundary: reflecting self-loop
                if (bond_dist(gen) <= p) {
                    add_edge(lattice, u_i);
                }
            }
            // horizontal (rightward) bond
            if ((periodic and n > 2) or j + 1 != n) {
                if (bond_dist(gen) <= p) {
                    add_edge(lattice, u_i, w_i);
                }
            } else if (!periodic) {
                // right boundary: reflecting self-loop
                if (bond_dist(gen) <= p) {
                    add_edge(lattice, u_i);
                }
            }
            // reflection self-loops for top and left boundaries
            if (!periodic) {
                if (i == 0 && bond_dist(gen) <= p) {
                    add_edge(lattice, u_i);
                }
                if (j == 0 && bond_dist(gen) <= p) {
                    add_edge(lattice, u_i);
                }
            }
        }
    }
    return {m, n, periodic, lattice};
}


void print_edgelist(const Graph &lattice) {
    for (std::size_t vertex_index = 0; vertex_index < lattice.size(); ++vertex_index) {
        const Vertex &vertex = lattice[vertex_index];
        printf("(%g %g): (", vertex.x, vertex.y);
        for (std::uint32_t i = 0; i < vertex.neighbor_count(); i++) {
            printf("(%g %g),", lattice[vertex.neighbor_indices[i]].x,
                   lattice[vertex.neighbor_indices[i]].y);
        }
        printf(")\n");
    }
}

std::uint32_t order(const Graph &lattice) { return lattice.size(); }

std::uint32_t size(const Graph &lattice) {
    std::uint32_t size = 0;
    for (const auto &v: lattice) {
        size += v.neighbor_count();
    }
    return size / 2;
}

std::uint32_t size(const Graph &lattice, const std::vector<std::uint32_t> &nbunch) {
    std::uint32_t size = 0;
    for (const auto &vi: nbunch) {
        size += lattice[vi].neighbor_count();
    }
    return size / 2;
}

std::vector<std::vector<std::uint32_t> > bfs(const Graph &lattice) {
    std::vector<bool> visited(lattice.size(), false);
    std::vector<std::vector<std::uint32_t> > components(0);
    for (std::size_t i = 0; i < lattice.size(); i++) {
        if (visited[i]) continue;
        components.emplace_back();
        auto &component = components.back();
        std::deque<std::uint32_t> queue;
        queue.push_back(i);
        component.push_back(i);
        visited[i] = true;
        for (; !queue.empty(); queue.pop_front()) {
            const std::uint32_t u = queue.front();
            for (std::uint32_t j = 0; j < lattice[u].neighbor_count(); j++) {
                auto v = lattice[u].neighbor_indices[j];
                if (visited[v]) continue;
                queue.push_back(v);
                visited[v] = true;
                component.push_back(v);
            }
        }
    }
    std::sort(
        components.begin(), components.end(),
        [](const std::vector<std::uint32_t> &a, const std::vector<std::uint32_t> &b) {
            return a.size() > b.size();
        });
    return components;
}

std::vector<std::uint32_t> bfs(const Graph &lattice, const std::uint32_t start) {
    std::vector<bool> visited(lattice.size(), false);
    std::vector<std::uint32_t> component(0);
    std::deque<std::uint32_t> queue;
    queue.push_back(start);
    component.push_back(start);
    visited[start] = true;
    for (; !queue.empty(); queue.pop_front()) {
        const std::uint32_t u = queue.front();
        for (std::uint32_t j = 0; j < lattice[u].neighbor_count(); j++) {
            auto v = lattice[u].neighbor_indices[j];
            if (visited[v]) continue;
            queue.push_back(v);
            visited[v] = true;
            component.push_back(v);
        }
    }
    return component;
}


void write_lattice(const Lattice &lattice, const std::string &filename) {
    std::ofstream ofs(filename);
    ofs << lattice.m << ' ' << lattice.n << std::endl;
    for (std::uint32_t i = 0; i < lattice.graph.size(); i++) {
        const Vertex &u = lattice.graph[i];
        for (std::uint32_t b = 0; b < u.neighbor_count(); b++) {
            const std::uint32_t j = u.neighbor_indices[b];
            if (i > j) continue;
            ofs << i << ' ' << j << std::endl;
        }
    }
    ofs.close();
}

Lattice read_lattice(const std::string &filename) {
    std::ifstream file(filename);
    std::uint32_t m = 0;
    std::uint32_t n = 0;
    file >> m >> n;

    Graph graph(m * n);

    for (std::uint32_t i = 0; i < m; i++) {
        for (std::uint32_t j = 0; j < n; j++) {
            const std::uint32_t index = n * i + j;
            graph[index] = Vertex(i, j);
        }
    }

    std::uint32_t u = 0;
    std::uint32_t v = 0;
    while (file >> u >> v) {
        add_edge(graph, u, v);
    }
    file.close();
    return {m, n, false, graph};
}

Lattice quasiperiodic_lattice(const std::string &path, const double p, std::mt19937 &gen) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open .qp file: " + path);
    std::uint32_t num_sites = 0;
    std::uint32_t num_edges = 0;
    file >> num_sites >> num_edges;
    if (!file) throw std::runtime_error("malformed .qp header: " + path);

    Graph graph(num_sites);
    for (std::uint32_t i = 0; i < num_sites; i++) {
        double x = 0.0, y = 0.0;
        file >> x >> y;
        graph[i] = Vertex(x, y);
    }
    if (!file) throw std::runtime_error("malformed .qp coordinates: " + path);

    std::uniform_real_distribution<double> bond_dist(0.0, 1.0);
    for (std::uint32_t e = 0; e < num_edges; e++) {
        std::uint32_t u = 0, v = 0;
        file >> u >> v;
        if (!file) throw std::runtime_error("malformed .qp edge list: " + path);
        if (u >= num_sites || v >= num_sites)
            throw std::runtime_error("edge index out of range in .qp file: " + path);
        if (bond_dist(gen) <= p) add_edge(graph, u, v);
    }
    file.close();
    // m,n carry the site count as a box-size placeholder; periodic=false => no PBC.
    return {num_sites, num_sites, false, graph};
}
