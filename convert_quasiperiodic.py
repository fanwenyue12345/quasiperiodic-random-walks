#!/usr/bin/env python3
"""Convert quasiperiodic lattice JSON (Lattice_Sites + Lattice_Connections)
into a plain-text .qp file consumed by the C++ simulators.

.qp format:
    N E
    x_0 y_0        (N lines, 0-based, double coords)
    i j            (E lines, i < j, deduplicated undirected edges, 0-based)
"""
import argparse
import json


def convert(sites_path, conns_path, out_path):
    with open(sites_path) as f:
        sites = json.load(f)
    with open(conns_path) as f:
        conns = json.load(f)

    n = len(sites)
    coords = [(float(a), float(b)) for a, b in sites]

    # Connections use 1-based indices; build deduplicated undirected edge set.
    edges = set()
    adj = {int(k) - 1: {int(x) - 1 for x in v} for k, v in conns.items()}
    for i, nbrs in adj.items():
        for j in nbrs:
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("edge index out of range: %d-%d" % (i, j))
            if i == j:
                continue
            if i not in adj.get(j, set()):
                raise ValueError("asymmetric edge: %d -> %d" % (i, j))
            edges.add((i, j) if i < j else (j, i))

    edges = sorted(edges)
    with open(out_path, "w") as f:
        f.write("%d %d\n" % (n, len(edges)))
        for x, y in coords:
            f.write("%r %r\n" % (x, y))
        for i, j in edges:
            f.write("%d %d\n" % (i, j))
    return n, len(edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True)
    ap.add_argument("--connections", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    n, e = convert(args.sites, args.connections, args.output)
    print("wrote %s: %d sites, %d edges" % (args.output, n, e))


if __name__ == "__main__":
    main()
