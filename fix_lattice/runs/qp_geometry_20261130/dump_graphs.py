#!/usr/bin/env python3
"""Reconstruct actual static first-lattice bonds and rank every component.

All writes stay in this diagnostic directory. Production source is linked,
never copied into a replacement sampler or modified.
"""
from collections import deque
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
SNAPSHOTS = BASE / "snapshots"
SOURCE = ROOT / "fix_lattice"
CASES = (
    ("p038", 0.38, "qp_demo_p038_20261130", 3956),
    ("p050", 0.5, "qp_demo_20261130", 5226),
    ("p070", 0.7, "qp_demo_p070_20261130", 7369),
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_graph(path):
    with Path(path).open() as handle:
        n_sites, n_edges = map(int, handle.readline().split())
        coordinates = [tuple(map(float, handle.readline().split())) for _ in range(n_sites)]
        edges = [tuple(map(int, handle.readline().split())) for _ in range(n_edges)]
        if handle.read().strip():
            raise ValueError("Unexpected extra content: " + str(path))
    if len(set(edges)) != len(edges):
        raise ValueError("Duplicate undirected edges")
    if any(not (0 <= u < v < n_sites) for u, v in edges):
        raise ValueError("Invalid node ids or noncanonical edge")
    return coordinates, edges


def component_stats(stem, p, coordinates, edges, all_edge_count):
    adjacency = [[] for _ in coordinates]
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    seen = [False] * len(coordinates)
    components = []
    for start in range(len(coordinates)):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([start])
        nodes = []
        while queue:
            u = queue.popleft()
            nodes.append(u)
            for v in adjacency[u]:
                if not seen[v]:
                    seen[v] = True
                    queue.append(v)
        components.append(nodes)
    components.sort(key=lambda nodes: (-len(nodes), min(nodes)))
    ranks = [-1] * len(coordinates)
    for rank, nodes in enumerate(components):
        for u in nodes:
            ranks[u] = rank
    assert all(rank >= 0 for rank in ranks)
    assert sum(map(len, components)) == len(coordinates)
    assert sum(map(len, adjacency)) == 2 * len(edges)
    assert all(ranks[u] == ranks[v] for u, v in edges)
    membership = SNAPSHOTS / f"{stem}_components.txt"
    with membership.open("w") as handle:
        handle.write("# node_id component_rank\n")
        handle.write("# rank 0 = largest; decreasing size, ties by minimum node_id\n")
        for u, rank in enumerate(ranks):
            handle.write(f"{u} {rank}\n")
    sizes = [len(nodes) for nodes in components]
    padded_sizes = sizes + [0, 0, 0]
    return {
        "p": p, "sites": len(coordinates), "open_edges": len(edges),
        "candidate_edges": all_edge_count, "open_edge_fraction": len(edges) / all_edge_count,
        "n_components": len(components), "isolated_sites": sum(size == 1 for size in sizes),
        "largest_component": padded_sizes[0], "second_component": padded_sizes[1],
        "third_component": padded_sizes[2], "largest_component_fraction": sizes[0] / len(coordinates),
        "component_sizes_by_rank": sizes,
        "component_min_node_id_by_rank": [min(nodes) for nodes in components],
        "components_file": str(membership.relative_to(BASE)),
        "rank_convention": "0-based; descending size; ties by ascending minimum node id",
        "components_sha256": sha256(membership),
    }


def main():
    SNAPSHOTS.mkdir(exist_ok=True)
    source_files = [SOURCE / "main_increment.cpp", SOURCE / "lattice.cpp", SOURCE / "lattice.h"]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in source_files}
    validation = []
    for stem, p, directory, expected_edges in CASES:
        demo = BASE.parent / directory
        manifest_path = demo / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["p"] == p
        assert all(manifest["source_sha256"][key] == value for key, value in source_hashes.items())
        graph_path = demo / "lattice.qp"
        assert sha256(graph_path) == manifest["qp_sha256"]
        static_case, = [case for case in manifest["cases"] if case["model"] == "static"]
        assert static_case["seed"] == 7
        command = static_case["command"]
        assert command[command.index("--lattices") + 1] == "1"
        assert command[command.index("--seed") + 1] == "7"
        assert float(command[command.index("--p") + 1]) == p
        log_path = demo / "qp_static.log"
        match = re.search(r"lattice 1: (\d+) sites, (\d+) open bonds", log_path.read_text())
        assert match is not None and int(match.group(2)) == expected_edges
        validation.append({"stem": stem, "p": p, "manifest": str(manifest_path),
                           "manifest_sha256": sha256(manifest_path), "log": str(log_path),
                           "log_sha256": sha256(log_path), "logged_sites": int(match.group(1)),
                           "logged_open_edges": expected_edges, "topology_sha256": sha256(graph_path),
                           "source_hashes_match": True, "seed": 7})
    assert len({record["topology_sha256"] for record in validation}) == 1

    original_qp = BASE.parent / "qp_demo_20261130" / "lattice.qp"
    full_qp = SNAPSHOTS / "full.qp"
    shutil.copyfile(original_qp, full_qp)
    coordinates, full_edges = load_graph(full_qp)
    original_edges = set(full_edges)
    binary = BASE / "export_static_graphs"
    compile_command = ["/usr/bin/clang++", "-std=c++14", "-O2", "-I", str(SOURCE),
                       str(BASE / "export_static_graphs.cpp"), str(SOURCE / "lattice.cpp"),
                       "-o", str(binary)]
    subprocess.run(compile_command, check=True)
    compiler_version = subprocess.check_output(["/usr/bin/clang++", "--version"], text=True).splitlines()[0]
    stats = {"full": component_stats("full", 1.0, coordinates, full_edges, len(full_edges))}
    records = [{"stem": "full", "p": 1.0, "snapshot": "snapshots/full.qp",
                "method": "byte-for-byte copy of original undiluted topology", "sha256": sha256(full_qp)}]
    edge_sets = []
    for record in validation:
        stem, p = record["stem"], record["p"]
        snapshot = SNAPSHOTS / f"{stem}.qp"
        command = [str(binary), str(original_qp), str(snapshot), str(p)]
        completed = subprocess.run(command, check=True, text=True, capture_output=True)
        points, edges = load_graph(snapshot)
        assert points == coordinates
        assert set(edges) <= original_edges
        assert len(edges) == record["logged_open_edges"]
        assert len(points) == record["logged_sites"]
        edge_sets.append(set(edges))
        record.update({"snapshot": str(snapshot.relative_to(BASE)), "sha256": sha256(snapshot),
                       "command": command, "program_stdout": completed.stdout.strip(),
                       "edge_count_matches_original_log": True,
                       "coordinates_and_node_ids_preserved": True})
        records.append(record)
        stats[stem] = component_stats(stem, p, points, edges, len(full_edges))
    assert edge_sets[0] <= edge_sets[1] <= edge_sets[2] <= original_edges
    snapshot_manifest = {
        "purpose": "Exact reconstruction of the first static graph before walker random draws",
        "scope": "Circular QP only; no new random topology and no simulation rerun",
        "source_sha256": source_hashes, "topology_sha256": sha256(full_qp),
        "rng": "std::seed_seq{7}; std::mt19937 gen; gen.seed(sequence); reset separately for each p",
        "production_loader": "fix_lattice/lattice.cpp::quasiperiodic_lattice",
        "compile_command": compile_command, "compiler": compiler_version,
        "diagnostic_cpp_sha256": sha256(BASE / "export_static_graphs.cpp"),
        "diagnostic_binary_sha256": sha256(binary),
        "driver_sha256": sha256(Path(__file__)),
        "qp_format": "N E; N x y double coordinates (node id is row index); E undirected i j edges with i<j",
        "components_format": "Two integer columns: node_id component_rank; rank 0 largest; descending size then ascending minimum node id",
        "all_component_counts_include_isolated_sites": True,
        "edge_sets_nested_under_same_seed": True,
        "note": "This reconstructs static first-lattice bond states only, not the dynamic networks. Serialized edge row order may differ; node IDs, coordinates and open edge sets are preserved.",
        "snapshots": records,
    }
    (BASE / "component_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (BASE / "snapshot_manifest.json").write_text(json.dumps(snapshot_manifest, indent=2) + "\n")
    print(json.dumps({key: {name: value[name] for name in ("p", "sites", "open_edges", "n_components", "isolated_sites", "largest_component", "second_component", "third_component")} for key, value in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
