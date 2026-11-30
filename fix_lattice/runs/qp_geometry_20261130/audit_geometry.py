#!/usr/bin/env python3
"""Audit the existing QP embedding without changing its coordinates or edges.

Requires Python 3, NumPy, and SciPy. By default, reads snapshots/full.qp next
to this script and writes geometry_audit.json next to this script. This is a
finite-sample geometry check, not a proof of quasiperiodicity or a validation
of the Julia generator for every parameter and random center.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import cKDTree


def read_qp(path):
    with path.open() as stream:
        n_sites, n_edges = map(int, next(stream).split())
        coordinates = np.array(
            [list(map(float, next(stream).split())) for _ in range(n_sites)]
        )
        edges = np.loadtxt(stream, dtype=int).reshape(-1, 2)
    if coordinates.shape != (n_sites, 2) or edges.shape != (n_edges, 2):
        raise ValueError("QP header does not match coordinate/edge row counts")
    if not np.isfinite(coordinates).all():
        raise ValueError("Nonfinite input coordinates")
    if not ((edges >= 0) & (edges < n_sites)).all():
        raise ValueError("Edge endpoint outside the node index range")
    return coordinates, edges


def cross(first, second):
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]


def enumerate_faces(coordinates, edges):
    """Follow directed edges with the face on the left in the given embedding."""
    adjacency = [[] for _ in coordinates]
    for first, second in edges:
        adjacency[first].append(int(second))
        adjacency[second].append(int(first))
    for node, neighbors in enumerate(adjacency):
        neighbors.sort(
            key=lambda other: np.arctan2(
                coordinates[other, 1] - coordinates[node, 1],
                coordinates[other, 0] - coordinates[node, 0],
            )
        )
    slots = [{neighbor: i for i, neighbor in enumerate(ns)} for ns in adjacency]

    reached = set()
    component_sizes = []
    for start in range(len(coordinates)):
        if start in reached:
            continue
        pending = [start]
        reached.add(start)
        size = 0
        while pending:
            node = pending.pop()
            size += 1
            for neighbor in adjacency[node]:
                if neighbor not in reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
        component_sizes.append(size)

    visited = set()
    faces = []
    for first, second in edges:
        for first, second in [(int(first), int(second)), (int(second), int(first))]:
            if (first, second) in visited:
                continue
            start = (first, second)
            vertices = []
            while (first, second) not in visited:
                visited.add((first, second))
                vertices.append(first)
                first, second = (
                    second,
                    adjacency[second][(slots[second][first] - 1) % len(adjacency[second])],
                )
            if (first, second) != start:
                raise ValueError("Directed-face walk did not close at its start")
            points = coordinates[vertices]
            area = 0.5 * np.sum(
                points[:, 0] * np.roll(points[:, 1], -1)
                - points[:, 1] * np.roll(points[:, 0], -1)
            )
            faces.append((vertices, float(area)))
    return faces, len(visited), sorted(component_sizes, reverse=True)


def audit(coordinates, edges, distance_tolerance, parallel_tolerance, area_tolerance):
    n_sites, n_edges = len(coordinates), len(edges)
    self_loops = int(np.sum(edges[:, 0] == edges[:, 1]))
    duplicate_edges = n_edges - len(set(map(tuple, np.sort(edges, axis=1))))
    if self_loops or duplicate_edges:
        raise ValueError("Self-loops or duplicate edges prevent a simple-graph face audit")

    vectors = coordinates[edges[:, 1]] - coordinates[edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    midpoints = (coordinates[edges[:, 0]] + coordinates[edges[:, 1]]) / 2
    if np.any(lengths <= distance_tolerance):
        raise ValueError("Zero-length or near-zero-length edges")
    node_tree = cKDTree(coordinates)
    near_duplicates = len(node_tree.query_pairs(distance_tolerance))

    faces, covered_edges, component_sizes = enumerate_faces(coordinates, edges)
    bounded = [(vertices, area) for vertices, area in faces if area > area_tolerance]
    outer = [(vertices, area) for vertices, area in faces if area < -area_tolerance]
    zero_faces = sum(abs(area) <= area_tolerance for _, area in faces)
    quadrilaterals = [coordinates[vertices] for vertices, _ in bounded if len(vertices) == 4]
    corner_error = max(
        (float(np.linalg.norm(q[0] + q[2] - q[1] - q[3])) for q in quadrilaterals),
        default=None,
    )

    # Intersecting segments have midpoint separation no greater than the sum
    # of their half lengths. The maximum input edge length is a safe radius.
    pairs = np.array(
        sorted(cKDTree(midpoints).query_pairs(float(lengths.max() + distance_tolerance))),
        dtype=int,
    ).reshape(-1, 2)
    first, second = pairs.T
    first_edges, second_edges = edges[first], edges[second]
    nonadjacent = np.all(first_edges[:, :, None] != second_edges[:, None, :], axis=(1, 2))
    first, second = first[nonadjacent], second[nonadjacent]
    p = coordinates[edges[first, 0]]
    q = coordinates[edges[second, 0]]
    r, s = vectors[first], vectors[second]
    difference = q - p
    denominator = cross(r, s)
    nonparallel = np.abs(denominator) > parallel_tolerance
    first_parameter = np.full(len(first), np.nan)
    second_parameter = np.full(len(first), np.nan)
    first_parameter[nonparallel] = cross(difference, s)[nonparallel] / denominator[nonparallel]
    second_parameter[nonparallel] = cross(difference, r)[nonparallel] / denominator[nonparallel]
    # These parameters are dimensionless. All input edges are unit length;
    # use the same numerical threshold for endpoint exclusion.
    tol = distance_tolerance
    proper_crossings = (
        nonparallel
        & (first_parameter > tol) & (first_parameter < 1 - tol)
        & (second_parameter > tol) & (second_parameter < 1 - tol)
    )
    nonadjacent_contacts = (
        nonparallel
        & (first_parameter >= -tol) & (first_parameter <= 1 + tol)
        & (second_parameter >= -tol) & (second_parameter <= 1 + tol)
    )
    collinear = (~nonparallel) & (np.abs(cross(difference, r)) < tol)
    squared_length = np.sum(r * r, axis=1)
    start_parameter = np.sum(difference * r, axis=1) / squared_length
    end_parameter = start_parameter + np.sum(s * r, axis=1) / squared_length
    overlaps = collinear & (
        np.minimum(np.maximum(start_parameter, end_parameter), 1)
        - np.maximum(np.minimum(start_parameter, end_parameter), 0) > tol
    )

    edges_through_nodes = 0
    for index, (first, second) in enumerate(edges):
        candidates = np.array(
            node_tree.query_ball_point(midpoints[index], lengths[index] / 2 + tol), dtype=int
        )
        candidates = candidates[(candidates != first) & (candidates != second)]
        if len(candidates) == 0:
            continue
        difference = coordinates[candidates] - coordinates[first]
        parameter = np.sum(difference * vectors[index], axis=1) / lengths[index] ** 2
        distance = np.abs(
            difference[:, 0] * vectors[index, 1] - difference[:, 1] * vectors[index, 0]
        ) / lengths[index]
        if np.any((parameter > tol) & (parameter < 1 - tol) & (distance < tol)):
            edges_through_nodes += 1

    angles = np.mod(np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])), 180)
    angles[np.isclose(angles, 180)] = 0
    angle_values, angle_counts = np.unique(np.round(angles, 5), return_counts=True)
    result = {
        "sites": n_sites,
        "edges": n_edges,
        "self_loops": self_loops,
        "duplicate_undirected_edges": duplicate_edges,
        "near_duplicate_coordinate_pairs": near_duplicates,
        "connected_components": len(component_sizes),
        "component_sizes": component_sizes,
        "directed_edges_covered": covered_edges,
        "faces_including_outer": len(faces),
        "bounded_face_size_counts": dict(sorted(Counter(len(v) for v, _ in bounded).items())),
        "outer_faces": [{"boundary_edges": len(v), "signed_area": a} for v, a in outer],
        "zero_area_faces": zero_faces,
        "euler_sites_minus_edges_plus_faces": n_sites - n_edges + len(faces),
        "quadrilateral_opposite_corner_sum_max_error": corner_error,
        "edge_length_min": float(lengths.min()),
        "edge_length_max": float(lengths.max()),
        "candidate_nonadjacent_edge_pairs": len(nonadjacent.nonzero()[0]),
        "proper_nonadjacent_crossings": int(proper_crossings.sum()),
        "nonadjacent_contacts_including_crossings": int(nonadjacent_contacts.sum()),
        "collinear_edge_overlaps": int(overlaps.sum()),
        "edges_passing_through_other_nodes": edges_through_nodes,
        "undirected_angle_count": len(angle_values),
        "undirected_angles_degrees_rounded_5dp": angle_values.tolist(),
        "edge_counts_per_angle": angle_counts.tolist(),
    }
    result["passes_finite_unit_rhombus_patch_checks"] = bool(
        near_duplicates == 0 and len(component_sizes) == 1
        and covered_edges == 2 * n_edges and len(outer) == 1 and zero_faces == 0
        and n_sites - n_edges + len(faces) == 2
        and len(bounded) > 0 and all(len(v) == 4 for v, _ in bounded)
        and corner_error is not None and corner_error < tol
        and np.max(np.abs(lengths - 1)) < tol
        and not nonadjacent_contacts.any() and not overlaps.any()
        and edges_through_nodes == 0
    )
    return result


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=directory / "snapshots/full.qp")
    parser.add_argument("--output", type=Path, default=directory / "geometry_audit.json")
    args = parser.parse_args()
    source = args.input.resolve()
    coordinates, edges = read_qp(source)
    distance_tolerance = 1e-9
    parallel_tolerance = 1e-10
    area_tolerance = 1e-10
    result = audit(coordinates, edges, distance_tolerance, parallel_tolerance, area_tolerance)
    try:
        source_label = str(source.relative_to(directory))
    except ValueError:
        source_label = str(source)
    report = {
        "schema_version": 1,
        "source": source_label,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "tolerances": {
            "coordinate_distance_and_unit_length": distance_tolerance,
            "endpoint_parameter": distance_tolerance,
            "parallel_cross_product": parallel_tolerance,
            "face_area": area_tolerance,
            "angle_rounding_decimal_places": 5,
        },
        "methods": [
            "Parse the existing QP coordinates and undirected edges without changing either.",
            "Check duplicate edges, self-loops, coordinate proximity, and graph components.",
            "Sort neighbors by angle and walk all directed half-edges, keeping each face on the left.",
            "Count signed-area faces; test Euler identity, four sides, unit edge lengths, and equal diagonal midpoints.",
            "Use edge-midpoint KD-tree candidates then segment orientation/parameter tests for nonadjacent intersections and overlap.",
            "Use node KD-tree candidates and point-to-line tests for edges passing through other nodes.",
            "Count distinct undirected edge angles modulo 180 degrees after rounding to five decimal places.",
        ],
        "scope": [
            "Checks this specific finite input embedding only; does not alter or regenerate it.",
            "No evidence of internal holes, crossing edges, or malformed rhombus faces was found when the checks pass.",
            "This is not a mathematical proof of quasiperiodicity or exact global rotational symmetry.",
            "This does not validate the Julia generator for all random centers, numerical precision choices, Alpha_Value values, or NSides values.",
            "The checks do not audit walker dynamics, bond-update dynamics, or MSD analysis.",
        ],
        "results": result,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))
    print("Saved", args.output.resolve())
    if not result["passes_finite_unit_rhombus_patch_checks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
