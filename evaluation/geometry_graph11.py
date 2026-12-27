from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "source_data" / "dataset_sparam_reflection_v4_frequency_aligned_clean.npz"
OUTPUT_DIR = ROOT / "topology_label"
LABELS_PATH = OUTPUT_DIR / "project_topology_labels.npz"
CSV_PATH = OUTPUT_DIR / "project_topology_labels.csv"
MANIFEST_PATH = OUTPUT_DIR / "project_topology_manifest.json"

CELL_PERIOD_MM = 12.0
GENE_LIMIT_MM = 4.5
STRIP_WIDTH_MM = 1.5
CONTACT_TOLERANCE_MM = 1e-9
SENSITIVITY_BAND_MM = 0.05
ACTIVE_LENGTH_TOLERANCE_MM = 1e-9
SIDE_TOLERANCE_MM = 1e-6

SIDE_ORDER = {"L": 0, "R": 1, "B": 2, "T": 3, "I": 4}
SIDE_BIT = {"L": 1, "R": 2, "B": 4, "T": 8, "I": 0}
NEIGHBOR_TRANSLATIONS = tuple(
    (dx, dy)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    if (dx, dy) != (0, 0)
)


def endpoint_side(point: np.ndarray) -> str:
    x, y = map(float, point)
    matches = []
    if abs(x + GENE_LIMIT_MM) <= SIDE_TOLERANCE_MM:
        matches.append("L")
    if abs(x - GENE_LIMIT_MM) <= SIDE_TOLERANCE_MM:
        matches.append("R")
    if abs(y + GENE_LIMIT_MM) <= SIDE_TOLERANCE_MM:
        matches.append("B")
    if abs(y - GENE_LIMIT_MM) <= SIDE_TOLERANCE_MM:
        matches.append("T")
    if len(matches) > 1:
        raise ValueError(f"corner endpoint is outside the current protocol: {point.tolist()}")
    return matches[0] if matches else "I"


def node_type(segment: np.ndarray) -> str:
    sides = sorted((endpoint_side(segment[0]), endpoint_side(segment[1])), key=SIDE_ORDER.__getitem__)
    return "".join(sides)


def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def point_segment_distance(point: np.ndarray, segment: np.ndarray) -> float:
    start, end = segment
    direction = end - start
    denominator = float(direction @ direction)
    if denominator <= ACTIVE_LENGTH_TOLERANCE_MM**2:
        return float(np.linalg.norm(point - start))
    parameter = float(np.clip(((point - start) @ direction) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + parameter * direction)))


def segments_intersect(first: np.ndarray, second: np.ndarray) -> bool:
    a, b = first
    c, d = second
    o1, o2 = orientation(a, b, c), orientation(a, b, d)
    o3, o4 = orientation(c, d, a), orientation(c, d, b)
    epsilon = 1e-10
    if o1 * o2 < -epsilon and o3 * o4 < -epsilon:
        return True

    def on_segment(start: np.ndarray, end: np.ndarray, point: np.ndarray) -> bool:
        return (
            abs(orientation(start, end, point)) <= epsilon
            and np.all(point >= np.minimum(start, end) - epsilon)
            and np.all(point <= np.maximum(start, end) + epsilon)
        )

    return (
        on_segment(a, b, c)
        or on_segment(a, b, d)
        or on_segment(c, d, a)
        or on_segment(c, d, b)
    )


def segments_properly_cross(first: np.ndarray, second: np.ndarray) -> bool:
    a, b = first
    c, d = second
    epsilon = 1e-10
    return (
        orientation(a, b, c) * orientation(a, b, d) < -epsilon
        and orientation(c, d, a) * orientation(c, d, b) < -epsilon
    )


def segment_distance(first: np.ndarray, second: np.ndarray) -> float:
    if segments_intersect(first, second):
        return 0.0
    return min(
        point_segment_distance(first[0], second),
        point_segment_distance(first[1], second),
        point_segment_distance(second[0], first),
        point_segment_distance(second[1], first),
    )


def normalize_periodic_edge(i: int, j: int, dx: int, dy: int) -> tuple[int, int, int, int]:
    forward = (i, j, dx, dy)
    reverse = (j, i, -dx, -dy)
    return min(forward, reverse)


def build_graph(gene_row: np.ndarray) -> dict:
    stored_segments = np.asarray(gene_row, dtype=np.float64).reshape(5, 2, 2)
    lengths = np.linalg.norm(stored_segments[:, 1] - stored_segments[:, 0], axis=1)
    active_mask = lengths > ACTIVE_LENGTH_TOLERANCE_MM
    segments = stored_segments[active_mask]
    types = tuple(node_type(segment) for segment in segments)
    node_masks = tuple(SIDE_BIT[node[0]] | SIDE_BIT[node[1]] for node in types)
    internal_edges: set[tuple[int, int, int, int]] = set()
    periodic_edges: set[tuple[int, int, int, int]] = set()
    minimum_clearance = float("inf")
    sensitive_pairs = 0
    proper_crossings = 0

    for i, j in itertools.combinations(range(len(segments)), 2):
        distance = segment_distance(segments[i], segments[j])
        minimum_clearance = min(minimum_clearance, distance - STRIP_WIDTH_MM)
        sensitive_pairs += int(abs(distance - STRIP_WIDTH_MM) <= SENSITIVITY_BAND_MM)
        proper_crossings += int(segments_properly_cross(segments[i], segments[j]))
        if distance <= STRIP_WIDTH_MM + CONTACT_TOLERANCE_MM:
            internal_edges.add((i, j, 0, 0))

    for dx, dy in NEIGHBOR_TRANSLATIONS:
        shift = np.array([dx * CELL_PERIOD_MM, dy * CELL_PERIOD_MM], dtype=np.float64)
        for i in range(len(segments)):
            for j in range(len(segments)):
                distance = segment_distance(segments[i], segments[j] + shift)
                minimum_clearance = min(minimum_clearance, distance - STRIP_WIDTH_MM)
                sensitive_pairs += int(abs(distance - STRIP_WIDTH_MM) <= SENSITIVITY_BAND_MM)
                if distance <= STRIP_WIDTH_MM + CONTACT_TOLERANCE_MM:
                    periodic_edges.add(normalize_periodic_edge(i, j, dx, dy))

    if not np.isfinite(minimum_clearance):
        minimum_clearance = float("nan")
    all_edges = tuple(sorted(internal_edges | periodic_edges))
    return {
        "active_mask": active_mask,
        "segments": segments,
        "node_types": types,
        "node_masks": node_masks,
        "internal_edges": tuple(sorted(internal_edges)),
        "periodic_edges": tuple(sorted(periodic_edges)),
        "all_edges": all_edges,
        "minimum_clearance_mm": minimum_clearance,
        "sensitive_pair_count": sensitive_pairs,
        "proper_crossing_count": proper_crossings,
    }


def canonical_key(
    node_types: tuple[str, ...],
    edges: tuple[tuple[int, int, int, int], ...],
    include_node_types: bool,
) -> str:
    node_count = len(node_types)
    best = None
    for permutation in itertools.permutations(range(node_count)):
        old_to_new = {old: new for new, old in enumerate(permutation)}
        ordered_types = tuple(node_types[old] for old in permutation) if include_node_types else ("S",) * node_count
        mapped_edges = []
        for i, j, dx, dy in edges:
            mapped_edges.append(normalize_periodic_edge(old_to_new[i], old_to_new[j], dx, dy))
        candidate = f"V={','.join(ordered_types)}|E=" + ";".join(
            f"{i}-{j}@{dx},{dy}" for i, j, dx, dy in sorted(set(mapped_edges))
        )
        if best is None or candidate < best:
            best = candidate
    return best or "V=|E="


def component_summaries(graph: dict) -> tuple[list[dict], int]:
    node_count = len(graph["node_types"])
    adjacency: list[list[tuple[int, int, int]]] = [[] for _ in range(node_count)]
    for i, j, dx, dy in graph["all_edges"]:
        adjacency[i].append((j, dx, dy))
        adjacency[j].append((i, -dx, -dy))

    visited = set()
    summaries = []
    maximum_periodic_rank = 0
    for root in range(node_count):
        if root in visited:
            continue
        queue = deque([root])
        potential = {root: np.array([0, 0], dtype=np.int64)}
        component = []
        cycle_gains = []
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            for neighbor, dx, dy in adjacency[node]:
                proposed = potential[node] + np.array([dx, dy], dtype=np.int64)
                if neighbor not in potential:
                    potential[neighbor] = proposed
                    queue.append(neighbor)
                else:
                    gain = proposed - potential[neighbor]
                    if np.any(gain):
                        cycle_gains.append(gain)

        component_set = set(component)
        component_edges = [
            edge for edge in graph["all_edges"] if edge[0] in component_set and edge[1] in component_set
        ]
        internal_edge_count = sum(edge[2:] == (0, 0) for edge in component_edges)
        boundary_mask = 0
        for node in component:
            boundary_mask |= graph["node_masks"][node]
        rank = int(np.linalg.matrix_rank(np.stack(cycle_gains))) if cycle_gains else 0
        rank = min(rank, 2)
        maximum_periodic_rank = max(maximum_periodic_rank, rank)
        cyclomatic_number = max(0, internal_edge_count - len(component) + 1)
        summaries.append(
            {
                "size": len(component),
                "boundary_mask": boundary_mask,
                "touches_lr": bool(boundary_mask & SIDE_BIT["L"] and boundary_mask & SIDE_BIT["R"]),
                "touches_bt": bool(boundary_mask & SIDE_BIT["B"] and boundary_mask & SIDE_BIT["T"]),
                "internal_edge_count": internal_edge_count,
                "cycle_count": cyclomatic_number,
                "periodic_rank": rank,
            }
        )
    summaries.sort(key=lambda row: (row["size"], row["boundary_mask"], row["cycle_count"], row["periodic_rank"]))
    return summaries, maximum_periodic_rank


def family_key(graph: dict, components: list[dict]) -> str:
    touches_lr = int(any(item["touches_lr"] for item in components))
    touches_bt = int(any(item["touches_bt"] for item in components))
    return (
        f"N{len(graph['node_types'])}-C{len(components)}-"
        f"E{len(graph['internal_edges'])}-R{sum(item['cycle_count'] for item in components)}-"
        f"H{touches_lr}-V{touches_bt}-P{max(item['periodic_rank'] for item in components)}"
    )


def structural_descriptor(graph: dict, components: list[dict]) -> str:
    degrees = [0] * len(graph["node_types"])
    for i, j, dx, dy in graph["internal_edges"]:
        if (dx, dy) != (0, 0):
            continue
        degrees[i] += 1
        degrees[j] += 1
    degree_code = ".".join(str(value) for value in sorted(degrees))
    return (
        f"N{len(graph['node_types'])}-C{len(components)}-E{len(graph['internal_edges'])}-"
        f"R{sum(item['cycle_count'] for item in components)}-D{degree_code}"
    )


def analyze_dataset(gene: np.ndarray, split: np.ndarray) -> tuple[list[dict], dict]:
    rows = []
    keys = []
    family_keys = []
    for sample_index, gene_row in enumerate(gene):
        graph = build_graph(gene_row)
        components, periodic_rank = component_summaries(graph)
        key = canonical_key(graph["node_types"], graph["all_edges"], include_node_types=False)
        boundary_attributed_key = canonical_key(
            graph["node_types"], graph["all_edges"], include_node_types=True
        )
        family = family_key(graph, components)
        descriptor = structural_descriptor(graph, components)
        keys.append(key)
        family_keys.append(family)
        boundary_mask = 0
        for mask in graph["node_masks"]:
            boundary_mask |= mask
        rows.append(
            {
                "sample_index": sample_index,
                "active_count": len(graph["node_types"]),
                "node_types": ",".join(graph["node_types"]),
                "internal_edge_count": len(graph["internal_edges"]),
                "periodic_edge_count": len(graph["periodic_edges"]),
                "component_count": len(components),
                "cycle_count": sum(item["cycle_count"] for item in components),
                "periodic_rank": periodic_rank,
                "touches_lr": any(item["touches_lr"] for item in components),
                "touches_bt": any(item["touches_bt"] for item in components),
                "boundary_mask": boundary_mask,
                "proper_crossing_count": graph["proper_crossing_count"],
                "minimum_clearance_mm": graph["minimum_clearance_mm"],
                "sensitive_pair_count": graph["sensitive_pair_count"],
                "boundary_sensitive": graph["sensitive_pair_count"] > 0,
                "exact_key": key,
                "boundary_attributed_key": boundary_attributed_key,
                "family_key": family,
                "structural_descriptor": descriptor,
                "active_mask": graph["active_mask"],
            }
        )

    unique_keys = sorted(set(keys))
    key_to_label = {
        key: f"PT-N{key.split('|', 1)[0].count('S')}-{hashlib.sha256(key.encode('ascii')).hexdigest()[:10].upper()}"
        for key in unique_keys
    }
    unique_families = sorted(set(family_keys))
    family_to_label = {
        key: f"PF-{key}-{hashlib.sha256(key.encode('ascii')).hexdigest()[:6].upper()}"
        for key in unique_families
    }
    for row in rows:
        row["topology_label"] = key_to_label[row["exact_key"]]
        row["family_label"] = family_to_label[row["family_key"]]

    label_counts = Counter(row["topology_label"] for row in rows)
    family_counts = Counter(row["family_label"] for row in rows)
    manifest = {
        "schema": "project_topology_label_v1",
        "source": str(DATA_PATH),
        "rules": {
            "cell_period_mm": CELL_PERIOD_MM,
            "gene_coordinate_limit_mm": GENE_LIMIT_MM,
            "strip_width_mm": STRIP_WIDTH_MM,
            "active_length_tolerance_mm": ACTIVE_LENGTH_TOLERANCE_MM,
            "contact_rule": "finite centerline segment distance <= strip width",
            "periodic_translations": [list(value) for value in NEIGHBOR_TRANSLATIONS],
            "node_attribute": "unordered endpoint-side pair over fixed L/R/B/T axes",
            "isomorphism": "primary PT uses exact graph canonicalization over active-strip permutations; endpoint-side attributes are retained separately and lattice axes are not rotated/reflected",
            "sensitivity_band_mm": SENSITIVITY_BAND_MM,
        },
        "counts": {
            "samples": len(rows),
            "exact_topology_classes": len(unique_keys),
            "engineering_families": len(unique_families),
            "boundary_attributed_variants": len({row["boundary_attributed_key"] for row in rows}),
            "boundary_sensitive_samples": sum(row["boundary_sensitive"] for row in rows),
            "samples_with_periodic_edges": sum(row["periodic_edge_count"] > 0 for row in rows),
            "samples_with_periodic_rank": sum(row["periodic_rank"] > 0 for row in rows),
        },
        "exact_classes": [
            {
                "label": label,
                "count": label_counts[label],
                "exact_key": key,
                "structural_descriptor": next(
                    row["structural_descriptor"] for row in rows if row["topology_label"] == label
                ),
                "split_counts": {
                    str(split_value): int(
                        sum(
                            row["topology_label"] == label and int(split[row["sample_index"]]) == split_value
                            for row in rows
                        )
                    )
                    for split_value in (0, 1, 2)
                },
                "family_labels": sorted({row["family_label"] for row in rows if row["topology_label"] == label}),
            }
            for key, label in key_to_label.items()
        ],
        "families": [
            {
                "label": label,
                "count": family_counts[label],
                "family_key": key,
            }
            for key, label in family_to_label.items()
        ],
    }
    return rows, manifest


def permutation_invariance_audit(gene: np.ndarray, rows: list[dict], checks: int = 200) -> None:
    rng = np.random.default_rng(20260827)
    selected = rng.choice(len(gene), size=min(checks, len(gene)), replace=False)
    for index in selected:
        segments = gene[index].reshape(5, 4)
        permuted = segments[rng.permutation(5)].reshape(20)
        graph = build_graph(permuted)
        candidate = canonical_key(graph["node_types"], graph["all_edges"], include_node_types=False)
        if candidate != rows[index]["exact_key"]:
            raise AssertionError(f"permutation invariance failed at sample {index}")


def write_outputs(data: dict, rows: list[dict], manifest: dict) -> None:
    topology_label = np.array([row["topology_label"] for row in rows])
    family_label = np.array([row["family_label"] for row in rows])
    active_mask = np.stack([row["active_mask"] for row in rows]).astype(bool)
    np.savez_compressed(
        LABELS_PATH,
        unit=data["units"].astype(np.int64),
        split=data["split"].astype(np.int8),
        gene=data["gene"].astype(np.float32),
        topology_label=topology_label,
        family_label=family_label,
        exact_key=np.array([row["exact_key"] for row in rows]),
        boundary_attributed_key=np.array([row["boundary_attributed_key"] for row in rows]),
        family_key=np.array([row["family_key"] for row in rows]),
        structural_descriptor=np.array([row["structural_descriptor"] for row in rows]),
        active_mask=active_mask,
        active_count=np.array([row["active_count"] for row in rows], dtype=np.uint8),
        internal_edge_count=np.array([row["internal_edge_count"] for row in rows], dtype=np.uint8),
        periodic_edge_count=np.array([row["periodic_edge_count"] for row in rows], dtype=np.uint8),
        component_count=np.array([row["component_count"] for row in rows], dtype=np.uint8),
        cycle_count=np.array([row["cycle_count"] for row in rows], dtype=np.uint8),
        periodic_rank=np.array([row["periodic_rank"] for row in rows], dtype=np.uint8),
        touches_lr=np.array([row["touches_lr"] for row in rows], dtype=bool),
        touches_bt=np.array([row["touches_bt"] for row in rows], dtype=bool),
        proper_crossing_count=np.array([row["proper_crossing_count"] for row in rows], dtype=np.uint8),
        minimum_clearance_mm=np.array([row["minimum_clearance_mm"] for row in rows], dtype=np.float32),
        boundary_sensitive=np.array([row["boundary_sensitive"] for row in rows], dtype=bool),
        cell_period_mm=np.float32(CELL_PERIOD_MM),
        strip_width_mm=np.float32(STRIP_WIDTH_MM),
        schema=np.array("project_topology_label_v1"),
    )

    fieldnames = [
        "sample_index", "unit", "split", "topology_label", "family_label", "active_count",
        "node_types", "internal_edge_count", "periodic_edge_count", "component_count", "cycle_count",
        "periodic_rank", "touches_lr", "touches_bt", "proper_crossing_count",
        "minimum_clearance_mm", "boundary_sensitive", "structural_descriptor", "exact_key", "family_key",
        "boundary_attributed_key",
    ]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            payload = {key: row[key] for key in fieldnames if key in row}
            payload["unit"] = int(data["units"][row["sample_index"]])
            payload["split"] = int(data["split"][row["sample_index"]])
            writer.writerow(payload)

    manifest["artifacts"] = {
        "labels_npz": LABELS_PATH.name,
        "labels_csv": CSV_PATH.name,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(DATA_PATH, allow_pickle=False) as source:
        data = {key: source[key] for key in ("gene", "units", "split")}
    rows, manifest = analyze_dataset(data["gene"], data["split"])
    permutation_invariance_audit(data["gene"], rows)
    write_outputs(data, rows, manifest)
    digest = hashlib.sha256(LABELS_PATH.read_bytes()).hexdigest()
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"labels={LABELS_PATH}")
    print(f"manifest={MANIFEST_PATH}")
    print(f"labels_sha256={digest}")


if __name__ == "__main__":
    main()
