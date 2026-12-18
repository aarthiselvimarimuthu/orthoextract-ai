"""Road centerline extraction: skeleton -> graph -> pruned paths -> gap bridging.

All functions work on NumPy arrays so they are independent of any GIS library:
paths are (N, 2) arrays of (row, col) pixel coordinates, lines are (N, 2) arrays
of (x, y) map coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

_ORTHO = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


@dataclass
class SkeletonPath:
    pixels: np.ndarray  # (N, 2) row, col (float; junction ends snapped to node centroid)
    start_node: tuple
    end_node: tuple
    start_is_end: bool  # True if start node is a dangling endpoint (degree 1)
    end_is_end: bool

    @property
    def length(self) -> float:
        if len(self.pixels) < 2:
            return 0.0
        return float(np.sum(np.hypot(*np.diff(self.pixels, axis=0).T)))


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize

    return skeletonize(mask.astype(bool))


def _adjacency(pixels: set) -> dict:
    """8-connected adjacency without redundant diagonals (prevents 3-pixel triangles)."""
    adj = {}
    for r, c in pixels:
        nbrs = []
        for dr, dc in _ORTHO:
            if (r + dr, c + dc) in pixels:
                nbrs.append((r + dr, c + dc))
        for dr, dc in _DIAG:
            q = (r + dr, c + dc)
            if q in pixels and (r + dr, c) not in pixels and (r, c + dc) not in pixels:
                nbrs.append(q)
        adj[(r, c)] = nbrs
    return adj


def skeleton_paths(skel: np.ndarray) -> list[SkeletonPath]:
    """Decompose a 1-px skeleton into paths between endpoints/junctions (plus loops)."""
    pts = np.argwhere(skel)
    if len(pts) == 0:
        return []
    pixels = set(map(tuple, pts.tolist()))
    adj = _adjacency(pixels)
    deg = {p: len(n) for p, n in adj.items()}

    # cluster adjacent junction pixels into one node
    junction = [p for p, d in deg.items() if d >= 3]
    parent = {p: p for p in junction}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    jset = set(junction)
    for p in junction:
        for q in adj[p]:
            if q in jset:
                ra, rb = find(p), find(q)
                if ra != rb:
                    parent[ra] = rb
    clusters: dict = {}
    for p in junction:
        clusters.setdefault(find(p), []).append(p)
    centroid = {root: np.mean(np.array(members, float), axis=0) for root, members in clusters.items()}

    def node_id(p):
        if p in jset:
            return ("J",) + tuple(np.round(centroid[find(p)], 3))
        return ("E", p[0], p[1])

    is_node = {p for p, d in deg.items() if d != 2}
    seen_edges: set = set()
    paths: list[SkeletonPath] = []

    def ekey(a, b):
        return (a, b) if a <= b else (b, a)

    for n in is_node:
        for nb in adj[n]:
            if ekey(n, nb) in seen_edges:
                continue
            seen_edges.add(ekey(n, nb))
            path = [n]
            prev, cur = n, nb
            while cur not in is_node:
                path.append(cur)
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                if ekey(prev, cur) in seen_edges:
                    break
                seen_edges.add(ekey(prev, cur))
            path.append(cur)
            a, b = path[0], path[-1]
            if a in jset and b in jset and find(a) == find(b) and len(path) <= 3:
                continue  # link inside a junction cluster
            arr = np.array(path, dtype=float)
            if a in jset:
                arr[0] = centroid[find(a)]
            if b in jset:
                arr[-1] = centroid[find(b)]
            paths.append(SkeletonPath(arr, node_id(a), node_id(b), deg[a] <= 1, deg[b] <= 1))

    # isolated pixels
    for p, d in deg.items():
        if d == 0:
            paths.append(SkeletonPath(np.array([p, p], float), ("E",) + p, ("E",) + p, True, True))

    # pure loops (all degree 2, untouched so far)
    for p in pixels:
        if deg[p] != 2 or any(ekey(p, q) in seen_edges for q in adj[p]):
            continue
        loop = [p]
        prev, cur = p, adj[p][0]
        seen_edges.add(ekey(prev, cur))
        while cur != p:
            loop.append(cur)
            nxt = [x for x in adj[cur] if x != prev and ekey(cur, x) not in seen_edges]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen_edges.add(ekey(prev, cur))
        loop.append(p)
        paths.append(SkeletonPath(np.array(loop, float), ("L",) + p, ("L",) + p, False, False))
    return paths


def prune_spurs(paths: list[SkeletonPath], min_length_px: float, iterations: int = 3) -> list[SkeletonPath]:
    """Remove short dangling branches attached to junctions (skeleton 'hairs')."""
    if min_length_px <= 0:
        return paths
    for _ in range(iterations):
        degree: dict = {}
        for p in paths:
            degree[p.start_node] = degree.get(p.start_node, 0) + 1
            degree[p.end_node] = degree.get(p.end_node, 0) + 1
        keep, removed = [], 0
        for p in paths:
            dangling_start = p.start_is_end and degree[p.end_node] >= 3
            dangling_end = p.end_is_end and degree[p.start_node] >= 3
            if (dangling_start or dangling_end) and p.length < min_length_px:
                removed += 1
                continue
            keep.append(p)
        paths = keep
        if removed == 0:
            break
    return paths


def path_width(path: SkeletonPath, edt: np.ndarray) -> float:
    """Mean road width (px) along a path: 2 x distance-to-edge at skeleton pixels."""
    rc = np.round(path.pixels).astype(int)
    rc[:, 0] = np.clip(rc[:, 0], 0, edt.shape[0] - 1)
    rc[:, 1] = np.clip(rc[:, 1], 0, edt.shape[1] - 1)
    vals = edt[rc[:, 0], rc[:, 1]]
    inner = vals[1:-1] if len(vals) > 2 else vals
    return float(2.0 * np.median(inner)) if len(inner) else 0.0


def extract_centerlines(mask: np.ndarray, spur_length_px: float) -> tuple[list[SkeletonPath], np.ndarray]:
    """Mask -> pruned skeleton paths, plus the distance transform (for widths)."""
    edt = ndimage.distance_transform_edt(mask)
    skel = skeletonize_mask(mask)
    paths = skeleton_paths(skel)
    paths = prune_spurs(paths, spur_length_px)
    return paths, edt


def classify_width(width_m: float, classes: dict[str, float]) -> str:
    """Return the first class whose upper bound exceeds the width."""
    for name, upper in sorted(classes.items(), key=lambda kv: kv[1]):
        if width_m <= upper:
            return name
    return list(classes)[-1] if classes else "road"


# --------------------------------------------------------------------------- gap bridging (map coords)
def _endpoint_key(pt, tol):
    return (round(pt[0] / tol), round(pt[1] / tol))


def dangling_endpoints(lines: list[np.ndarray], tol: float) -> list[tuple[int, int]]:
    """(line_index, 0|-1) for endpoints not shared with any other line end."""
    counts: dict = {}
    for i, ln in enumerate(lines):
        for end in (0, -1):
            k = _endpoint_key(ln[end], tol)
            counts[k] = counts.get(k, 0) + 1
    out = []
    for i, ln in enumerate(lines):
        if len(ln) < 2 or np.allclose(ln[0], ln[-1]):
            continue
        for end in (0, -1):
            if counts[_endpoint_key(ln[end], tol)] == 1:
                out.append((i, end))
    return out


def _outward_direction(line: np.ndarray, end: int, lookback: float) -> np.ndarray:
    pts = line if end == -1 else line[::-1]
    tip = pts[-1]
    seg = np.cumsum(np.r_[0, np.hypot(*np.diff(pts[::-1], axis=0).T)])
    k = np.searchsorted(seg, lookback)
    ref = pts[::-1][min(k, len(pts) - 1)]
    v = tip - ref
    n = np.hypot(*v)
    return v / n if n > 0 else np.zeros(2)


def bridge_gaps(
    lines: list[np.ndarray], max_gap: float, max_angle_deg: float, snap_tol: float
) -> list[np.ndarray]:
    """Create connector segments from dangling ends to nearby lines.

    A dangling end is joined to the nearest vertex of *another* line within
    ``max_gap`` whose direction deviates less than ``max_angle_deg`` from the
    line's outward direction. Ends of other lines are preferred (score bonus) so
    collinear broken segments reconnect end-to-end.
    """
    from scipy.spatial import cKDTree

    if max_gap <= 0 or len(lines) < 2:
        return []
    verts, owner, is_end = [], [], []
    for i, ln in enumerate(lines):
        for j, p in enumerate(ln):
            verts.append(p)
            owner.append(i)
            is_end.append(j == 0 or j == len(ln) - 1)
    verts = np.asarray(verts, float)
    owner = np.asarray(owner)
    is_end = np.asarray(is_end)
    tree = cKDTree(verts)
    cos_max = np.cos(np.radians(max_angle_deg))
    connectors, used = [], set()
    for li, end in dangling_endpoints(lines, snap_tol):
        tip = lines[li][end]
        key = _endpoint_key(tip, snap_tol)
        if key in used:
            continue
        direction = _outward_direction(lines[li], end, lookback=max_gap / 2)
        if not direction.any():
            continue
        best, best_score = None, np.inf
        for k in tree.query_ball_point(tip, max_gap):
            if owner[k] == li:
                continue
            v = verts[k] - tip
            d = np.hypot(*v)
            if d <= snap_tol:
                best = None  # already touching
                break
            cos = float(np.dot(v / d, direction))
            if cos < cos_max:
                continue
            score = d * (2.0 - cos) * (0.7 if is_end[k] else 1.0)
            if score < best_score:
                best, best_score = k, score
        if best is not None:
            connectors.append(np.vstack([tip, verts[best]]))
            used.add(key)
            if is_end[best]:
                used.add(_endpoint_key(verts[best], snap_tol))
    return connectors


def network_stats(lines: list[np.ndarray], tol: float) -> dict:
    """Connected components and dangling ends of a line network."""
    import networkx as nx

    g = nx.Graph()
    for ln in lines:
        if len(ln) < 2:
            continue
        a, b = _endpoint_key(ln[0], tol), _endpoint_key(ln[-1], tol)
        g.add_edge(a, b)
    if g.number_of_nodes() == 0:
        return {"segments": 0, "components": 0, "dangling_ends": 0}
    return {
        "segments": len(lines),
        "components": nx.number_connected_components(g),
        "dangling_ends": sum(1 for _, d in g.degree() if d == 1),
        "junctions": sum(1 for _, d in g.degree() if d >= 3),
    }
