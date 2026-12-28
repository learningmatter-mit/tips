"""Per-atom Voronoi volumes that anchor the equation of state, and periodic neighbor lists.

:func:`reference_volumes` (scipy/qhull, one structure) builds the training sidecars.  :func:`neighbor_lists` and
:func:`batched_reference_volumes` give the same results for many structures with compiled kernels (numba, a
dependency of fairchem-core).  The edges and float64 vectors are those of ASE's
``neighbor_list("ijSD", atoms, cutoff, self_interaction=False)`` in the order (sender, receiver, shift).  A Voronoi
cell is a cube clipped by the bisecting planes to the neighbors, within ~1e-13 of qhull's volume.  Without numba the
batched functions use the reference code.
"""

from __future__ import annotations

import math
import os
import threading
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError, Voronoi

try:
    import numba
except ImportError:  # pragma: no cover
    numba = None

ACCELERATED = numba is not None
# Without NUMBA_CACHE_DIR numba would write its cache next to this file, so the kernels are compiled in each process.
_CACHE_KERNELS = bool(os.environ.get("NUMBA_CACHE_DIR"))
# Plane-side tolerance of the clipping kernel relative to the clipping cube's half-width.
_CLIP_TOLERANCE = 1.0e-14
# Above this number of atoms ASE's cell list is faster than the compiled search over all pairs.
_PAIR_SEARCH_ATOMS = 10_000


def _qhull_cell_volume(neighbors: np.ndarray) -> float:
    """Volume of ``{x : n . x <= |n|^2 / 2}`` over the neighbor vectors ``n`` (qhull), else NaN."""

    if len(neighbors) < 4:
        return math.nan
    halfspaces = np.hstack((neighbors, -0.5 * np.sum(neighbors**2, axis=1, keepdims=True)))
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            vertices = HalfspaceIntersection(halfspaces, np.zeros(3)).intersections
        return float(ConvexHull(vertices).volume)
    except (QhullError, ValueError):  # unbounded or degenerate cell
        return math.nan


def voronoi_volumes_from_edges(
    n_atoms: int,
    edge_index: npt.ArrayLike,
    edge_vectors_A: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Voronoi cell volume (A^3) of every atom from its periodic neighbor list, NaN where the neighbors leave it open.

    ``edge_vectors_A`` points from ``edge_index[0]`` (sender) to ``edge_index[1]`` (receiver).  The volume is exact
    when every Voronoi neighbor lies within the cutoff.
    """

    edges = np.asarray(edge_index)
    vectors = np.asarray(edge_vectors_A, dtype=np.float64)
    receiver = edges[1]
    order = np.argsort(receiver, kind="stable")
    bounds = np.searchsorted(receiver[order], np.arange(n_atoms + 1))
    volumes = np.full(int(n_atoms), np.nan)
    for atom in range(int(n_atoms)):
        volumes[atom] = _qhull_cell_volume(-vectors[order[bounds[atom] : bounds[atom + 1]]])
    return volumes


def periodic_voronoi_volumes(
    positions_A: npt.ArrayLike,
    cell_A: npt.ArrayLike,
    *,
    image_reach: int = 2,
) -> npt.NDArray[np.float64]:
    """Voronoi cell volumes (A^3) from the periodic images up to ``image_reach`` cells away."""

    cell = np.asarray(cell_A, dtype=np.float64)
    positions = np.asarray(positions_A, dtype=np.float64)
    wrapped = (np.linalg.solve(cell.T, positions.T).T % 1.0) @ cell
    reach = range(-int(image_reach), int(image_reach) + 1)
    shifts = np.asarray([[i, j, k] for i in reach for j in reach for k in reach], dtype=np.float64)
    center = int(np.flatnonzero(np.all(shifts == 0.0, axis=1))[0])
    n_atoms = len(wrapped)
    diagram = Voronoi((wrapped[None] + (shifts @ cell)[:, None]).reshape(-1, 3))
    volumes = np.empty(n_atoms)
    for atom in range(n_atoms):
        region = diagram.regions[diagram.point_region[center * n_atoms + atom]]
        volumes[atom] = ConvexHull(diagram.vertices[region]).volume
    return volumes


def _partition_volumes(
    positions: np.ndarray,
    cell_A: npt.ArrayLike,
    volumes: np.ndarray,
    relative_tolerance: float,
    periodic=periodic_voronoi_volumes,
) -> np.ndarray:
    """The volumes if they add up to the cell volume, else those of the images two and then three cells away."""

    cell_volume = abs(float(np.linalg.det(np.asarray(cell_A, dtype=np.float64))))
    if not np.all(np.isfinite(volumes)) or abs(volumes.sum() / cell_volume - 1.0) > relative_tolerance:
        volumes = periodic(positions, cell_A, image_reach=2)
    if abs(volumes.sum() / cell_volume - 1.0) > relative_tolerance:
        volumes = periodic(positions, cell_A, image_reach=3)
    error = abs(volumes.sum() / cell_volume - 1.0)
    if error > relative_tolerance or not np.all(volumes > 0.0):
        raise ValueError(f"Voronoi volumes do not partition the cell (relative error {error:.2e}).")
    return volumes.astype(np.float32)


def reference_volumes(
    positions_A: npt.ArrayLike,
    cell_A: npt.ArrayLike,
    edge_index: npt.ArrayLike,
    edge_vectors_A: npt.ArrayLike,
    *,
    relative_tolerance: float = 1.0e-6,
) -> npt.NDArray[np.float32]:
    """Per-atom Voronoi volumes (A^3) that add up to the cell volume.

    Cells that reach beyond the neighbor list's cutoff are computed from explicit periodic images.
    """

    positions = np.asarray(positions_A, dtype=np.float64)
    volumes = voronoi_volumes_from_edges(len(positions), edge_index, edge_vectors_A)
    return _partition_volumes(positions, cell_A, volumes, relative_tolerance)


# ---------------------------------------------------------------------------------------------- compiled kernels


def _kernel(function):
    if numba is None:  # pragma: no cover
        return function
    return numba.njit(cache=_CACHE_KERNELS, nogil=True, error_model="numpy")(function)


@_kernel
def _wrap_atoms(positions, inverse):
    """Integer cell of each atom ``[n, 3]`` and its fractional coordinates in [0, 1) ``[n, 3]``."""

    n = positions.shape[0]
    image = np.empty((n, 3), dtype=np.int64)
    fraction = np.empty((n, 3))
    for i in range(n):
        for c in range(3):
            scaled = positions[i, 0] * inverse[0, c] + positions[i, 1] * inverse[1, c] + positions[i, 2] * inverse[2, c]
            whole = math.floor(scaled)
            image[i, c] = int(whole)
            fraction[i, c] = scaled - whole
    return image, fraction


@_kernel
def _neighbor_pairs(positions, cells, inverse_cells, node_ptr, reach, edge_ptr, out, fill):
    """Pairs ``(i, j, S)`` with ``|positions[j] - positions[i] + S @ cell| < reach``.

    ``fill=False`` stores the number of pairs of structure ``s`` in ``edge_ptr[s + 1]``.  ``fill=True`` writes its rows
    ``[sender, receiver, S0, S1, S2]`` from ``out[edge_ptr[s]]`` on, ordered by sender, receiver and shift.  The shift
    range of a pair is the box around the sphere of radius ``reach`` in scaled coordinates.
    """

    reach2 = reach * reach
    for s in range(node_ptr.shape[0] - 1):
        start = node_ptr[s]
        n = node_ptr[s + 1] - start
        cell = cells[s]
        inverse = inverse_cells[s]
        extent = np.empty(3)
        for c in range(3):
            norm = math.sqrt(inverse[0, c] ** 2 + inverse[1, c] ** 2 + inverse[2, c] ** 2)
            extent[c] = reach * norm * (1.0 + 1.0e-9) + 1.0e-9
        image, fraction = _wrap_atoms(positions[start : start + n], inverse)
        row = edge_ptr[s] if fill else 0
        for i in range(n):
            for j in range(n):
                dx = positions[start + j, 0] - positions[start + i, 0]
                dy = positions[start + j, 1] - positions[start + i, 1]
                dz = positions[start + j, 2] - positions[start + i, 2]
                f0 = fraction[j, 0] - fraction[i, 0]
                f1 = fraction[j, 1] - fraction[i, 1]
                f2 = fraction[j, 2] - fraction[i, 2]
                k0 = image[i, 0] - image[j, 0]
                k1 = image[i, 1] - image[j, 1]
                k2 = image[i, 2] - image[j, 2]
                for t0 in range(math.ceil(-extent[0] - f0), math.floor(extent[0] - f0) + 1):
                    s0 = t0 + k0
                    for t1 in range(math.ceil(-extent[1] - f1), math.floor(extent[1] - f1) + 1):
                        s1 = t1 + k1
                        for t2 in range(math.ceil(-extent[2] - f2), math.floor(extent[2] - f2) + 1):
                            s2 = t2 + k2
                            if i == j and s0 == 0 and s1 == 0 and s2 == 0:
                                continue
                            vx = dx + (s0 * cell[0, 0] + s1 * cell[1, 0] + s2 * cell[2, 0])
                            vy = dy + (s0 * cell[0, 1] + s1 * cell[1, 1] + s2 * cell[2, 1])
                            vz = dz + (s0 * cell[0, 2] + s1 * cell[1, 2] + s2 * cell[2, 2])
                            if vx * vx + vy * vy + vz * vz < reach2:
                                if fill:
                                    out[row, 0] = start + i
                                    out[row, 1] = start + j
                                    out[row, 2] = s0
                                    out[row, 3] = s1
                                    out[row, 4] = s2
                                row += 1
        if not fill:
            edge_ptr[s + 1] = row


class NeighborLists(NamedTuple):
    """Periodic neighbor lists of consecutive structures."""

    edge_index: np.ndarray  # [2, E], atom indices in the batch (sender, receiver)
    edge_ptr: np.ndarray  # [B + 1], edge range of each structure
    cell_shifts: np.ndarray  # [E, 3], integer shifts S
    vectors_A: np.ndarray  # [E, 3], float64, positions[j] - positions[i] + S @ cell


def _ase_neighbor_lists(
    positions: np.ndarray, cells: np.ndarray, node_ptr: np.ndarray, cutoff_A: float
) -> NeighborLists:
    from ase.neighborlist import primitive_neighbor_list

    indices, shifts, vectors, edge_ptr = [], [], [], [0]
    for s in range(len(cells)):
        start, stop = int(node_ptr[s]), int(node_ptr[s + 1])
        local = positions[start:stop]
        i, j, shift, vector = primitive_neighbor_list("ijSD", [True] * 3, cells[s], local, float(cutoff_A))
        order = np.lexsort((shift[:, 2], shift[:, 1], shift[:, 0], j, i))
        indices.append(np.stack((i[order], j[order])) + start)
        shifts.append(shift[order])
        vectors.append(vector[order])
        edge_ptr.append(edge_ptr[-1] + len(order))
    return NeighborLists(
        np.concatenate(indices, axis=1).astype(np.int64),
        np.asarray(edge_ptr, dtype=np.int64),
        np.concatenate(shifts).astype(np.int64),
        np.concatenate(vectors).astype(np.float64),
    )


def neighbor_lists(
    positions_A: npt.ArrayLike,
    cells_A: npt.ArrayLike,
    node_ptr: npt.ArrayLike,
    cutoff_A: float,
) -> NeighborLists:
    """ASE's neighbor list of every structure, periodic in all three directions.

    Structure ``s`` has the atoms ``node_ptr[s]:node_ptr[s + 1]`` and the lattice vectors ``cells_A[s]`` (rows).  The
    edges are ordered by (sender, receiver, shift).
    """

    positions = np.ascontiguousarray(positions_A, dtype=np.float64).reshape(-1, 3)
    cells = np.ascontiguousarray(cells_A, dtype=np.float64).reshape(-1, 3, 3)
    pointers = np.asarray(node_ptr, dtype=np.int64)
    if pointers.shape != (len(cells) + 1,) or pointers[0] != 0 or pointers[-1] != len(positions):
        raise ValueError("node_ptr must hold one atom range per cell")
    large = np.diff(pointers) > _PAIR_SEARCH_ATOMS
    if numba is None or large.all():
        return _ase_neighbor_lists(positions, cells, pointers, cutoff_A)
    if not large.any():
        return _compiled_neighbor_lists(positions, cells, pointers, cutoff_A)
    parts, first = [], 0
    while first < len(cells):  # runs of small and of large structures, in order
        last = first + 1
        while last < len(cells) and large[last] == large[first]:
            last += 1
        search = _ase_neighbor_lists if large[first] else _compiled_neighbor_lists
        start, stop = pointers[first], pointers[last]
        part = search(positions[start:stop], cells[first:last], pointers[first : last + 1] - start, cutoff_A)
        parts.append(part._replace(edge_index=part.edge_index + start))
        first = last
    offsets = np.cumsum([0] + [part.edge_index.shape[1] for part in parts])
    return NeighborLists(
        np.concatenate([part.edge_index for part in parts], axis=1),
        np.concatenate([[0]] + [part.edge_ptr[1:] + offset for part, offset in zip(parts, offsets)]).astype(np.int64),
        np.concatenate([part.cell_shifts for part in parts]),
        np.concatenate([part.vectors_A for part in parts]),
    )


def _compiled_neighbor_lists(
    positions: np.ndarray, cells: np.ndarray, pointers: np.ndarray, cutoff_A: float
) -> NeighborLists:
    cutoff = float(cutoff_A)
    inverse = np.linalg.inv(cells)
    reach = cutoff * (1.0 + 1.0e-9) + 1.0e-9  # candidates for the exact selection below
    counts = np.zeros(len(cells) + 1, dtype=np.int64)
    rows = np.empty((0, 5), dtype=np.int64)
    _neighbor_pairs(positions, cells, inverse, pointers, reach, counts, rows, False)
    candidate_ptr = np.cumsum(counts)
    rows = np.empty((int(candidate_ptr[-1]), 5), dtype=np.int64)
    _neighbor_pairs(positions, cells, inverse, pointers, reach, candidate_ptr, rows, True)
    vectors = np.empty((len(rows), 3))
    keep = np.empty(len(rows), dtype=bool)
    edge_ptr = np.zeros(len(cells) + 1, dtype=np.int64)
    for s in range(len(cells)):
        first, last = int(candidate_ptr[s]), int(candidate_ptr[s + 1])
        start, stop = int(pointers[s]), int(pointers[s + 1])
        local = positions[start:stop]
        block = rows[first:last]
        # The float64 expressions of ase.neighborlist.primitive_neighbor_list.
        distance_vector = local[block[:, 1] - start] - local[block[:, 0] - start] + block[:, 2:].dot(cells[s])
        selected = np.sqrt(np.sum(distance_vector * distance_vector, axis=1)) < cutoff
        vectors[first:last] = distance_vector
        keep[first:last] = selected
        edge_ptr[s + 1] = edge_ptr[s] + int(selected.sum())
    rows, vectors = rows[keep], vectors[keep]
    return NeighborLists(np.ascontiguousarray(rows[:, :2].T), edge_ptr, np.ascontiguousarray(rows[:, 2:]), vectors)


# Faces -x, +x, -y, +y, -z, +z of the clipping cube as corner cycles.  Bits 0, 1, 2 of a corner's number are the signs
# of its x, y, z.
_CUBE_FACES = np.array(
    [[0, 2, 6, 4], [1, 3, 7, 5], [0, 1, 5, 4], [2, 3, 7, 6], [0, 1, 3, 2], [4, 5, 7, 6]],
    dtype=np.int64,
)


class _Polyhedron(NamedTuple):
    """Work arrays of the clipping kernel for up to ``V`` vertices and ``F`` faces."""

    points: np.ndarray  # [V, 3], vertices
    signed: np.ndarray  # [V], distance of each vertex to the current plane, positive outside
    remap: np.ndarray  # [V], vertex numbers after a cut
    faces: np.ndarray  # [F, F + 2], vertices of each face in order
    counts: np.ndarray  # [F], vertices per face
    normal: np.ndarray  # [F, 3], unit face normals
    offset: np.ndarray  # [F], distance of each face plane from the origin
    on_cube: np.ndarray  # [F], faces of the starting cube
    edges: np.ndarray  # [V, 3], cut edges (lower vertex, higher vertex, new vertex)
    cut: np.ndarray  # [V], vertices of the new face
    angles: np.ndarray  # [V], their angles
    order: np.ndarray  # [V], the vertices sorted by angle
    cycle: np.ndarray  # [F + 2], one face during a cut


@_kernel
def _start_cube(poly, box):
    for v in range(8):
        poly.points[v, 0] = box if v & 1 else -box
        poly.points[v, 1] = box if v & 2 else -box
        poly.points[v, 2] = box if v & 4 else -box
    for f in range(6):
        for q in range(4):
            poly.faces[f, q] = _CUBE_FACES[f, q]
            poly.normal[f, q % 3] = 0.0
        poly.normal[f, f // 2] = 1.0 if f % 2 else -1.0
        poly.counts[f] = 4
        poly.offset[f] = box
        poly.on_cube[f] = True


@_kernel
def _cut_faces(poly, n_vertices, n_faces, tol):
    """Clip every face by the current plane (Sutherland-Hodgman).

    A cut edge gets one new vertex that its two faces share.  Returns the number of vertices and the number of faces
    left, or (-1, -1) when a work array is too small.
    """

    points, signed, faces, edges, cycle = poly.points, poly.signed, poly.faces, poly.edges, poly.cycle
    created = 0
    total = n_vertices
    kept = 0
    for f in range(n_faces):
        m = poly.counts[f]
        length = 0
        for q in range(m):
            a = faces[f, q]
            b = faces[f, q + 1] if q + 1 < m else faces[f, 0]
            if length + 2 > cycle.shape[0]:
                return -1, -1
            if signed[a] <= tol:
                cycle[length] = a
                length += 1
            if (signed[a] < -tol and signed[b] > tol) or (signed[a] > tol and signed[b] < -tol):
                low, high = (a, b) if a < b else (b, a)
                vertex = -1
                for e in range(created):
                    if edges[e, 0] == low and edges[e, 1] == high:
                        vertex = edges[e, 2]
                        break
                if vertex < 0:
                    if total >= points.shape[0] or created >= edges.shape[0]:
                        return -1, -1
                    w = signed[low] / (signed[low] - signed[high])
                    for c in range(3):
                        points[total, c] = points[low, c] + w * (points[high, c] - points[low, c])
                    signed[total] = 0.0
                    edges[created, 0], edges[created, 1], edges[created, 2] = low, high, total
                    vertex = total
                    created += 1
                    total += 1
                cycle[length] = vertex
                length += 1
        if length >= 3:
            for q in range(length):
                faces[kept, q] = cycle[q]
            poly.counts[kept] = length
            for c in range(3):
                poly.normal[kept, c] = poly.normal[f, c]
            poly.offset[kept] = poly.offset[f]
            poly.on_cube[kept] = poly.on_cube[f]
            kept += 1
    return total, kept


@_kernel
def _add_face(poly, n_vertices, total, kept, nx, ny, nz, h, tol):
    """Append the face in the plane ``n . x = h``, its vertices ordered by angle.

    ``n_vertices`` is the number of vertices before the cut.  Returns the number of faces, or -1 when a work array is
    too small.
    """

    points, signed, faces = poly.points, poly.signed, poly.faces
    cut, angles, order = poly.cut, poly.angles, poly.order
    ncut = 0
    cx = cy = cz = 0.0
    for v in range(total):
        if v >= n_vertices or abs(signed[v]) <= tol:
            cut[ncut] = v
            ncut += 1
            cx += points[v, 0]
            cy += points[v, 1]
            cz += points[v, 2]
    if ncut < 3:
        return kept
    if kept >= faces.shape[0] or ncut > faces.shape[1]:
        return -1
    cx, cy, cz = cx / ncut, cy / ncut, cz / ncut
    # Orthonormal axes e1, e2 in the plane.
    ax, ay = (1.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0)
    dot = ax * nx + ay * ny
    e1x, e1y, e1z = ax - dot * nx, ay - dot * ny, -dot * nz
    norm = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
    e1x, e1y, e1z = e1x / norm, e1y / norm, e1z / norm
    e2x, e2y, e2z = ny * e1z - nz * e1y, nz * e1x - nx * e1z, nx * e1y - ny * e1x
    for p in range(ncut):
        v = cut[p]
        px, py, pz = points[v, 0] - cx, points[v, 1] - cy, points[v, 2] - cz
        angle = math.atan2(px * e2x + py * e2y + pz * e2z, px * e1x + py * e1y + pz * e1z)
        q = p
        while q > 0 and angles[q - 1] > angle:
            angles[q], order[q] = angles[q - 1], order[q - 1]
            q -= 1
        angles[q], order[q] = angle, v
    for q in range(ncut):
        faces[kept, q] = order[q]
    poly.counts[kept] = ncut
    poly.normal[kept, 0], poly.normal[kept, 1], poly.normal[kept, 2] = nx, ny, nz
    poly.offset[kept] = h
    poly.on_cube[kept] = False
    return kept + 1


@_kernel
def _drop_outside_vertices(poly, n_vertices, total, n_faces, tol):
    """Remove the vertices outside the plane and renumber the faces.

    Returns the number of vertices (-1 if a face refers to a removed vertex) and the largest squared vertex distance.
    """

    points, signed, remap, faces, counts = poly.points, poly.signed, poly.remap, poly.faces, poly.counts
    count = 0
    radius2 = 0.0
    for v in range(total):
        remap[v] = -1
        if v >= n_vertices or signed[v] <= tol:
            remap[v] = count
            points[count, 0], points[count, 1], points[count, 2] = points[v, 0], points[v, 1], points[v, 2]
            radius2 = max(radius2, points[v, 0] ** 2 + points[v, 1] ** 2 + points[v, 2] ** 2)
            count += 1
    for f in range(n_faces):
        for q in range(counts[f]):
            faces[f, q] = remap[faces[f, q]]
            if faces[f, q] < 0:
                return -1, radius2
    return count, radius2


@_kernel
def _polyhedron_volume(poly, n_faces):
    """Sum over the faces of offset x area / 3, NaN when a cube face remains."""

    points, faces, normal = poly.points, poly.faces, poly.normal
    volume = 0.0
    for f in range(n_faces):
        if poly.on_cube[f]:
            return math.nan
        o = faces[f, 0]
        area2 = 0.0
        for q in range(1, poly.counts[f] - 1):
            a, b = faces[f, q], faces[f, q + 1]
            ux, uy, uz = points[a, 0] - points[o, 0], points[a, 1] - points[o, 1], points[a, 2] - points[o, 2]
            wx, wy, wz = points[b, 0] - points[o, 0], points[b, 1] - points[o, 1], points[b, 2] - points[o, 2]
            area2 += (
                normal[f, 0] * (uy * wz - uz * wy)
                + normal[f, 1] * (uz * wx - ux * wz)
                + normal[f, 2] * (ux * wy - uy * wx)
            )
        volume += poly.offset[f] * abs(area2) / 6.0
    return volume


@_kernel
def _clip_cell(normals, offsets, planes, box, tolerance, poly):
    """Volume and largest vertex distance of ``{x : normals[k] . x <= offsets[k]}`` over the plane indices ``planes``.

    The normals are unit vectors, the offsets are positive and ``planes`` is sorted by offset.  A cube of half-width
    ``box`` is clipped until the next plane lies beyond the farthest vertex.  Vertices within ``tolerance * box`` of a
    plane count as on it.  The volume is NaN when the planes do not close the cell, and -1 when a work array is too
    small or the volume is not positive.
    """

    tol = tolerance * box  # the rounding of the vertices is ~1e-16 box
    points, signed = poly.points, poly.signed
    _start_cube(poly, box)
    n_vertices, n_faces = 8, 6
    radius = math.sqrt(3.0) * box
    for index in planes:
        h = offsets[index]
        if h > radius + tol:
            break
        nx, ny, nz = normals[index, 0], normals[index, 1], normals[index, 2]
        outside = False
        for v in range(n_vertices):
            signed[v] = nx * points[v, 0] + ny * points[v, 1] + nz * points[v, 2] - h
            if signed[v] > tol:
                outside = True
        if not outside:
            continue
        total, kept = _cut_faces(poly, n_vertices, n_faces, tol)
        if total < 0:
            return -1.0, math.inf
        n_faces = _add_face(poly, n_vertices, total, kept, nx, ny, nz, h, tol)
        if n_faces < 0:
            return -1.0, math.inf
        n_vertices, radius2 = _drop_outside_vertices(poly, n_vertices, total, n_faces, tol)
        if n_vertices < 0:
            return -1.0, math.inf
        radius = math.sqrt(radius2)
    volume = _polyhedron_volume(poly, n_faces)
    if math.isnan(volume):
        return math.nan, math.inf
    if not volume > 0.0:
        return -1.0, math.inf
    return volume, radius


@_kernel
def _clipped_volumes(vectors, atom_ptr, boxes, tolerance, volumes, radii):
    """:func:`_clip_cell` of every atom's planes ``n . x <= |n|^2 / 2`` over ``vectors[atom_ptr[a]:atom_ptr[a + 1]]``.

    The volume is NaN with fewer than four neighbors, as in qhull, and -1 with a zero or non-finite vector.
    """

    n_atoms = atom_ptr.shape[0] - 1
    widest = 0
    for a in range(n_atoms):
        widest = max(widest, atom_ptr[a + 1] - atom_ptr[a])
    # A face has at most one edge per other plane, and a cell at most 2 F - 4 vertices.
    n_faces = widest + 6
    n_points = 4 * n_faces + 16
    normals = np.empty((widest, 3))
    offsets = np.empty(widest)
    planes = np.empty(widest, dtype=np.int64)
    poly = _Polyhedron(
        np.empty((n_points, 3)),
        np.empty(n_points),
        np.empty(n_points, dtype=np.int64),
        np.empty((n_faces, n_faces + 2), dtype=np.int64),
        np.empty(n_faces, dtype=np.int64),
        np.empty((n_faces, 3)),
        np.empty(n_faces),
        np.empty(n_faces, dtype=np.bool_),
        np.empty((n_points, 3), dtype=np.int64),
        np.empty(n_points, dtype=np.int64),
        np.empty(n_points),
        np.empty(n_points, dtype=np.int64),
        np.empty(n_faces + 2, dtype=np.int64),
    )
    for a in range(n_atoms):
        first, k = atom_ptr[a], atom_ptr[a + 1] - atom_ptr[a]
        volumes[a], radii[a] = math.nan, math.inf
        if k < 4:
            continue
        degenerate = False
        for e in range(k):
            x, y, z = vectors[first + e, 0], vectors[first + e, 1], vectors[first + e, 2]
            length = math.sqrt(x * x + y * y + z * z)
            if not (length > 0.0 and length < math.inf):
                degenerate = True
            normals[e, 0], normals[e, 1], normals[e, 2] = x / length, y / length, z / length
            offsets[e] = 0.5 * length
            planes[e] = e
        if degenerate:
            volumes[a] = -1.0
            continue
        gap = 1  # shell sort of the planes by distance (Knuth's gaps)
        while gap < k // 3:
            gap = 3 * gap + 1
        while gap > 0:
            for e in range(gap, k):
                plane = planes[e]
                q = e
                while q >= gap and offsets[planes[q - gap]] > offsets[plane]:
                    planes[q] = planes[q - gap]
                    q -= gap
                planes[q] = plane
            gap //= 3
        volumes[a], radii[a] = _clip_cell(normals, offsets, planes[:k], boxes[a], tolerance, poly)


def _clipped_cells(
    n_atoms: int, senders: np.ndarray, vectors: np.ndarray, boxes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Volume and largest vertex distance of each atom's cell from the vectors to its neighbors, sorted by sender.

    The volume is NaN for an open cell and -1 for one that is left to qhull.  ``boxes`` ``[n_atoms]`` holds the
    half-width of the clipping cube, which a closed cell must not reach.
    """

    atom_ptr = np.searchsorted(senders, np.arange(int(n_atoms) + 1)).astype(np.int64)
    volumes = np.full(int(n_atoms), -1.0)
    radii = np.full(int(n_atoms), np.inf)
    if numba is not None:
        _clipped_volumes(vectors, atom_ptr, boxes, _CLIP_TOLERANCE, volumes, radii)
    return volumes, radii


def _neighbor_cells(
    n_atoms: int, senders: np.ndarray, vectors: np.ndarray, boxes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_clipped_cells` with qhull's volume for the degenerate cells."""

    volumes, radii = _clipped_cells(n_atoms, senders, np.ascontiguousarray(vectors), boxes)
    atom_ptr = np.searchsorted(senders, np.arange(n_atoms + 1))
    for atom in np.flatnonzero(volumes == -1.0):
        volumes[atom] = _qhull_cell_volume(vectors[atom_ptr[atom] : atom_ptr[atom + 1]])
    return volumes, radii


def _clipping_box(cell: np.ndarray, reach: float) -> float:
    """Half-width of the clipping cube, far beyond any Voronoi cell that fits the periodic cell."""

    return 10.0 * (float(np.linalg.norm(cell, axis=1).sum()) + reach) + 1.0


def clipped_periodic_voronoi_volumes(
    positions_A: npt.ArrayLike,
    cell_A: npt.ArrayLike,
    *,
    image_reach: int = 2,
    initial_reach_A: float = 6.0,
) -> npt.NDArray[np.float64]:
    """:func:`periodic_voronoi_volumes` by clipping.

    Only points within twice the largest vertex distance can bound a cell.  The search starts from the images within
    ``initial_reach_A`` and widens until the reach exceeds that distance for every atom or covers all images.  An
    ArithmeticError means that scipy has to do it.
    """

    cell = np.asarray(cell_A, dtype=np.float64)
    positions = np.asarray(positions_A, dtype=np.float64)
    wrapped = (np.linalg.solve(cell.T, positions.T).T % 1.0) @ cell
    n_atoms = len(wrapped)
    pointers = np.array([0, n_atoms], dtype=np.int64)
    # Every image lies within this distance of every atom of the cell.
    farthest = (int(image_reach) + 1) * float(np.linalg.norm(cell, axis=1).sum())
    reach = max(float(initial_reach_A), 1.0)
    while True:
        graph = neighbor_lists(wrapped, cell[None], pointers, reach)
        inside = np.all(np.abs(graph.cell_shifts) <= int(image_reach), axis=1)
        senders, vectors = graph.edge_index[0][inside], graph.vectors_A[inside]
        boxes = np.full(n_atoms, _clipping_box(cell, reach))
        volumes, radii = _clipped_cells(n_atoms, senders, np.ascontiguousarray(vectors), boxes)
        if np.any(volumes == -1.0):
            raise ArithmeticError("degenerate Voronoi cell")
        bounded = np.isfinite(volumes) & (2.0 * radii * (1.0 + 1.0e-9) < reach)
        if bool(bounded.all()) or reach > farthest:
            break
        radius = float(radii[np.isfinite(volumes) & ~bounded].max(initial=0.0))
        reach = min(max(2.0 * reach, 2.02 * radius, 1.0), 1.01 * farthest + 1.0)
        # With more expected neighbors than this scipy is faster.
        if n_atoms * n_atoms * 4.19 * reach**3 / abs(np.linalg.det(cell)) > 2.0e7:
            raise ArithmeticError("Voronoi cells reach too far for clipping")
    if not np.all(np.isfinite(volumes)):
        raise ArithmeticError("open Voronoi cell among the periodic images")
    return volumes


def batched_reference_volumes(
    positions_A: npt.ArrayLike,
    cells_A: npt.ArrayLike,
    node_ptr: npt.ArrayLike,
    graph: NeighborLists,
    *,
    relative_tolerance: float = 1.0e-6,
) -> tuple[npt.NDArray[np.float32], list[str | None]]:
    """:func:`reference_volumes` of every structure of a :func:`neighbor_lists` result.

    Returns the volumes (A^3) and, per structure, None or the message of the error that :func:`reference_volumes`
    raises.  The volumes of a structure with an error are zero.
    """

    positions = np.ascontiguousarray(positions_A, dtype=np.float64).reshape(-1, 3)
    cells = np.ascontiguousarray(cells_A, dtype=np.float64).reshape(-1, 3, 3)
    pointers = np.asarray(node_ptr, dtype=np.int64)
    reach = float(np.sqrt((graph.vectors_A**2).sum(axis=1)).max(initial=0.0))
    boxes = np.repeat([_clipping_box(cell, reach) for cell in cells], np.diff(pointers))
    volumes, radii = _neighbor_cells(len(positions), graph.edge_index[0], graph.vectors_A, boxes)
    result = np.zeros(len(positions), dtype=np.float32)
    errors: list[str | None] = [None] * len(cells)
    for s in range(len(cells)):
        start, stop = int(pointers[s]), int(pointers[s + 1])
        own = radii[start:stop]
        # The image search starts at the reach that bounds the closed cells.
        initial = 2.0 * reach
        if np.all(np.isfinite(own)) and np.all(np.isfinite(volumes[start:stop])):
            initial = min(max(reach, 2.02 * float(own.max())), 2.0 * reach)

        def periodic(positions, cell, *, image_reach, initial=initial):
            try:
                return clipped_periodic_voronoi_volumes(
                    positions, cell, image_reach=image_reach, initial_reach_A=initial
                )
            except ArithmeticError:
                return periodic_voronoi_volumes(positions, cell, image_reach=image_reach)

        try:
            result[start:stop] = _partition_volumes(
                positions[start:stop], cells[s], volumes[start:stop], relative_tolerance, periodic
            )
        except (ValueError, RuntimeError) as error:
            errors[s] = str(error)
    return result, errors


_compile_thread: threading.Thread | None = None


def _run_kernels_once() -> None:
    from .dimensionality import compile_kernel

    positions, cells, pointers = np.zeros((1, 3)), 2.5 * np.eye(3)[None], np.array([0, 1])
    batched_reference_volumes(positions, cells, pointers, neighbor_lists(positions, cells, pointers, 6.0))
    compile_kernel()


def compile_kernels(*, background: bool = False) -> None:
    """Compile the kernels now.  Without this call numba compiles them on first use (a few seconds).

    With ``background`` this happens once, in a daemon thread.  A call that needs a kernel meanwhile waits for it.
    """

    global _compile_thread
    if numba is None:
        return
    if not background:
        _run_kernels_once()
    elif _compile_thread is None:
        _compile_thread = threading.Thread(target=_run_kernels_once, name="tips-geometry-compile", daemon=True)
        _compile_thread.start()


__all__ = [
    "ACCELERATED",
    "NeighborLists",
    "batched_reference_volumes",
    "clipped_periodic_voronoi_volumes",
    "compile_kernels",
    "neighbor_lists",
    "periodic_voronoi_volumes",
    "reference_volumes",
    "voronoi_volumes_from_edges",
]
