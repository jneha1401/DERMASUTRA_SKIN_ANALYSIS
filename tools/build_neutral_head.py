# tools/build_neutral_head
"""Build web/vendor/head/neutral_head.obj from the MakeHuman base mesh.

    python tools/build_neutral_head.py <path to MakeHuman base.obj>

The MakeHuman base mesh (CC0) is the program's neutral starting figure: no
gender, age or ethnicity sliders applied. This script keeps the head, neck and
shoulders, adds the eyeballs, smooths the result with one round of Catmull-Clark
subdivision and writes vertex normals, so the page can load it as it is.

Only needed again if the head asset has to be regenerated.
"""

import math
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "web" / "vendor" / "head" / "neutral_head.obj"

MIN_Y = 5.35      # just below the collarbones
MAX_ABS_X = 1.75  # inside the shoulder joints, so the arms are left out
KEEP = {"body": "head", "helper-l-eye": "eyes", "helper-r-eye": "eyes"}


def read_obj(path):
    verts, faces, group = [], defaultdict(list), None
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append(tuple(float(v) for v in parts[1:4]))
        elif parts[0] == "g":
            group = parts[1]
        elif parts[0] == "f" and group in KEEP:
            faces[KEEP[group]].append([int(t.split("/")[0]) - 1 for t in parts[1:]])
    return verts, faces


def crop(verts, faces):
    """Keep what lies inside the bust, and pull straddling faces onto the cut so the edge is clean."""
    def inside(i):
        return verts[i][1] > MIN_Y and abs(verts[i][0]) < MAX_ABS_X

    kept = [f for f in faces if any(inside(i) for i in f)]
    remap, out = {}, []
    for face in kept:
        for i in face:
            if i not in remap:
                x, y, z = verts[i]
                remap[i] = len(out)
                out.append((max(-MAX_ABS_X, min(MAX_ABS_X, x)), max(MIN_Y, y), z))
    return out, [[remap[i] for i in f] for f in kept]


def mean(points):
    n = len(points)
    return tuple(sum(p[k] for p in points) / n for k in range(3))


def catmull_clark(verts, faces):
    """One subdivision step for a quad mesh with open boundaries."""
    face_points = [mean([verts[i] for i in f]) for f in faces]
    edge_faces = defaultdict(list)
    vert_faces = defaultdict(list)
    for fi, face in enumerate(faces):
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            edge_faces[(min(a, b), max(a, b))].append(fi)
            vert_faces[a].append(fi)

    out = [None] * len(verts)
    edge_index = {}
    vert_edges = defaultdict(list)
    for edge, adjacent in edge_faces.items():
        a, b = edge
        vert_edges[a].append(edge)
        vert_edges[b].append(edge)
        if len(adjacent) == 2:
            point = mean([verts[a], verts[b], face_points[adjacent[0]], face_points[adjacent[1]]])
        else:
            point = mean([verts[a], verts[b]])
        edge_index[edge] = len(out)
        out.append(point)

    for vi, position in enumerate(verts):
        edges = vert_edges[vi]
        boundary = [e for e in edges if len(edge_faces[e]) != 2]
        if boundary:
            others = [verts[e[0] if e[1] == vi else e[1]] for e in boundary]
            out[vi] = tuple((6 * position[k] + sum(o[k] for o in others[:2])) / 8 for k in range(3))
            continue
        n = len(edges)
        f = mean([face_points[fi] for fi in vert_faces[vi]])
        r = mean([mean([verts[e[0]], verts[e[1]]]) for e in edges])
        out[vi] = tuple((f[k] + 2 * r[k] + (n - 3) * position[k]) / n for k in range(3))

    face_index = {}
    for fi, point in enumerate(face_points):
        face_index[fi] = len(out)
        out.append(point)

    quads = []
    for fi, face in enumerate(faces):
        n = len(face)
        for k, vertex in enumerate(face):
            nxt, prev = face[(k + 1) % n], face[(k - 1) % n]
            quads.append([vertex, edge_index[(min(vertex, nxt), max(vertex, nxt))],
                          face_index[fi], edge_index[(min(vertex, prev), max(vertex, prev))]])
    return out, quads


def normals(verts, faces):
    acc = [[0.0, 0.0, 0.0] for _ in verts]
    for face in faces:
        a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
        u = [b[k] - a[k] for k in range(3)]
        v = [c[k] - a[k] for k in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        for i in face:
            for k in range(3):
                acc[i][k] += n[k]
    out = []
    for n in acc:
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        out.append(tuple(c / length for c in n))
    return out


def main():
    verts, groups = read_obj(sys.argv[1])
    lines = [
        "# Neutral head for the Dermasutra skin map demo.",
        "# Derived from the MakeHuman base mesh (CC0 1.0), https://github.com/makehumancommunity/makehuman",
        "# Head, neck and shoulders only; one Catmull-Clark subdivision. See tools/build_neutral_head.py.",
    ]
    offset = 0
    for name in ("head", "eyes"):
        v, f = crop(verts, groups[name])
        v, f = catmull_clark(v, f)
        n = normals(v, f)
        lines.append("o {}".format(name))
        lines += ["v {:.5f} {:.5f} {:.5f}".format(*p) for p in v]
        lines += ["vn {:.4f} {:.4f} {:.4f}".format(*p) for p in n]
        lines += ["f " + " ".join("{0}//{0}".format(i + 1 + offset) for i in face) for face in f]
        offset += len(v)
        print(name, len(v), "vertices", len(f), "quads")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
