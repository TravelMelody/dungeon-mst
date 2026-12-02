"""
Generator dungeon prosedural berbasis Minimum Spanning Tree (MST).

Tahapan:
 1. Penempatan ruangan acak tanpa tumpang tindih
 2. Pembentukan graf (graf lengkap K_n atau triangulasi Delaunay)
 3. MST dengan algoritma Kruskal (Union-Find) atau Prim
 4. Penambahan sebagian kecil sisi non-MST (membentuk siklus)
 5. Pembuatan lorong berbentuk L pada grid tile
"""
import math
import random
import time
from itertools import combinations

import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components


# ---------------------------------------------------------------- ruangan
class Room:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def center(self):
        return (self.x + self.w // 2, self.y + self.h // 2)

    def overlaps(self, o, margin=2):
        return not (self.x + self.w + margin <= o.x or o.x + o.w + margin <= self.x or
                    self.y + self.h + margin <= o.y or o.y + o.h + margin <= self.y)


def place_rooms(n, width, height, rng, wmin=4, wmax=9, max_try=20000):
    rooms, tries = [], 0
    while len(rooms) < n and tries < max_try:
        tries += 1
        w, h = rng.randint(wmin, wmax), rng.randint(wmin, wmax)
        r = Room(rng.randint(1, width - w - 1), rng.randint(1, height - h - 1), w, h)
        if all(not r.overlaps(o) for o in rooms):
            rooms.append(r)
    return rooms


def map_size_for(n, wmax=9):
    """Ukuran peta membesar sebanding dengan n agar kepadatan ruangan tetap."""
    side = int(math.sqrt(n * (wmax + 6) ** 2 * 1.6))
    return int(side * 1.5), int(side / 1.5)


# ---------------------------------------------------------------- graf
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def complete_graph(pts):
    return [(dist(pts[i], pts[j]), i, j) for i, j in combinations(range(len(pts)), 2)]


def delaunay_graph(pts):
    tri = Delaunay(np.array(pts, dtype=float))
    es = set()
    for s in tri.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            i, j = sorted((int(s[a]), int(s[b])))
            es.add((i, j))
    return [(dist(pts[i], pts[j]), i, j) for i, j in es]


# ---------------------------------------------------------------- Union-Find
class DisjointSet:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]      # path compression (halving)
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra                        # union by rank
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


# ---------------------------------------------------------------- MST
def kruskal(n, edges):
    ds, mst = DisjointSet(n), []
    for w, u, v in sorted(edges):
        if ds.union(u, v):
            mst.append((w, u, v))
            if len(mst) == n - 1:
                break
    return mst


def prim_dense(pts):
    """Prim O(V^2) pada graf lengkap (tanpa daftar sisi eksplisit)."""
    n = len(pts)
    in_tree = [False] * n
    best = [math.inf] * n
    par = [-1] * n
    best[0] = 0.0
    mst = []
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: best[i])
        in_tree[u] = True
        if par[u] >= 0:
            mst.append((best[u], par[u], u))
        for v in range(n):
            if not in_tree[v]:
                d = dist(pts[u], pts[v])
                if d < best[v]:
                    best[v], par[v] = d, u
    return mst


def random_spanning_tree(n, edges, rng):
    """Pohon merentang acak (pembanding): Kruskal dengan urutan sisi diacak."""
    es = edges[:]
    rng.shuffle(es)
    ds, t = DisjointSet(n), []
    for w, u, v in es:
        if ds.union(u, v):
            t.append((w, u, v))
    return t


def add_loops(mst, candidates, p, rng):
    in_mst = {(min(u, v), max(u, v)) for _, u, v in mst}
    extra = [e for e in candidates if (min(e[1], e[2]), max(e[1], e[2])) not in in_mst
             and rng.random() < p]
    return mst + extra, extra


# ---------------------------------------------------------------- metrik graf
def graph_metrics(n, edges):
    m = np.zeros((n, n))
    for w, u, v in edges:
        m[u, v] = m[v, u] = w
    g = csr_matrix(m)
    d_w = shortest_path(g, directed=False)
    d_h = shortest_path(g, directed=False, unweighted=True)
    iu = np.triu_indices(n, 1)
    deg = np.bincount([x for _, u, v in edges for x in (u, v)], minlength=n)
    return {
        "mean_dist": float(d_w[iu].mean()),
        "mean_hops": float(d_h[iu].mean()),
        "diameter_hops": int(d_h.max()),
        "leaves": int((deg == 1).sum()),
        "cycles": len(edges) - n + 1,          # bilangan siklomatik
        "components": int(connected_components(g, directed=False)[0]),
        "total": float(sum(w for w, _, _ in edges)),
    }


# ---------------------------------------------------------------- tile map
def carve(rooms, edges, width, height):
    grid = np.zeros((height, width), dtype=np.uint8)   # 0 dinding, 1 ruangan, 2 lorong
    for r in rooms:
        grid[r.y:r.y + r.h, r.x:r.x + r.w] = 1
    for _, u, v in edges:
        (x1, y1), (x2, y2) = rooms[u].center, rooms[v].center
        for x in range(min(x1, x2), max(x1, x2) + 1):
            if grid[y1, x] == 0:
                grid[y1, x] = 2
        for y in range(min(y1, y2), max(y1, y2) + 1):
            if grid[y, x2] == 0:
                grid[y, x2] = 2
    return grid


def all_rooms_reachable(grid, rooms):
    from collections import deque
    h, w = grid.shape
    sx, sy = rooms[0].center
    seen = {(sx, sy)}
    q = deque([(sx, sy)])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny))
    return all(r.center in seen for r in rooms)


def generate(n, seed, p=0.15, width=None, height=None):
    rng = random.Random(seed)
    if width is None:
        width, height = map_size_for(n)
    rooms = place_rooms(n, width, height, rng)
    pts = [r.center for r in rooms]
    cand = delaunay_graph(pts)
    mst = kruskal(len(rooms), cand)
    final, extra = add_loops(mst, cand, p, rng)
    grid = carve(rooms, final, width, height)
    return dict(rooms=rooms, pts=pts, cand=cand, mst=mst, extra=extra, final=final,
                grid=grid, width=width, height=height)


# ================================================================= eksperimen
def exp_scaling(ns=(10, 25, 50, 100, 200, 400), trials=20):
    rows = []
    for n in ns:
        tk, tp, td, ok = [], [], [], True
        ne_k = ne_d = 0
        ratio = []
        for s in range(trials):
            rng = random.Random(1000 + s)
            W, H = map_size_for(n)
            rooms = place_rooms(n, W, H, rng)
            pts = [r.center for r in rooms]
            nn = len(pts)
            t = time.perf_counter(); ek = complete_graph(pts); mk = kruskal(nn, ek); tk.append(time.perf_counter() - t)
            t = time.perf_counter(); mp = prim_dense(pts); tp.append(time.perf_counter() - t)
            t = time.perf_counter(); ed = delaunay_graph(pts); md = kruskal(nn, ed); td.append(time.perf_counter() - t)
            wk, wp, wd = (sum(w for w, _, _ in m) for m in (mk, mp, md))
            ok &= abs(wk - wp) < 1e-6 and abs(wk - wd) < 1e-6 and len(mk) == nn - 1
            ne_k += len(ek); ne_d += len(ed)
            rt = random_spanning_tree(nn, ek, rng)
            ratio.append(wk / sum(w for w, _, _ in rt))
        rows.append(dict(n=n, E_k=ne_k / trials, E_d=ne_d / trials, ratio=float(np.mean(ratio)),
                         t_kruskal=1e3 * np.mean(tk), t_prim=1e3 * np.mean(tp), t_del=1e3 * np.mean(td), same=ok))
    return rows


def exp_loops(n=30, ps=(0.0, 0.05, 0.15, 0.30), trials=200):
    out = {}
    for p in ps:
        acc = {k: [] for k in ("mean_dist", "mean_hops", "diameter_hops", "leaves", "cycles", "total")}
        reach = 0
        for s in range(trials):
            d = generate(n, 5000 + s, p)
            m = graph_metrics(len(d["rooms"]), d["final"])
            for k in acc:
                acc[k].append(m[k])
            reach += all_rooms_reachable(d["grid"], d["rooms"])
        out[p] = {k: float(np.mean(v)) for k, v in acc.items()}
        out[p]["reach"] = reach / trials
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(exp_scaling(), indent=1, default=float))
    print(json.dumps(exp_loops(), indent=1, default=float))
