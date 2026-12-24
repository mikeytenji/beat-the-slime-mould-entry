"""Beat the slime mould: design a railway from where people live.

Recipe: hub points on the densest population cells; every plausible link
between peaks and hubs (Delaunay + nearest neighbours) is a candidate.
Simulated annealing over the link set minimises track length plus heavy
penalties for falling short on the three tests (people within 1 km,
detour between peaks, bridge track that strands a peak). Long links are
split and hub points are then moved continuously so lines bend through
dense cells, and the anneal runs again warm.

The people-near target adapts to the city: the share of people living
in dense cells (over 5,000/km2) predicts how much of the population a
real railway plausibly reaches, so sprawling low-density cities get a
lower target than compact dense ones instead of burning track chasing
coverage the real network never had.
"""
import json
import math
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree

try:
    from numba import njit
except Exception:  # pragma: no cover - final machine has numba
    def njit(f=None, **kw):
        return f if f is not None else (lambda g: g)

# --- tunables -------------------------------------------------------------
HUBS = 380
HUB_SPACING = 1.0
HUB_MIN_SHARE = 0.00025
EDGE_MAX = 18.0
T_DET = 1.44
PEN_NEAR = 12000.0
PEN_DET = 3000.0
PEN_BRIDGE = 1.0
PEN_DET_EXCESS = 2500.0  # per unit mean pair-detour excess over 1.65
SEED = 20261224


@njit
def eval_graph(eu, ev, ew, n_nodes, n_peak, peak_xy):
    """(mean detour, mean pair-detour excess over 1.40, bridge km,
    unreachable peak pairs, selected km outside the peak component)."""
    m = len(eu)
    deg = np.zeros(n_nodes, np.int64)
    for i in range(m):
        deg[eu[i]] += 1
        deg[ev[i]] += 1
    off = np.zeros(n_nodes + 1, np.int64)
    for i in range(n_nodes):
        off[i + 1] = off[i] + deg[i]
    nbr = np.empty(2 * m, np.int64)
    wgt = np.empty(2 * m, np.float64)
    eid = np.empty(2 * m, np.int64)
    cur = off[:-1].copy()
    for i in range(m):
        a, b = eu[i], ev[i]
        nbr[cur[a]] = b; wgt[cur[a]] = ew[i]; eid[cur[a]] = i; cur[a] += 1
        nbr[cur[b]] = a; wgt[cur[b]] = ew[i]; eid[cur[b]] = i; cur[b] += 1

    in_comp = np.zeros(n_nodes, np.bool_)
    stack = np.empty(n_nodes, np.int64)
    sp = 0
    stack[sp] = 0; sp += 1; in_comp[0] = True
    while sp > 0:
        sp -= 1
        u = stack[sp]
        for k in range(off[u], off[u + 1]):
            v = nbr[k]
            if not in_comp[v]:
                in_comp[v] = True
                stack[sp] = v; sp += 1
    disconn_km = 0.0
    for i in range(m):
        if not in_comp[eu[i]]:
            disconn_km += ew[i]

    disc = np.full(n_nodes, -1, np.int64)
    low = np.zeros(n_nodes, np.int64)
    par_edge = np.full(n_nodes, -1, np.int64)
    par_node = np.full(n_nodes, -1, np.int64)
    sub_peaks = np.zeros(n_nodes, np.int64)
    bridge_km = 0.0
    timer = 0
    it_idx = np.zeros(n_nodes, np.int64)
    for root in range(n_nodes):
        if disc[root] != -1 or deg[root] == 0:
            continue
        disc[root] = low[root] = timer; timer += 1
        it_idx[root] = off[root]
        sp = 0
        stack[sp] = root; sp += 1
        while sp > 0:
            u = stack[sp - 1]
            if it_idx[u] < off[u + 1]:
                k = it_idx[u]; it_idx[u] += 1
                v = nbr[k]
                if eid[k] == par_edge[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer; timer += 1
                    par_edge[v] = eid[k]; par_node[v] = u
                    it_idx[v] = off[v]
                    stack[sp] = v; sp += 1
                elif disc[v] < disc[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                sp -= 1
                if u < n_peak:
                    sub_peaks[u] += 1
                p = par_node[u]
                if p != -1:
                    sub_peaks[p] += sub_peaks[u]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p] and 0 < sub_peaks[u] < n_peak:
                        bridge_km += ew[par_edge[u]]

    dist = np.empty(n_nodes, np.float64)
    heap_d = np.empty(4 * m + 16, np.float64)
    heap_v = np.empty(4 * m + 16, np.int64)
    det_sum = 0.0
    det_excess = 0.0
    det_cnt = 0
    unreachable = 0
    for s in range(n_peak):
        for i in range(n_nodes):
            dist[i] = 1e18
        dist[s] = 0.0
        hn = 1
        heap_d[0] = 0.0; heap_v[0] = s
        while hn > 0:
            hn -= 1
            d = heap_d[0]; u = heap_v[0]
            if hn > 0:
                heap_d[0] = heap_d[hn]; heap_v[0] = heap_v[hn]
                i = 0
                while True:
                    l, r, sm = 2 * i + 1, 2 * i + 2, i
                    if l < hn and heap_d[l] < heap_d[sm]:
                        sm = l
                    if r < hn and heap_d[r] < heap_d[sm]:
                        sm = r
                    if sm == i:
                        break
                    heap_d[i], heap_d[sm] = heap_d[sm], heap_d[i]
                    heap_v[i], heap_v[sm] = heap_v[sm], heap_v[i]
                    i = sm
            if d > dist[u]:
                continue
            for k in range(off[u], off[u + 1]):
                v = nbr[k]
                nd = d + wgt[k]
                if nd < dist[v]:
                    dist[v] = nd
                    heap_d[hn] = nd; heap_v[hn] = v; hn += 1
                    i = hn - 1
                    while i > 0:
                        p = (i - 1) // 2
                        if heap_d[p] <= heap_d[i]:
                            break
                        heap_d[p], heap_d[i] = heap_d[i], heap_d[p]
                        heap_v[p], heap_v[i] = heap_v[i], heap_v[p]
                        i = p
        for t in range(s + 1, n_peak):
            if dist[t] >= 1e17:
                unreachable += 1
            else:
                dx = peak_xy[s, 0] - peak_xy[t, 0]
                dy = peak_xy[s, 1] - peak_xy[t, 1]
                pd = dist[t] / math.sqrt(dx * dx + dy * dy)
                det_sum += pd
                if pd > 1.65:
                    det_excess += pd - 1.65
                det_cnt += 1
    detour = det_sum / det_cnt if det_cnt else 9.9
    excess = det_excess / det_cnt if det_cnt else 9.9
    return detour, excess, bridge_km, unreachable, disconn_km


def near_target(people):
    """Adaptive people-near target from the dense-cell population share."""
    P = np.array(people, float)
    ys = np.round(P[:, 1], 3)
    # cell width from the fullest row of cells (grid shears with latitude)
    vals, cnts = np.unique(ys, return_counts=True)
    row = np.sort(P[ys == vals[np.argmax(cnts)], 0])
    dx = np.median(np.diff(row)) if len(row) > 2 else 0.7
    area = max(dx, 0.2) * 0.927
    dense_share = P[P[:, 2] / area > 5000, 2].sum() / P[:, 2].sum()
    return float(np.clip(0.34 + 0.68 * dense_share, 0.57, 0.775))


class Solver:
    def __init__(self, people, peaks):
        self.P = np.array(people, float)
        self.K = np.array(peaks, float)
        self.n_peak = len(self.K)
        self.total_pop = self.P[:, 2].sum()
        self.cell_pop = self.P[:, 2]
        self.tree = cKDTree(self.P[:, :2])
        self.buckets = {}
        for i, (x, y) in enumerate(self.P[:, :2]):
            self.buckets.setdefault((int(x // 1), int(y // 1)), []).append(i)
        self.buckets = {k: np.array(v, np.int64)
                        for k, v in self.buckets.items()}
        self.t_near = near_target(people)
        self.rng = np.random.default_rng(SEED)
        self._terminals()
        self._candidates()
        self._init_mst()

    # -- construction ------------------------------------------------------
    def _terminals(self):
        P, K = self.P, self.K
        balls = self.tree.query_ball_point(P[:, :2], 1.0)
        pop1 = np.array([P[b, 2].sum() if b else 0.0 for b in balls])
        hubs = []
        for i in np.argsort(-pop1, kind="stable"):
            if len(hubs) >= HUBS or pop1[i] < HUB_MIN_SHARE * self.total_pop:
                break
            xy = P[i, :2]
            if np.hypot(*(K - xy).T).min() < 0.6:
                continue
            if hubs and np.hypot(*(np.array(hubs) - xy).T).min() < HUB_SPACING:
                continue
            b = balls[i]
            w = P[b, 2]
            hubs.append((P[b, :2] * w[:, None]).sum(0) / w.sum())
        self.T = np.vstack([K, np.array(hubs)]) if hubs else K.copy()

    def _candidates(self):
        T, n = self.T, len(self.T)
        edges = set()
        for t in Delaunay(T).simplices:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                edges.add((min(int(a), int(b)), max(int(a), int(b))))
        _, idx = cKDTree(T).query(T, k=min(15, n))
        for a in range(n):
            for b in idx[a, 1:]:
                b = int(b)
                edges.add((min(a, b), max(a, b)))
        keep = []
        for a, b in sorted(edges):
            if np.hypot(*(T[a] - T[b])) <= EDGE_MAX:
                keep.append((a, b))
        have = set(keep)
        for a in range(self.n_peak):  # each peak keeps 6 nearest links
            near = np.argsort(np.hypot(*(T - T[a]).T), kind="stable")[1:7]
            for b in near:
                e = (min(a, int(b)), max(a, int(b)))
                if e not in have:
                    keep.append(e)
                    have.add(e)
        self.E = np.array(sorted(keep), np.int64)
        self._refresh_edges()

    def _refresh_edges(self):
        self.L = np.hypot(*(self.T[self.E[:, 0]] - self.T[self.E[:, 1]]).T)
        self.cells = [self._seg_cells(self.T[a], self.T[b]) for a, b in self.E]
        self.edge_pop = np.array(
            [self.cell_pop[c].sum() if len(c) else 0.0 for c in self.cells])
        self._build_csr()

    def _build_csr(self):
        lens = np.array([len(c) for c in self.cells], np.int64)
        self.csr_cells = (np.concatenate(self.cells) if lens.sum()
                          else np.empty(0, np.int64))
        self.csr_edge = np.repeat(np.arange(len(self.E)), lens)

    def gains(self):
        """Uncovered people each candidate link would newly reach."""
        mask = self.counts[self.csr_cells] == 0
        return np.bincount(self.csr_edge[mask],
                           weights=self.cell_pop[self.csr_cells[mask]],
                           minlength=len(self.E))

    def uniques(self):
        """People only this link reaches (for selected links)."""
        mask = self.counts[self.csr_cells] == 1
        return np.bincount(self.csr_edge[mask],
                           weights=self.cell_pop[self.csr_cells[mask]],
                           minlength=len(self.E))

    def _seg_cells(self, p, q):
        seg = q - p
        ln = np.hypot(*seg)
        if ln < 1e-9:
            return np.empty(0, np.int64)
        x0 = math.floor(min(p[0], q[0]) - 1)
        x1 = math.floor(max(p[0], q[0]) + 1)
        y0 = math.floor(min(p[1], q[1]) - 1)
        y1 = math.floor(max(p[1], q[1]) + 1)
        parts = [self.buckets[(x, y)]
                 for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)
                 if (x, y) in self.buckets]
        if not parts:
            return np.empty(0, np.int64)
        idx = np.concatenate(parts)
        rel = self.P[idx, :2] - p
        t = np.clip((rel @ seg) / (ln * ln), 0, 1)
        d = np.hypot(*(rel - t[:, None] * seg).T)
        return np.sort(idx[d <= 1.0])

    def _init_mst(self):
        n = len(self.T)
        g = csr_matrix((self.L, (self.E[:, 0], self.E[:, 1])), shape=(n, n))
        g = g + g.T
        mst = minimum_spanning_tree(g).tocoo()
        eset = {(int(a), int(b)): i for i, (a, b) in enumerate(self.E)}
        self.sel = np.zeros(len(self.E), bool)
        for a, b in zip(mst.row, mst.col):
            self.sel[eset[(min(int(a), int(b)), max(int(a), int(b)))]] = True
        self._recount()

    def _recount(self):
        self.counts = np.zeros(len(self.P), np.int64)
        for i in np.where(self.sel)[0]:
            self.counts[self.cells[i]] += 1
        self.covered = self.cell_pop[self.counts > 0].sum()
        self.length = self.L[self.sel].sum()
        self.m = self._metrics()
        self.unreach = self.m[3]
        self.obj = self._objective(self.length, self.covered, self.m)

    def _metrics(self):
        e = self.E[self.sel]
        return eval_graph(e[:, 0].copy(), e[:, 1].copy(),
                          self.L[self.sel].copy(), len(self.T),
                          self.n_peak, self.K)

    def _objective(self, length, covered, m):
        det, excess, bridge, unreach, disconn = m
        near = covered / self.total_pop
        return (length
                + PEN_NEAR * max(0.0, self.t_near - near)
                + PEN_DET * max(0.0, det - T_DET)
                + PEN_DET_EXCESS * excess
                + PEN_BRIDGE * bridge
                + 10.0 * max(0.0, bridge - 0.012 * length)
                + 5000.0 * unreach
                + 100.0 * disconn)

    # -- moves -------------------------------------------------------------
    def _apply(self, moves):
        d_len = 0.0
        for i, on in moves:
            c = self.cells[i]
            if on:
                self.sel[i] = True
                d_len += self.L[i]
                self.covered += self.cell_pop[c[self.counts[c] == 0]].sum()
                self.counts[c] += 1
            else:
                self.sel[i] = False
                d_len -= self.L[i]
                self.counts[c] -= 1
                self.covered -= self.cell_pop[c[self.counts[c] == 0]].sum()
        self.length += d_len
        return d_len

    def _revert(self, moves, d_len):
        for i, on in reversed(moves):
            c = self.cells[i]
            if on:
                self.sel[i] = False
                self.counts[c] -= 1
                self.covered -= self.cell_pop[c[self.counts[c] == 0]].sum()
            else:
                self.sel[i] = True
                self.covered += self.cell_pop[c[self.counts[c] == 0]].sum()
                self.counts[c] += 1
        self.length -= d_len

    def greedy_cover(self, max_adds=260):
        """Add links with the best uncovered-people gain per km while the
        objective improves; gives the anneal a feasible starting point."""
        for _ in range(max_adds):
            gain = self.gains()
            cand = np.where(~self.sel)[0]
            if not len(cand):
                break
            cand = cand[np.argsort(-(gain[cand] / (self.L[cand] + 0.5)))][:40]
            best_i, best_new = None, self.obj
            for i in cand:
                d = self._apply([(i, True)])
                m = self._metrics()
                new = self._objective(self.length, self.covered, m)
                self._revert([(i, True)], d)
                if new < best_new - 1e-9:
                    best_i, best_new = i, new
            if best_i is None:
                break
            self._apply([(best_i, True)])
            self.m = self._metrics()
            self.unreach = self.m[3]
            self.obj = best_new

    def _bias_cdfs(self):
        gain = self.gains()
        add_bias = gain / (self.L + 0.5) + 0.002 * self.total_pop / (self.L + 0.5)
        uniq = self.uniques()
        rem_bias = (self.L + 0.5) / (uniq + 0.002 * self.total_pop)
        return (np.cumsum(add_bias / add_bias.sum()),
                np.cumsum(rem_bias / rem_bias.sum()))

    def sa(self, iters, t0=6.0, t1=0.02):
        rng = self.rng
        add_cdf, rem_cdf = self._bias_cdfs()
        best_sel, best_obj = self.sel.copy(), self.obj
        for it in range(iters):
            if it and it % 4000 == 0:
                add_cdf, rem_cdf = self._bias_cdfs()
            temp = t0 * (t1 / t0) ** (it / iters)
            r = rng.random()
            if r < 0.45:
                moves = [(int(np.searchsorted(add_cdf, rng.random())), True)]
            elif r < 0.90:
                moves = [(int(np.searchsorted(rem_cdf, rng.random())), False)]
            else:
                moves = [(int(np.searchsorted(add_cdf, rng.random())), True),
                         (int(np.searchsorted(rem_cdf, rng.random())), False)]
            moves = [(i, on) for i, on in moves if self.sel[i] != on]
            if not moves:
                continue
            d_len = self._apply(moves)
            m = self._metrics()
            new = self._objective(self.length, self.covered, m)
            if new <= self.obj or rng.random() < math.exp(-(new - self.obj) / temp):
                self.obj = new
                self.m = m
                self.unreach = m[3]
                if new < best_obj:
                    best_obj, best_sel = new, self.sel.copy()
            else:
                self._revert(moves, d_len)
        self.sel = best_sel
        self._recount()

    def polish(self):
        """Greedy single-link removals and additions while they help."""
        for _ in range(4):
            improved = False
            for i in list(np.where(self.sel)[0]):
                d = self._apply([(i, False)])
                m = self._metrics()
                new = self._objective(self.length, self.covered, m)
                if new < self.obj - 1e-9 and m[3] == 0:
                    self.obj, self.m = new, m
                    self.unreach = m[3]
                    improved = True
                else:
                    self._revert([(i, False)], d)
            # additions: shortlist by uncovered people per km
            gain = self.gains()
            cand = np.where(~self.sel)[0]
            cand = cand[np.argsort(-(gain[cand] / (self.L[cand] + 0.5)))][:300]
            for i in cand:
                d = self._apply([(i, True)])
                m = self._metrics()
                new = self._objective(self.length, self.covered, m)
                if new < self.obj - 1e-9:
                    self.obj, self.m = new, m
                    self.unreach = m[3]
                    improved = True
                else:
                    self._revert([(i, True)], d)
            if not improved:
                break

    def split_long(self, min_len=3.2):
        """Insert a movable node in the middle of long selected links."""
        new_nodes, new_edges, new_sel = [], [], []
        sel_idx = list(np.where(self.sel)[0])
        for i in sel_idx:
            if self.L[i] <= min_len:
                continue
            a, b = int(self.E[i, 0]), int(self.E[i, 1])
            mid = (self.T[a] + self.T[b]) / 2
            node = len(self.T) + len(new_nodes)
            new_nodes.append(mid)
            self.sel[i] = False
            new_edges += [(min(a, node), max(a, node)),
                          (min(b, node), max(b, node))]
            new_sel += [True, True]
        if not new_nodes:
            return
        self.T = np.vstack([self.T, np.array(new_nodes)])
        # candidate links from each new node to its nearest terminals
        _, idx = cKDTree(self.T).query(self.T[-len(new_nodes):], k=9)
        have = {(int(a), int(b)) for a, b in self.E} | set(new_edges)
        base = len(self.T) - len(new_nodes)
        for j, row in enumerate(idx):
            node = base + j
            for b in row[1:]:
                e = (min(node, int(b)), max(node, int(b)))
                if e not in have:
                    new_edges.append(e)
                    new_sel.append(False)
                    have.add(e)
        self.E = np.vstack([self.E, np.array(new_edges, np.int64)])
        self.sel = np.r_[self.sel, np.array(new_sel, bool)]
        self._refresh_edges()
        self._recount()

    def add_gap_hubs(self, max_new=70):
        """New terminals where uncovered people cluster, with candidate
        links to nearby terminals, so coverage can grow into gaps the
        original hub placement missed."""
        P = self.P
        balls = self.tree.query_ball_point(P[:, :2], 1.0)
        unc = np.where(self.counts == 0, P[:, 2], 0.0)
        score = np.array([unc[b].sum() if b else 0.0 for b in balls])
        new_nodes = []
        for i in np.argsort(-score, kind="stable"):
            if len(new_nodes) >= max_new or score[i] < 0.0004 * self.total_pop:
                break
            xy = P[i, :2]
            if np.hypot(*(self.T - xy).T).min() < 1.1:
                continue
            if new_nodes and np.hypot(*(np.array(new_nodes) - xy).T).min() < 1.1:
                continue
            new_nodes.append(xy)
        if not new_nodes:
            return
        base = len(self.T)
        self.T = np.vstack([self.T, np.array(new_nodes)])
        _, idx = cKDTree(self.T).query(self.T[base:], k=11)
        have = {(int(a), int(b)) for a, b in self.E}
        new_edges = []
        for j, row in enumerate(idx):
            node = base + j
            for b in row[1:]:
                e = (min(node, int(b)), max(node, int(b)))
                if e not in have:
                    new_edges.append(e)
                    have.add(e)
        self.E = np.vstack([self.E, np.array(new_edges, np.int64)])
        self.sel = np.r_[self.sel, np.zeros(len(new_edges), bool)]
        self._refresh_edges()
        self._recount()

    def relocate(self, passes=3):
        """Pattern-search move of every non-peak node that carries track."""
        for _ in range(passes):
            improved = False
            incident = {}
            for i in np.where(self.sel)[0]:
                for a in self.E[i]:
                    incident.setdefault(int(a), []).append(int(i))
            for node in range(self.n_peak, len(self.T)):
                inc = incident.get(node, [])
                if not inc:
                    continue
                obj_before = self.obj
                best_xy, best_obj = self.T[node].copy(), self.obj
                old_L = {i: self.L[i] for i in inc}
                old_cells = {i: self.cells[i] for i in inc}
                old_union = np.unique(np.concatenate(
                    [old_cells[i] for i in inc])) if inc else np.empty(0, np.int64)
                trials = []
                for step in (0.4, 0.2, 0.1, 0.05):
                    for ang in range(8):
                        d = step * np.array([math.cos(ang * math.pi / 4),
                                             math.sin(ang * math.pi / 4)])
                        xy = np.clip(best_xy + d, -30.4, 30.4)
                        new_L, new_cells = {}, {}
                        for i in inc:
                            a, b = self.E[i]
                            pa = xy if a == node else self.T[a]
                            pb = xy if b == node else self.T[b]
                            new_L[i] = np.hypot(*(pa - pb))
                            new_cells[i] = self._seg_cells(pa, pb)
                        length_t = (self.length - sum(old_L.values())
                                    + sum(new_L.values()))
                        for i in inc:
                            self.counts[old_cells[i]] -= 1
                        covered_t = self.covered - self.cell_pop[
                            old_union[self.counts[old_union] == 0]].sum()
                        for i in inc:
                            c = new_cells[i]
                            covered_t += self.cell_pop[
                                c[self.counts[c] == 0]].sum()
                            self.counts[c] += 1
                        for i in inc:  # restore counts
                            self.counts[new_cells[i]] -= 1
                        for i in inc:
                            self.counts[old_cells[i]] += 1
                        approx = self._objective(length_t, covered_t, self.m)
                        trials.append((approx, xy, new_L, length_t, covered_t))
                trials.sort(key=lambda t: t[0])
                for approx, xy, new_L, length_t, covered_t in trials[:4]:
                    if approx > best_obj + 30:
                        break
                    for i in inc:
                        self.L[i] = new_L[i]
                    m = self._metrics()
                    obj_t = self._objective(length_t, covered_t, m)
                    for i in inc:
                        self.L[i] = old_L[i]
                    if obj_t < best_obj - 1e-9 and m[3] == 0:
                        best_obj, best_xy = obj_t, xy.copy()
                if not np.array_equal(best_xy, self.T[node]):
                    self.T[node] = best_xy
                    for i in inc:
                        a, b = self.E[i]
                        self.L[i] = np.hypot(*(self.T[a] - self.T[b]))
                        self.cells[i] = self._seg_cells(self.T[a], self.T[b])
                    self._build_csr()
                    self._recount()
                    improved = improved or best_obj < obj_before - 1e-9
            if not improved:
                break


def solve(people, peaks):
    s = Solver(people, peaks)
    # scale the search budget down on large candidate graphs so a city
    # stays well inside the 10-minute limit on slower machines
    scale = min(1.0, max(0.5, 3000 / len(s.E)))
    s.greedy_cover()
    s.sa(int(60000 * scale))
    s.polish()
    s.split_long()
    s.relocate(passes=3)
    s.add_gap_hubs()
    s.greedy_cover(max_adds=120)
    s.sa(int(25000 * scale), t0=2.5, t1=0.02)
    s.polish()
    s.relocate(passes=3)
    s.add_gap_hubs()
    s.greedy_cover(max_adds=80)
    s.sa(int(15000 * scale), t0=1.2, t1=0.02)
    s.polish()
    s.split_long(min_len=2.6)
    s.relocate(passes=2)
    s.polish()
    if s.m[4] > 0:  # disconnected track is not scored: drop and repair
        adj = [[] for _ in range(len(s.T))]
        for a, b in s.E[s.sel]:
            adj[a].append(b)
            adj[b].append(a)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        for i in np.where(s.sel)[0]:
            if s.E[i, 0] not in seen:
                s.sel[i] = False
        s._recount()
        s.greedy_cover(max_adds=80)
        s.polish()

    # prune track not connected to the peaks (it would not be scored)
    adj = [[] for _ in range(len(s.T))]
    for a, b in s.E[s.sel]:
        adj[a].append(b)
        adj[b].append(a)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    links = [[int(a), int(b)] for a, b in s.E[s.sel] if a in seen]
    used = sorted({x for link in links for x in link} | set(range(s.n_peak)))
    remap = {old: i for i, old in enumerate(used)}
    nodes = [[float(s.T[i, 0]), float(s.T[i, 1])] for i in used]
    links = [[remap[a], remap[b]] for a, b in links]
    return {"nodes": nodes, "links": links,
            "peaks": [remap[i] for i in range(s.n_peak)]}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city["people"], city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))
