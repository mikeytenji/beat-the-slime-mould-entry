"""Beat the slime mould: design a railway from where people live.

Recipe: hub points on the densest population cells; every plausible link
between peaks and hubs (Delaunay + nearest neighbours) is a candidate.
Simulated annealing over the link set minimises track length plus heavy
penalties for falling short on the three tests (people within 1 km,
detour between peaks, bridge track that strands a peak). Long links are
split and hub points are then moved continuously so lines bend through
dense cells, and the anneal runs again warm.

All three targets adapt to the city, calibrated on 28 measured
cities: the people-near target follows density, centrality and size
(ultra-dense compact cities get a much higher one); the detour target
rises where few populated cells mean a young radial network whose
real detour is high; and the bridge cap is loose where real networks
strand much track, tight in meshy metros. Sprawling cities therefore
do not burn track chasing a mesh the real network never had, while
mature metros keep their safety margins.
"""
import json
import math
import time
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

HUBS = 380
HUB_SPACING = 1.0
HUB_MIN_SHARE = 0.00025
EDGE_MAX = 18.0
T_DET = 0.0  # 0 = adaptive by city
PEN_NEAR = 9000.0
PEN_DET = 1500.0
PEN_BRIDGE = 0.15
BRIDGE_CAP = -1.0  # -1 = adaptive by population
PEN_DET_EXCESS = 800.0
EXCESS_TH = 1.65
T_NEAR_OFF = 0.0
T_NEAR_FLOOR = 0.58
T_NEAR_CAP = 0.80
SA_MULT = 2.2
CAP_PEN = -1.0  # -1 = adaptive by bridge cap
SEED = 20261224
DEADLINE = [None]


@njit
def eval_graph(eu, ev, ew, n_nodes, n_peak, peak_xy, peak_p, peak_log, sources, is_source):
    """(weighted detour, weighted excess, weighted bridge km, unreachable,
    disconnected km, bridge km) over the selected links. Degree-2 chains
    are contracted first: distances and bridge km are preserved, and the
    graph the Dijkstras run on is far smaller."""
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

    # contract degree-2 non-peak chains
    cu = np.empty(m, np.int64)
    cv = np.empty(m, np.int64)
    cw = np.empty(m, np.float64)
    cm = 0
    seen_e = np.zeros(m, np.bool_)
    disconn_km = 0.0
    for h in range(n_nodes):
        if deg[h] == 2 and h >= n_peak:
            continue
        for k in range(off[h], off[h + 1]):
            if seen_e[eid[k]]:
                continue
            # walk the chain from h along edge eid[k]
            length = wgt[k]
            seen_e[eid[k]] = True
            prev_e = eid[k]
            node = nbr[k]
            while deg[node] == 2 and node >= n_peak:
                nxt_e = -1
                nxt_node = -1
                nxt_w = 0.0
                for kk in range(off[node], off[node + 1]):
                    if eid[kk] == prev_e:
                        continue
                    nxt_e = eid[kk]
                    nxt_node = nbr[kk]
                    nxt_w = wgt[kk]
                    break
                if nxt_e == -1:
                    break
                seen_e[nxt_e] = True
                length += nxt_w
                prev_e = nxt_e
                node = nxt_node
            if node == h:
                # cycle hanging off one hub: no bridges, no detour effect;
                # count its km as disconnected unless hub is in peak comp
                cu[cm] = h; cv[cm] = h; cw[cm] = length; cm += 1
            else:
                cu[cm] = h; cv[cm] = node; cw[cm] = length; cm += 1
    # pure cycles with no hub (disconnected track)
    for i in range(m):
        if not seen_e[i]:
            disconn_km += ew[i]
            seen_e[i] = True

    # contracted adjacency
    cdeg = np.zeros(n_nodes, np.int64)
    for i in range(cm):
        if cu[i] != cv[i]:
            cdeg[cu[i]] += 1
            cdeg[cv[i]] += 1
    coff = np.zeros(n_nodes + 1, np.int64)
    for i in range(n_nodes):
        coff[i + 1] = coff[i] + cdeg[i]
    cnbr = np.empty(2 * cm, np.int64)
    cwgt = np.empty(2 * cm, np.float64)
    ceid = np.empty(2 * cm, np.int64)
    ccur = coff[:-1].copy()
    for i in range(cm):
        if cu[i] == cv[i]:
            continue
        a, b = cu[i], cv[i]
        cnbr[ccur[a]] = b; cwgt[ccur[a]] = cw[i]; ceid[ccur[a]] = i; ccur[a] += 1
        cnbr[ccur[b]] = a; cwgt[ccur[b]] = cw[i]; ceid[ccur[b]] = i; ccur[b] += 1

    in_comp = np.zeros(n_nodes, np.bool_)
    stack = np.empty(n_nodes, np.int64)
    sp = 0
    stack[sp] = 0; sp += 1; in_comp[0] = True
    while sp > 0:
        sp -= 1
        u = stack[sp]
        for k in range(coff[u], coff[u + 1]):
            v = cnbr[k]
            if not in_comp[v]:
                in_comp[v] = True
                stack[sp] = v; sp += 1
    for i in range(cm):
        if not in_comp[cu[i]]:
            disconn_km += cw[i]

    disc = np.full(n_nodes, -1, np.int64)
    low = np.zeros(n_nodes, np.int64)
    par_edge = np.full(n_nodes, -1, np.int64)
    par_node = np.full(n_nodes, -1, np.int64)
    sub_peaks = np.zeros(n_nodes, np.int64)
    sub_log = np.zeros(n_nodes, np.float64)
    total_log = 0.0
    for i in range(n_peak):
        total_log += peak_log[i]
    bridge_km = 0.0
    bridge50_km = 0.0
    timer = 0
    it_idx = np.zeros(n_nodes, np.int64)
    for root in range(n_nodes):
        if disc[root] != -1 or cdeg[root] == 0:
            continue
        disc[root] = low[root] = timer; timer += 1
        it_idx[root] = coff[root]
        sp = 0
        stack[sp] = root; sp += 1
        while sp > 0:
            u = stack[sp - 1]
            if it_idx[u] < coff[u + 1]:
                k = it_idx[u]; it_idx[u] += 1
                v = cnbr[k]
                if ceid[k] == par_edge[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer; timer += 1
                    par_edge[v] = ceid[k]; par_node[v] = u
                    it_idx[v] = coff[v]
                    stack[sp] = v; sp += 1
                elif disc[v] < disc[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                sp -= 1
                if u < n_peak:
                    sub_peaks[u] += 1
                    sub_log[u] += peak_log[u]
                p = par_node[u]
                if p != -1:
                    sub_peaks[p] += sub_peaks[u]
                    sub_log[p] += sub_log[u]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p] and 0 < sub_peaks[u] < n_peak:
                        w_in = 1.0 - math.exp(sub_log[u])
                        w_out = 1.0 - math.exp(total_log - sub_log[u])
                        bridge_km += cw[par_edge[u]] * w_in * w_out
                        bridge50_km += cw[par_edge[u]]

    dist = np.empty(n_nodes, np.float64)
    heap_d = np.empty(4 * cm + 16, np.float64)
    heap_v = np.empty(4 * cm + 16, np.int64)
    det_sum = 0.0
    det_excess = 0.0
    det_cnt = 0.0
    unreachable = 0
    for i in range(n_peak):
        if not in_comp[i]:
            unreachable += 25
    for si in range(len(sources)):
        s = sources[si]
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
            for k in range(coff[u], coff[u + 1]):
                v = cnbr[k]
                nd = d + cwgt[k]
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
        for t in range(n_peak):
            if t == s or (is_source[t] and t < s):
                continue
            if dist[t] >= 1e17:
                pass
            else:
                dx = peak_xy[s, 0] - peak_xy[t, 0]
                dy = peak_xy[s, 1] - peak_xy[t, 1]
                pd = dist[t] / math.sqrt(dx * dx + dy * dy)
                w = peak_p[s] * peak_p[t]
                det_sum += w * pd
                if pd > EXCESS_TH:
                    det_excess += w * (pd - EXCESS_TH)
                det_cnt += w
    detour = det_sum / det_cnt if det_cnt else 9.9
    excess = det_excess / det_cnt if det_cnt else 9.9
    return detour, excess, bridge_km, unreachable, disconn_km, bridge50_km


def city_features(people, peaks):
    P = np.array(people, float)
    tot = P[:, 2].sum()
    ys = np.round(P[:, 1], 3)
    vals, cnts = np.unique(ys, return_counts=True)
    row = np.sort(P[ys == vals[np.argmax(cnts)], 0])
    dx = np.median(np.diff(row)) if len(row) > 2 else 0.7
    area = max(dx, 0.2) * 0.927
    dense_share = P[P[:, 2] / area > 5000, 2].sum() / tot
    cen = (P[:, :2] * P[:, 2:3]).sum(0) / tot
    d = np.hypot(*(P[:, :2] - cen).T)
    order = np.argsort(d)
    r50 = float(d[order][np.searchsorted(np.cumsum(P[order, 2]), 0.5 * tot)])
    return tot / 1e6, dense_share, r50


def _in8(people):
    P = np.array(people, float)
    tot = P[:, 2].sum()
    cen = (P[:, :2] * P[:, 2:3]).sum(0) / tot
    d = np.hypot(*(P[:, :2] - cen).T)
    return float(P[d <= 8, 2].sum() / tot)


def near_target(people, peaks):
    """People-near target: real networks reach more people in big,
    dense, compact cities; margins err high because missing the test
    scores 150 while overshooting only costs track. A regression on
    28 measured cities (share within 8 km of the centre, dense share,
    population) caps the target where it predicts the real network
    reaches far less than the formula assumes."""
    pop_m, dense_share, r50 = city_features(people, peaks)
    t = (0.58 + 0.18 * dense_share + 0.02 * math.log2(max(pop_m, 0.5) / 4)
         + 0.01 * max(0.0, 11.0 - r50)
         + (0.03 * min(1.0, max(0.0, (pop_m - 2.2) / 1.8)) if len(people) >= 5500 else 0.0)
         # mature-metro insurance: many populated cells at moderate
         # density is where real railways reach furthest (Paris/Munich
         # type); sprawling Warsaw-type cities stay excluded by density
         + (0.02 if len(people) >= 6000 and dense_share >= 0.42 else 0.0))
    pred = 0.230 + 0.629 * _in8(people) + 0.219 * dense_share + 0.0106 * pop_m
    t = min(t, pred + 0.14) + T_NEAR_OFF
    # Ultra-dense compact cities (much of the population above
    # 20,000/km2 in few cells: Barcelona/Hong Kong type) have real
    # networks reaching far more people than size alone suggests.
    P = np.array(people, float)
    ys = np.round(P[:, 1], 3)
    vals, cnts = np.unique(ys, return_counts=True)
    row = np.sort(P[ys == vals[np.argmax(cnts)], 0])
    dx = np.median(np.diff(row)) if len(row) > 2 else 0.7
    area = max(dx, 0.2) * 0.927
    share20k = P[P[:, 2] / area > 20000, 2].sum() / P[:, 2].sum()
    if share20k > 0.20 and len(people) < 4500 and pop_m < 9:
        t = max(t, 0.89 if share20k > 0.50 else 0.84)
        return float(np.clip(t, T_NEAR_FLOOR, 0.92))
    return float(np.clip(t, T_NEAR_FLOOR, T_NEAR_CAP))


def det_target(people):
    """Detour target: real detour falls as the populated-cell count
    rises (meshy mature networks live in many-cell cities); measured
    on 28 cities, target sits 0.23 below the prediction, floored at
    the old fixed 1.39 and capped at 1.45."""
    pred = 2.018 - 0.00007 * len(people)
    t = float(np.clip(pred - 0.23, 1.39, 1.45))
    pop_m, _, _ = city_features(people, [])
    if pop_m >= 14 and len(people) >= 5000:
        t = 1.39  # Seoul-type: huge and meshy, real detour is low
    return t


def bridge_cap(people, peaks):
    """Bridge-share cap: meshy metros (low real cut-off) are big;
    small radial networks strand far more track, so allow more."""
    if BRIDGE_CAP >= 0:
        return BRIDGE_CAP
    pop_m, dense_share, r50 = city_features(people, peaks)
    if pop_m >= 9:
        cap = 0.017
    elif pop_m >= 5:
        cap = 0.030
    elif pop_m >= 4.2:
        cap = 0.028
    else:
        cap = 0.060
    if dense_share < 0.45:  # sprawling cities have radial, bridge-heavy rail
        cap = min(0.13, cap * 2.2)
    # Measured on 28 cities: few populated cells means a young, radial
    # network whose real cut-off share is far above the population
    # rule (Taipei/Buenos Aires type); small-population many-cell
    # cities (Vienna/Rome type) and mid-size cities (Madrid/Toronto/
    # Milan type) likewise strand much more than the base cap allows.
    cells = len(people)
    if cells < 4200:
        cap = max(cap, 0.10)
    elif pop_m < 4.2:
        cap = max(cap, 0.12)
    if 4.8 <= pop_m <= 7.0 and cells < 6200:
        cap = max(cap, 0.09)
    if cells >= 6000 and pop_m >= 3.0:
        # many-cell cities in the final size range are meshy metros
        # (Brussels/Berlin/London type): real cut-off stays low
        cap = min(cap, 0.10)
    return cap


class Solver:
    def __init__(self, people, peaks, seed=None):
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
        self.t_near = near_target(people, peaks)
        self.t_det = T_DET if T_DET > 0 else det_target(people)
        self.cap = bridge_cap(people, peaks)
        # bridge insurance is worth far less where the cap is loose
        # (sprawling radial cities strand much more real track)
        self.cap_pen = (CAP_PEN if CAP_PEN >= 0
                        else float(min(5.0, max(0.5, 0.09 / self.cap))))
        self.peak_p = self._peak_p()
        self.peak_log = np.log(1.0 - self.peak_p)
        order = np.argsort(-self.peak_p)
        self.sources = np.sort(order[:34]).astype(np.int64)
        self.is_source = np.zeros(self.n_peak, bool)
        self.is_source[self.sources] = True
        self.rng = np.random.default_rng(SEED if seed is None else seed)
        self._terminals()
        self._candidates()
        self._init_mst()

    def _peak_p(self):
        """P(peak is counted: a real station within 2 km), from the
        population packed around the peak. Fitted on practice cities."""
        balls = self.tree.query_ball_point(self.K, 2.0)
        pop2 = np.array([self.P[b, 2].sum() if b else 0.0 for b in balls])
        balls5 = self.tree.query_ball_point(self.K, 5.0)
        pop5 = np.array([self.P[b, 2].sum() if b else 0.0 for b in balls5])
        _, nn = self.tree.query(self.K)
        cellpop = self.P[nn, 2]
        cen = (self.P[:, :2] * self.P[:, 2:3]).sum(0) / self.total_pop
        dist_c = np.hypot(*(self.K - cen).T)
        z = (4.007 + 2.316 * np.log(pop2 / self.total_pop * 1000 + 1e-9)
             - 1.350 * np.log(cellpop / self.total_pop * 1e5 + 1e-9)
             - 0.461 * dist_c / 20 - 0.434 * np.log(pop5 / self.total_pop * 100 + 1e-9)
             - 0.377 * math.log(self.total_pop / 1e6))
        return np.clip(1.0 / (1.0 + np.exp(-z)), 0.05, 0.98)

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
        for a in range(self.n_peak):  # every peak pair is a candidate shortcut
            for b in range(a + 1, self.n_peak):
                e = (a, b)
                if e not in have:
                    keep.append(e)
                    have.add(e)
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
        # start from the peak spanning tree only: hubs join where the
        # greedy cover / anneal finds them worth their track
        n = self.n_peak
        D = np.hypot(*(self.K[:, None, :] - self.K[None, :, :]).T)
        mst = minimum_spanning_tree(csr_matrix(D)).tocoo()
        eset = {(int(a), int(b)): i for i, (a, b) in enumerate(self.E)}
        self.sel = np.zeros(len(self.E), bool)
        for a, b in zip(mst.row, mst.col):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            if e in eset:
                self.sel[eset[e]] = True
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
                          self.n_peak, self.K, self.peak_p, self.peak_log,
                          self.sources, self.is_source)

    def _objective(self, length, covered, m):
        det, excess, bridge, unreach, disconn, bridge50 = m
        near = covered / self.total_pop
        return (length
                + PEN_NEAR * max(0.0, self.t_near - near)
                + PEN_DET * max(0.0, det - self.t_det)
                + PEN_DET_EXCESS * excess
                + PEN_BRIDGE * bridge
                + self.cap_pen * max(0.0, bridge50 - self.cap * length)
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
            cand = cand[np.argsort(-(gain[cand] / (self.L[cand] + 0.5)))][:24]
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

    def _incident(self):
        inc = [[] for _ in range(len(self.T))]
        for i, (a, b) in enumerate(self.E):
            inc[int(a)].append(i)
            inc[int(b)].append(i)
        return inc

    def sa(self, iters, t0=6.0, t1=0.02):
        rng = self.rng
        add_cdf, rem_cdf = self._bias_cdfs()
        best_sel, best_obj = self.sel.copy(), self.obj
        for it in range(iters):
            if it and it % 4000 == 0:
                add_cdf, rem_cdf = self._bias_cdfs()
                if DEADLINE[0] is not None and time.time() > DEADLINE[0]:
                    break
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
        self.prune_branches()
        self.bypass()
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
            cand = cand[np.argsort(-(gain[cand] / (self.L[cand] + 0.5)))][:200]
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
            self.prune_branches()
            if not improved:
                break

    def prune_branches(self):
        """Remove whole peak-free subtrees hanging off bridges when the
        objective improves; single-link moves cannot prune a branch
        because the first cut disconnects it (heavy penalty)."""
        for _ in range(6):
            adj = {}
            for i in np.where(self.sel)[0]:
                a, b = int(self.E[i, 0]), int(self.E[i, 1])
                adj.setdefault(a, []).append((b, int(i)))
                adj.setdefault(b, []).append((a, int(i)))
            # bridges via iterative DFS from peak 0
            disc, low, par, par_e, order = {}, {}, {0: -1}, {}, []
            timer = [0]
            stack = [(0, iter(adj.get(0, [])))]
            disc[0] = low[0] = timer[0]; timer[0] += 1
            bridges = []
            while stack:
                u, it = stack[-1]
                advanced = False
                for v, ei in it:
                    if ei == par_e.get(u):
                        continue
                    if v not in disc:
                        disc[v] = low[v] = timer[0]; timer[0] += 1
                        par[v] = u; par_e[v] = ei
                        stack.append((v, iter(adj.get(v, []))))
                        advanced = True
                        break
                    elif disc[v] < disc[u]:
                        low[u] = min(low[u], disc[v])
                if not advanced:
                    stack.pop()
                    order.append(u)
                    p = par.get(u, -1)
                    if p >= 0:
                        low[p] = min(low[p], low[u])
                        if low[u] > disc[p]:
                            bridges.append((p, u, par_e[u]))
            # subtree peak counts + link lists
            sub_peaks = {u: (1 if u < self.n_peak else 0) for u in disc}
            sub_links = {u: [] for u in disc}
            for u in order:
                p = par.get(u, -1)
                if p >= 0:
                    sub_peaks[p] += sub_peaks[u]
                    sub_links[p] += sub_links[u] + [par_e[u]]
            improved = False
            # largest peak-free subtrees first
            cands = [(len(sub_links[u]), u) for _, u, _ in bridges
                     if sub_peaks[u] == 0 and sub_links[u]]
            for _, u in sorted(cands, reverse=True):
                moves = [(i, False) for i in sub_links[u] if self.sel[i]]
                if not moves:
                    continue
                d = self._apply(moves)
                m = self._metrics()
                new = self._objective(self.length, self.covered, m)
                if new < self.obj - 1e-9 and m[3] == 0:
                    self.obj, self.m = new, m
                    self.unreach = m[3]
                    improved = True
                else:
                    self._revert(moves, d)
            if not improved:
                break

    def bypass(self):
        """Replace a-x-b chains with a direct a-b link when it helps."""
        eset = {(int(a), int(b)): i for i, (a, b) in enumerate(self.E)}
        for _ in range(3):
            incident = {}
            for i in np.where(self.sel)[0]:
                for a in self.E[i]:
                    incident.setdefault(int(a), []).append(int(i))
            improved = False
            for x, inc in incident.items():
                if x < self.n_peak or len(inc) != 2:
                    continue
                i1, i2 = inc
                a = int(self.E[i1, 0] + self.E[i1, 1] - x)
                b = int(self.E[i2, 0] + self.E[i2, 1] - x)
                if a == b:
                    continue
                j = eset.get((min(a, b), max(a, b)))
                if j is None or self.sel[j]:
                    continue
                moves = [(i1, False), (i2, False), (j, True)]
                d = self._apply(moves)
                m = self._metrics()
                new = self._objective(self.length, self.covered, m)
                if new < self.obj - 1e-9 and m[3] == 0:
                    self.obj, self.m = new, m
                    self.unreach = m[3]
                    improved = True
                    break
                self._revert(moves, d)
            if not improved:
                break

    def _feasible(self, length, covered, m):
        det, excess, bridge, unreach, disconn, bridge50 = m
        return (unreach == 0 and disconn <= 0.01
                and covered / self.total_pop >= self.t_near - 1e-9
                and det <= self.t_det + 1e-9
                and bridge50 <= self.cap * length + 1e-9)

    def _hard_ok(self, length, covered, m, old_bridge50):
        det, excess, bridge, unreach, disconn, bridge50 = m
        if unreach or disconn > 0.01:
            return False
        if covered / self.total_pop < self.t_near - 1e-9 or det > self.t_det + 1e-9:
            return False
        return bridge50 <= max(self.cap * length, old_bridge50 + 0.5)

    def hard_polish(self):
        """Minimise length subject to near/detour targets holding and
        absolute bridge km not growing: removals and 1-for-1 swaps."""
        if (self.covered / self.total_pop < self.t_near - 1e-9
                or self.m[0] > self.t_det + 1e-9 or self.m[3]):
            return
        for _ in range(5):
            improved = False
            for i in list(np.where(self.sel)[0][np.argsort(-self.L[self.sel])]):
                old_b50 = self.m[5]
                d = self._apply([(int(i), False)])
                m = self._metrics()
                if self._hard_ok(self.length, self.covered, m, old_b50):
                    self.m = m
                    self.unreach = m[3]
                    self.obj = self._objective(self.length, self.covered, m)
                    improved = True
                else:
                    self._revert([(int(i), False)], d)
            if self._hard_swaps():
                improved = True
            if not improved:
                break

    def _hard_swaps(self):
        incident = self._incident()
        improved = False
        for i in list(np.where(self.sel)[0][np.argsort(-self.L[self.sel])]):
            if not self.sel[i]:
                continue
            a, b = int(self.E[i, 0]), int(self.E[i, 1])
            pool = [j for j in incident[a] + incident[b]
                    if j != i and not self.sel[j] and self.L[j] < self.L[i] - 0.05]
            pool.sort(key=lambda j: self.L[j])
            for j in pool[:6]:
                old_b50 = self.m[5]
                moves = [(int(i), False), (int(j), True)]
                d = self._apply(moves)
                m = self._metrics()
                if self._hard_ok(self.length, self.covered, m, old_b50):
                    self.m = m
                    self.unreach = m[3]
                    self.obj = self._objective(self.length, self.covered, m)
                    improved = True
                    break
                self._revert(moves, d)
        return improved

    def repair(self, max_adds=200):
        """If a target is violated, add links with 6x penalties until
        feasible or no addition helps."""
        global PEN_NEAR, PEN_DET, PEN_BRIDGE
        if self._feasible(self.length, self.covered, self.m):
            return
        saved = (PEN_NEAR, PEN_DET, PEN_BRIDGE, self.cap_pen)
        PEN_NEAR, PEN_DET, PEN_BRIDGE = (saved[0] * 6, saved[1] * 6,
                                         saved[2] * 6)
        self.cap_pen = saved[3] * 6
        self.obj = self._objective(self.length, self.covered, self.m)
        try:
            self.greedy_cover(max_adds=max_adds)
        finally:
            PEN_NEAR, PEN_DET, PEN_BRIDGE, self.cap_pen = saved
            self.obj = self._objective(self.length, self.covered, self.m)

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
                for step in (0.4, 0.2, 0.1, 0.05, 0.025):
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
    DEADLINE[0] = time.time() + 560.0  # emergency brake; normally unused
    net, feasible, length, obj = _run_once(people, peaks, SEED)
    DEADLINE[0] = None
    return net


def _run_once(people, peaks, seed):
    s = Solver(people, peaks, seed=seed)
    best = [None]

    def snap():
        if (s.m[3] == 0 and s.covered / s.total_pop >= s.t_near - 0.003
                and s.m[0] <= s.t_det + 0.01):
            if best[0] is None or s.obj < best[0][0]:
                best[0] = (s.obj, s.T.copy(), s.E.copy(), s.sel.copy())
    scale = min(1.0, max(0.5, 4200 / len(s.E))) * SA_MULT
    s.greedy_cover(max_adds=250)
    s.sa(int(60000 * scale))
    s.polish(); s.repair(); s.hard_polish(); snap()
    s.split_long()
    s.relocate(passes=3)
    s.add_gap_hubs()
    s.greedy_cover(max_adds=160)
    s.sa(int(30000 * scale), t0=2.5, t1=0.02)
    s.polish(); s.repair(); s.hard_polish(); snap()
    s.relocate(passes=3)
    s.add_gap_hubs()
    s.greedy_cover(max_adds=100)
    s.sa(int(20000 * scale), t0=1.2, t1=0.02)
    s.polish()
    s.split_long(min_len=2.6)
    s.relocate(passes=2)
    s.polish(); s.repair(); s.hard_polish(); snap()
    for cyc in range(2):
        s.sa(int(14000 * scale), t0=0.8, t1=0.02)
        s.polish(); s.relocate(passes=2)
        s.polish(); s.repair(); s.hard_polish(); snap()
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

    # guarantee every peak is connected (a disconnected counted peak
    # scores 150): Kruskal over components with candidate links
    for _ in range(60):
        adj = [[] for _ in range(len(s.T))]
        for a, b in s.E[s.sel]:
            adj[a].append(b)
            adj[b].append(a)
        comp = {}
        for start in range(s.n_peak):
            if start in comp:
                continue
            stack = [start]
            comp[start] = start
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in comp:
                        comp[v] = start
                        stack.append(v)
        roots = {comp[i] for i in range(s.n_peak)}
        if len(roots) == 1:
            break
        best = None
        for i in np.where(~s.sel)[0]:
            a, b = int(s.E[i, 0]), int(s.E[i, 1])
            ca, cb = comp.get(a), comp.get(b)
            if ca is not None and cb is not None and ca != cb:
                if best is None or s.L[i] < s.L[best]:
                    best = int(i)
        if best is None:
            break
        s._apply([(best, True)])
    s._recount()
    s.repair(); s.hard_polish()
    snap()
    if best[0] is not None and best[0][0] < s.obj - 1.0:
        _, s.T, s.E, s.sel = best[0]
        s._refresh_edges()
        s._recount()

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
    net = {"nodes": nodes, "links": links,
           "peaks": [remap[i] for i in range(s.n_peak)]}
    return net, s._feasible(s.length, s.covered, s.m), s.length, s.obj


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city["people"], city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))
