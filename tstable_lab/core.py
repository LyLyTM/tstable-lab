"""t-stable matchings for roommates: oracle, constructions, heuristics.

Simulation of Hegarty, "On t-stable matchings for roommates. Part I:
Existence and algorithmic complexity" (arXiv:2612.27472).

Model: N = 2n agents, each ranks all others (rank 1 = favourite).
A perfect matching M is t-stable if no unmatched pair {u, v} would each
gain at least t ranks by switching to each other, i.e. there is no pair
with min(rho_u(pi(u)) - rho_u(v), rho_v(pi(v)) - rho_v(u)) >= t.
t = 1 is classical stability.  For a matching M define its instability
S(M) = max over unmatched pairs of that min-gain (floored at 0); then M
is t-stable iff S(M) < t, and the smallest feasible t for M is
max(1, S(M) + 1).  tau(n) = smallest t such that every instance on 2n
agents has a t-stable matching; the paper proves tau(2) = 2, tau(3) = 3
and tau(n) = n - 1 for n >= 4 (Theorem 1.4), and that deciding
t-stability is NP-complete for 2 <= t <= n - n^eps (Theorem 1.5).
"""
import math
import random
from itertools import combinations


# ---------------------------------------------------------------- basics

def make_rank(prefs):
    """prefs[u] = list of others, best first.  Returns rank[u][v] in 1..N-1."""
    n = len(prefs)
    rank = [[0] * n for _ in range(n)]
    for u, lst in enumerate(prefs):
        if sorted(lst) != [v for v in range(n) if v != u]:
            raise ValueError("preference list is not a permutation of others")
        for i, v in enumerate(lst):
            rank[u][v] = i + 1
    return rank


def partner_from_pairs(pairs, n):
    partner = [-1] * n
    for u, v in pairs:
        partner[u] = v
        partner[v] = u
    return partner


def pairs_from_partner(partner):
    return [(u, partner[u]) for u in range(len(partner))
            if partner[u] > u]


def instability(rank, partner):
    """S(M) and the list of (u, v, strength) with strength >= 1."""
    n = len(rank)
    r = [rank[u][partner[u]] if partner[u] >= 0 else n for u in range(n)]
    best = 0
    blocking = []
    for u in range(n):
        ru = r[u]
        row_u = rank[u]
        for v in range(u + 1, n):
            if partner[u] == v:
                continue
            g = ru - row_u[v]
            if g <= 0:
                continue
            g2 = r[v] - rank[v][u]
            s = g if g < g2 else g2
            if s > best:
                best = s
            if s >= 1:
                blocking.append((u, v, s))
    return best, blocking


def t_min_of_matching(rank, partner):
    s, _ = instability(rank, partner)
    return max(1, s + 1)


def is_t_stable(rank, partner, t):
    s, _ = instability(rank, partner)
    return s < t


def rank_sum(rank, partner):
    return sum(rank[u][partner[u]] for u in range(len(rank)))


def happy_count(rank, partner):
    """Agents with partner rank <= n-1 (paper, Section 3): they can never
    belong to a blocking pair of strength >= n-1."""
    n = len(rank) // 2
    return sum(1 for u in range(len(rank))
               if partner[u] >= 0 and rank[u][partner[u]] <= n - 1)


def miserable_count(rank, partner):
    """Agents matched with their last choice."""
    n = len(rank)
    return sum(1 for u in range(n)
               if partner[u] >= 0 and rank[u][partner[u]] == n - 1)


# ---------------------------------------------------------------- oracle

def all_matchings(n):
    """Yield partner lists of all perfect matchings of range(n), n even."""
    partner = [-1] * n

    def rec():
        try:
            u = partner.index(-1)
        except ValueError:
            yield list(partner)
            return
        for v in range(u + 1, n):
            if partner[v] == -1:
                partner[u] = v
                partner[v] = u
                yield from rec()
                partner[u] = -1
                partner[v] = -1

    yield from rec()


def n_matchings(n):
    """(n-1)!! for even n."""
    out = 1
    for k in range(n - 1, 0, -2):
        out *= k
    return out


def oracle_counts(rank):
    """Full enumeration: distribution of S over all perfect matchings."""
    n = len(rank)
    counts = {}
    best_s = None
    best = None
    total = 0
    for partner in all_matchings(n):
        s, _ = instability(rank, partner)
        counts[s] = counts.get(s, 0) + 1
        total += 1
        if best_s is None or s < best_s:
            best_s, best = s, partner
    return {"counts": counts, "best_s": best_s,
            "t_min": max(1, best_s + 1), "best": best, "total": total}


def oracle_min(rank, node_cap=None):
    """Branch and bound for the minimum instability.

    Pairs are assigned lowest-free-agent first, partners tried in the
    agent's preference order; a partial assignment is pruned once a
    blocking pair among assigned agents already reaches the incumbent.
    Returns (best_s, best_partner, nodes)."""
    n = len(rank)
    prefs = [sorted((v for v in range(n) if v != u),
                    key=lambda v: rank[u][v]) for u in range(n)]
    partner = [-1] * n
    best = [10 ** 9, None, 0]

    def partial_strength(u_new):
        # blocking strength contributed by pairs involving u_new or its
        # partner against already assigned agents
        s = 0
        for x in (u_new, partner[u_new]):
            rx = rank[x][partner[x]]
            for y in range(n):
                if partner[y] == -1 or y == x or partner[x] == y:
                    continue
                g = min(rx - rank[x][y],
                        rank[y][partner[y]] - rank[y][x])
                if g > s:
                    s = g
        return s

    def rec(cur_s):
        best[2] += 1
        if node_cap is not None and best[2] > node_cap:
            return
        if cur_s >= best[0]:
            return
        try:
            u = partner.index(-1)
        except ValueError:
            best[0] = cur_s
            best[1] = list(partner)
            return
        for v in prefs[u]:
            if partner[v] != -1:
                continue
            partner[u] = v
            partner[v] = u
            s = max(cur_s, partial_strength(u))
            if s < best[0]:
                rec(s)
            partner[u] = -1
            partner[v] = -1
            if best[0] == 0:
                return

    rec(0)
    return best[0], best[1], best[2]


def exists_t_stable(rank, t):
    """Exact decision via branch and bound (the NP-complete problem)."""
    s, partner, nodes = oracle_min(rank)
    return s < t, partner, nodes


# ------------------------------------------------------- instance families

def random_instance(n, rng):
    prefs = []
    for u in range(n):
        lst = [v for v in range(n) if v != u]
        rng.shuffle(lst)
        prefs.append(lst)
    return prefs


def correlated_instance(n, sigma, rng):
    """Common quality q_v ~ N(0,1); u scores v by q_v + sigma * noise.
    sigma -> 0: everyone agrees (stable matching exists, assortative);
    sigma -> inf: uniform random."""
    q = [rng.gauss(0, 1) for _ in range(n)]
    prefs = []
    for u in range(n):
        scored = sorted((v for v in range(n) if v != u),
                        key=lambda v: -(q[v] + sigma * rng.gauss(0, 1)))
        prefs.append(scored)
    return prefs


def couples_instance(n, n_couples, rng):
    """n_couples disjoint mutual-favourite pairs planted in random lists."""
    agents = list(range(n))
    rng.shuffle(agents)
    fav = {}
    for i in range(n_couples):
        a, b = agents[2 * i], agents[2 * i + 1]
        fav[a] = b
        fav[b] = a
    prefs = []
    for u in range(n):
        lst = [v for v in range(n) if v != u and v != fav.get(u)]
        rng.shuffle(lst)
        if u in fav:
            lst = [fav[u]] + lst
        prefs.append(lst)
    return prefs


def gs4_instance():
    """Gale-Shapley 4-agent core (paper Eq. 2.1): no stable matching."""
    return [[1, 2, 3], [2, 0, 3], [0, 1, 3], [0, 1, 2]]


def tau3_instance():
    """Paper Step 3 table: 6 agents, no 2-stable matching (tau(3) = 3).
    Order: a, b, c, d, 0, 1  ->  indices 0..5."""
    a, b, c, d, x, y = range(6)
    return [
        [b, y, c, x, d],
        [c, x, a, y, d],
        [a, y, b, x, d],
        [a, b, c, x, y],
        [y, a, b, c, d],
        [x, b, a, c, d],
    ]


def lower_bound_instance(n, rng=None, shuffle_fill=True):
    """Paper Step 4: 2n agents with no (n-2)-stable matching (n >= 4).

    Core a,b,c,d = 0,1,2,3 with cyclic internal ranks (favourite 1,
    next core rank n, d last).  m = n-2 couples indexed by Z_{2m}:
    x ranks x+m first, then x+1..x+m-1, then x+m+1..x+2m-1, core last.
    No two coupled agents are mutually acceptable except couples."""
    if n < 4:
        raise ValueError("construction needs n >= 4")
    m = n - 2
    N = 2 * n
    coupled = list(range(4, N))          # index 4 + x for x in Z_{2m}
    prefs = [None] * N

    def core_list(fav, second):
        lst = [None] * (N - 1)
        lst[0] = fav
        lst[n - 1] = second              # rank n
        lst[N - 2] = 3                   # d last, rank 2n-1
        fill = list(coupled)
        if shuffle_fill and rng is not None:
            rng.shuffle(fill)
        it = iter(fill)
        return [next(it) if x is None else x for x in lst]

    prefs[0] = core_list(1, 2)           # a: b, ..., c at n, ..., d
    prefs[1] = core_list(2, 0)           # b: c, ..., a at n, ..., d
    prefs[2] = core_list(0, 1)           # c: a, ..., b at n, ..., d
    prefs[3] = [0, 1, 2] + coupled       # d arbitrary
    for x in range(2 * m):
        order = [(x + m) % (2 * m)]
        order += [(x + i) % (2 * m) for i in range(1, m)]
        order += [(x + i) % (2 * m) for i in range(m + 1, 2 * m)]
        prefs[4 + x] = [4 + y for y in order] + [0, 1, 2, 3]
    return prefs


def odd_lower_bound_instance(n, rng=None):
    """Remark 2.1: delete d from the 2n-agent construction (n >= 4) to
    get 2n-1 agents with no (n-2)-stable matching, i.e. K(2n-1) >= n-1
    where an unmatched agent counts as rank 2n-1."""
    prefs = lower_bound_instance(n, rng)
    out = []
    for u, lst in enumerate(prefs):
        if u == 3:
            continue
        out.append([v if v < 3 else v - 1 for v in lst if v != 3])
    return out


def odd_oracle_min(rank):
    """Min instability over matchings of an odd number of agents, one
    left unmatched (unmatched counts as rank N, per Remark 2.1)."""
    n = len(rank)
    best_s, best = None, None
    for lone in range(n):
        rest = [u for u in range(n) if u != lone]
        # enumerate matchings of rest via recursion on indices
        partner = [-1] * n

        def rec(free):
            nonlocal best_s, best
            if not free:
                s, _ = instability(rank, partner)
                if best_s is None or s < best_s:
                    best_s, best = s, list(partner)
                return
            u = free[0]
            for i in range(1, len(free)):
                v = free[i]
                partner[u] = v
                partner[v] = u
                rec(free[1:i] + free[i + 1:])
                partner[u] = -1
                partner[v] = -1

        rec(rest)
    return best_s, best


# ------------------------------------------------------------- algorithms

def max_matching_dp(adj):
    """Maximum matching in a general graph, DP over subsets (N <= 22).
    adj[u] = bitmask of neighbours.  Returns (size, partner partial)."""
    n = len(adj)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def dp(mask):
        if mask == 0:
            return 0
        u = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << u)
        best = dp(rest)                      # leave u unmatched
        cand = adj[u] & rest
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            val = 1 + dp(rest ^ (1 << v))
            if val > best:
                best = val
            cand ^= lsb
        return best

    full = (1 << n) - 1
    partner = [-1] * n
    mask = full
    while mask:
        u = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << u)
        if dp(mask) == dp(rest):
            mask = rest
            continue
        cand = adj[u] & rest
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            if dp(mask) == 1 + dp(rest ^ (1 << v)):
                partner[u] = v
                partner[v] = u
                mask = rest ^ (1 << v)
                break
            cand ^= lsb
    return dp(full), partner


def mutual_top_graph(rank, k):
    """H_k: edge {u,v} iff max(rank_u(v), rank_v(u)) <= k."""
    n = len(rank)
    adj = [0] * n
    for u, v in combinations(range(n), 2):
        if rank[u][v] <= k and rank[v][u] <= k:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    return adj


def upper_bound_matching(rank, rng=None, k=None):
    """Paper Step 1: maximum matching in the mutual top-(n-1) graph,
    completed arbitrarily; the result is always n-stable.  With
    k = n-2 the same recipe is only a heuristic (and must fail on the
    lower-bound construction)."""
    N = len(rank)
    n = N // 2
    if k is None:
        k = n - 1
    size, partner = max_matching_dp(mutual_top_graph(rank, k))
    free = [u for u in range(N) if partner[u] == -1]
    if rng is not None:
        rng.shuffle(free)
    for i in range(0, len(free), 2):
        u, v = free[i], free[i + 1]
        partner[u] = v
        partner[v] = u
    return partner, size


def min_weight_matching(rank, objective="sum"):
    """Exact min-cost perfect matching by subset DP.
    objective: 'sum' (egalitarian), 'max' (minimax rank, then sum),
    'sumsq'.  Returns (partner, cost tuple)."""
    n = len(rank)
    from functools import lru_cache

    def edge_cost(u, v):
        a, b = rank[u][v], rank[v][u]
        if objective == "sum":
            return (a + b,)
        if objective == "sumsq":
            return (a * a + b * b,)
        if objective == "max":
            return (max(a, b), a + b)
        raise ValueError(objective)

    def combine(c1, c2):
        if objective == "max":
            return (max(c1[0], c2[0]), c1[1] + c2[1])
        return (c1[0] + c2[0],)

    zero = (0, 0) if objective == "max" else (0,)

    @lru_cache(maxsize=None)
    def dp(mask):
        if mask == 0:
            return zero
        u = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << u)
        best = None
        cand = rest
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            val = combine(edge_cost(u, v), dp(rest ^ (1 << v)))
            if best is None or val < best:
                best = val
            cand ^= lsb
        return best

    partner = [-1] * n
    mask = (1 << n) - 1
    while mask:
        u = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << u)
        cand = rest
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            if dp(mask) == combine(edge_cost(u, v), dp(rest ^ (1 << v))):
                partner[u] = v
                partner[v] = u
                mask = rest ^ (1 << v)
                break
            cand ^= lsb
    return partner, dp((1 << n) - 1)


def greedy_mutual(rank):
    """Greedy by max(rank_u(v), rank_v(u)) ascending, then complete."""
    n = len(rank)
    edges = sorted(combinations(range(n), 2),
                   key=lambda e: (max(rank[e[0]][e[1]], rank[e[1]][e[0]]),
                                  rank[e[0]][e[1]] + rank[e[1]][e[0]]))
    partner = [-1] * n
    for u, v in edges:
        if partner[u] == -1 and partner[v] == -1:
            partner[u] = v
            partner[v] = u
    free = [u for u in range(n) if partner[u] == -1]
    for i in range(0, len(free), 2):
        u, v = free[i], free[i + 1]
        partner[u] = v
        partner[v] = u
    return partner


def random_matching(n, rng):
    agents = list(range(n))
    rng.shuffle(agents)
    partner = [-1] * n
    for i in range(0, n, 2):
        u, v = agents[i], agents[i + 1]
        partner[u] = v
        partner[v] = u
    return partner


def _objective(rank, partner):
    s, blocking = instability(rank, partner)
    n_strong = sum(1 for _, _, st in blocking if st >= s) if s else 0
    return (s, n_strong, rank_sum(rank, partner))


def local_search(rank, partner, max_steps=10000):
    """Steepest descent over partner swaps (re-pair two couples)."""
    n = len(rank)
    partner = list(partner)
    cur = _objective(rank, partner)
    steps = 0
    while steps < max_steps:
        pairs = pairs_from_partner(partner)
        improved = False
        for (a, b), (c, d) in combinations(pairs, 2):
            for (x1, y1), (x2, y2) in (((a, c), (b, d)), ((a, d), (b, c))):
                cand = list(partner)
                cand[x1] = y1
                cand[y1] = x1
                cand[x2] = y2
                cand[y2] = x2
                obj = _objective(rank, cand)
                if obj < cur:
                    partner, cur = cand, obj
                    improved = True
                    break
            if improved:
                break
        steps += 1
        if not improved:
            break
    return partner, cur[0], steps


def local_search_restarts(rank, restarts, rng, start=None):
    best = None
    total_steps = 0
    for i in range(restarts):
        p0 = start if (i == 0 and start is not None) else \
            random_matching(len(rank), rng)
        partner, s, steps = local_search(rank, p0)
        total_steps += steps
        if best is None or s < best[1]:
            best = (partner, s)
        if best[1] == 0:
            break
    return best[0], best[1], total_steps


def simulated_annealing(rank, iters, rng, t0=1.5, t1=0.02):
    n = len(rank)
    partner = random_matching(n, rng)
    cur = _objective(rank, partner)
    best, best_s = list(partner), cur[0]
    for it in range(iters):
        temp = t0 * (t1 / t0) ** (it / max(1, iters - 1))
        pairs = pairs_from_partner(partner)
        (a, b), (c, d) = rng.sample(pairs, 2)
        (x1, y1), (x2, y2) = rng.choice((((a, c), (b, d)), ((a, d), (b, c))))
        cand = list(partner)
        cand[x1] = y1
        cand[y1] = x1
        cand[x2] = y2
        cand[y2] = x2
        obj = _objective(rank, cand)
        delta = (obj[0] - cur[0]) + 0.01 * (obj[2] - cur[2]) / n
        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            partner, cur = cand, obj
            if cur[0] < best_s:
                best, best_s = list(partner), cur[0]
                if best_s == 0:
                    break
    return best, best_s


def bipartite_gs(rank, rng):
    """Random split into two halves, Gale-Shapley (proposer-optimal),
    scored in the full roommates instance."""
    n = len(rank)
    agents = list(range(n))
    rng.shuffle(agents)
    proposers, receivers = agents[:n // 2], agents[n // 2:]
    recv_set = set(receivers)
    order = {u: sorted((v for v in receivers), key=lambda v: rank[u][v])
             for u in proposers}
    nxt = {u: 0 for u in proposers}
    held = {}          # receiver -> proposer
    free = list(proposers)
    while free:
        u = free.pop()
        v = order[u][nxt[u]]
        nxt[u] += 1
        if v not in held:
            held[v] = u
        elif rank[v][u] < rank[v][held[v]]:
            free.append(held[v])
            held[v] = u
        else:
            free.append(u)
    partner = [-1] * n
    for v, u in held.items():
        partner[u] = v
        partner[v] = u
    assert recv_set == set(held)
    return partner


def adversarial_hill_climb(n, rng, iters=400, start=None):
    """Hill-climb over preference lists (adjacent swaps) to maximise
    the instance's t_min, evaluated exactly.  Returns (prefs, t_min)."""
    prefs = [list(lst) for lst in start] if start else \
        random_instance(n, rng)

    def tmin(p):
        return oracle_min(make_rank(p))[0] + 1

    cur = tmin(prefs)
    for _ in range(iters):
        u = rng.randrange(n)
        i = rng.randrange(n - 2)
        prefs[u][i], prefs[u][i + 1] = prefs[u][i + 1], prefs[u][i]
        val = tmin(prefs)
        if val >= cur:
            cur = val
        else:
            prefs[u][i], prefs[u][i + 1] = prefs[u][i + 1], prefs[u][i]
    return prefs, cur
