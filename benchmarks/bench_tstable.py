"""Benchmark tstable-lab: 16 tables, fixed seeds.

Run: python3 benchmarks/bench_tstable.py
"""
import random
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tstable_lab.core import (
    adversarial_hill_climb, bipartite_gs, correlated_instance,
    couples_instance, greedy_mutual, gs4_instance, happy_count,
    instability, local_search, local_search_restarts,
    lower_bound_instance, make_rank, max_matching_dp,
    min_weight_matching, miserable_count, mutual_top_graph,
    odd_lower_bound_instance, odd_oracle_min, oracle_counts,
    oracle_min, random_instance, random_matching, rank_sum,
    simulated_annealing, tau3_instance, upper_bound_matching,
)

T0 = time.time()


def head(i, title):
    print(f"\n== Bang {i}: {title} ==")


def mean(xs):
    return st.mean(xs) if xs else float("nan")


# ------------------------------------------------------------------ 1
head(1, "tau(n): chung nhan can duoi chinh xac (Theorem 1.4)")
print("n   N   t_min   #matching   ti le (n-1)-stable   node B&B")
for n, prefs in [(2, gs4_instance()), (3, tau3_instance())]:
    rank = make_rank(prefs)
    out = oracle_counts(rank)
    frac = sum(c for s, c in out["counts"].items() if s < n - 1) \
        / out["total"] if n > 2 else \
        sum(c for s, c in out["counts"].items() if s < 2) / out["total"]
    print(f"{n}   {2*n}   {out['t_min']}       {out['total']:<11} "
          f"{frac:.4f}               -")
for n in range(4, 9):
    rank = make_rank(lower_bound_instance(n, random.Random(n)))
    s, _, nodes = oracle_min(rank)
    if n <= 6:
        out = oracle_counts(rank)
        frac = sum(c for ss, c in out["counts"].items() if ss < n - 1) \
            / out["total"]
        total = out["total"]
    else:
        frac, total = float("nan"), -1
    print(f"{n}   {2*n}   {s+1}       {total:<11} {frac:.4f}               "
          f"{nodes}")

# ------------------------------------------------------------------ 2
head(2, "Instance ngau nhien: phan phoi t_min theo N (Question 1.3)")
rng = random.Random(20261219)
print("N   trials  P(t=1)  P(t=2)  P(t>=3)  node B&B TB/max")
for N, trials in [(4, 400), (6, 400), (8, 400), (10, 300), (12, 300),
                  (14, 200), (16, 150), (18, 100), (20, 60), (24, 16)]:
    c = Counter()
    nodes = []
    for _ in range(trials):
        rank = make_rank(random_instance(N, rng))
        s, _, nd = oracle_min(rank)
        c[s + 1] += 1
        nodes.append(nd)
    print(f"{N:<3} {trials:<7} {c[1]/trials:.3f}   {c[2]/trials:.3f}   "
          f"{sum(v for k, v in c.items() if k >= 3)/trials:.3f}    "
          f"{mean(nodes):.0f}/{max(nodes)}")

# ------------------------------------------------------------------ 3
head(3, "Do kho quyet dinh t=2 (NP-complete, Theorem 1.5): node B&B")
print("N   ngau nhien TB/max      chung nhan can duoi   ti le")
for N, trials in [(10, 100), (12, 100), (14, 60), (16, 40)]:
    nodes = []
    for _ in range(trials):
        rank = make_rank(random_instance(N, rng))
        nodes.append(oracle_min(rank)[2])
    lb_nodes = oracle_min(make_rank(
        lower_bound_instance(N // 2, random.Random(N))))[2] \
        if N >= 8 else 0
    print(f"{N:<3} {mean(nodes):>9.0f}/{max(nodes):<9} {lb_nodes:<21} "
          f"{lb_nodes/mean(nodes):.1f}x")

# ------------------------------------------------------------------ 4
head(4, "Thuat toan can tren mutual-top-(n-1) (Step 1) vs toi uu, N=16")
rows = []
for _ in range(60):
    rank = make_rank(random_instance(16, rng))
    s_opt, best, _ = oracle_min(rank)
    partner, size = upper_bound_matching(rank, rng)
    s_ub, _ = instability(rank, partner)
    rows.append((s_opt, s_ub, size, happy_count(rank, partner),
                 miserable_count(rank, partner),
                 happy_count(rank, best)))
print(f"S toi uu TB {mean([r[0] for r in rows]):.2f} | S can-tren TB "
      f"{mean([r[1] for r in rows]):.2f} max {max(r[1] for r in rows)} "
      f"(bao dam < 8) | |M_H| TB {mean([r[2] for r in rows]):.2f}/8")
print(f"happy: can-tren {mean([r[3] for r in rows]):.1f}/16, toi uu "
      f"{mean([r[5] for r in rows]):.1f}/16 | miserable can-tren "
      f"{mean([r[4] for r in rows]):.2f}")

# ------------------------------------------------------------------ 5
head(5, "Quet k cua do thi mutual-top-k: S cua matching hoan thien")
print("instance        k=n-3   k=n-2   k=n-1(bao dam n-stable)")
for label, mk in [("ngau nhien N=16",
                   lambda: random_instance(16, rng)),
                  ("chung nhan n=8",
                   lambda: lower_bound_instance(8, random.Random(8)))]:
    ss = {5: [], 6: [], 7: []}
    trials = 40 if "ngau" in label else 1
    for _ in range(trials):
        rank = make_rank(mk())
        for k in ss:
            partner, _ = upper_bound_matching(rank, rng, k=k)
            ss[k].append(instability(rank, partner)[0])
    print(f"{label:<16}" + "  ".join(
        f"S TB {mean(ss[k]):.2f} max {max(ss[k])}" for k in (5, 6, 7)))

# ------------------------------------------------------------------ 6
head(6, "Nguong perfect matching trong H_k (N=16, n=8)")
print("k   P(H_k co perfect matching)   |M_H| TB")
for k in range(2, 11):
    ok, sizes = 0, []
    for _ in range(60):
        rank = make_rank(random_instance(16, rng))
        size, _ = max_matching_dp(mutual_top_graph(rank, k))
        sizes.append(size)
        ok += size == 8
    print(f"{k:<3} {ok/60:.3f}                        {mean(sizes):.2f}")

# ------------------------------------------------------------------ 7
head(7, "Heuristic tren instance ngau nhien N=16 (oracle da biet)")
methods = ["can-tren", "greedy", "min-sum", "min-max", "GS-2phia",
           "LS x20", "SA 3000"]
res = {m: [] for m in methods}
opt = []
for _ in range(40):
    rank = make_rank(random_instance(16, rng))
    s_opt, _, _ = oracle_min(rank)
    opt.append(s_opt)
    res["can-tren"].append(
        instability(rank, upper_bound_matching(rank, rng)[0])[0])
    res["greedy"].append(instability(rank, greedy_mutual(rank))[0])
    res["min-sum"].append(
        instability(rank, min_weight_matching(rank, "sum")[0])[0])
    res["min-max"].append(
        instability(rank, min_weight_matching(rank, "max")[0])[0])
    res["GS-2phia"].append(
        instability(rank, bipartite_gs(rank, rng))[0])
    res["LS x20"].append(local_search_restarts(rank, 20, rng)[1])
    res["SA 3000"].append(simulated_annealing(rank, 3000, rng)[1])
print(f"S toi uu TB {mean(opt):.2f}")
print("phuong phap   S TB   S max   ti le dat toi uu")
for m in methods:
    hit = mean([1.0 if res[m][i] == opt[i] else 0.0
                for i in range(len(opt))])
    print(f"{m:<13} {mean(res[m]):.2f}   {max(res[m]):<7} {hit:.2f}")

# ------------------------------------------------------------------ 8
head(8, "Heuristic tren chung nhan can duoi (instance kho nhat)")
print("n   S toi uu   " + "   ".join(methods))
for n in (5, 6, 7):
    rank = make_rank(lower_bound_instance(n, random.Random(n)))
    s_opt, _, _ = oracle_min(rank)
    vals = [
        instability(rank, upper_bound_matching(rank, rng)[0])[0],
        instability(rank, greedy_mutual(rank))[0],
        instability(rank, min_weight_matching(rank, "sum")[0])[0],
        instability(rank, min_weight_matching(rank, "max")[0])[0],
        instability(rank, bipartite_gs(rank, rng))[0],
        local_search_restarts(rank, 20, rng)[1],
        simulated_annealing(rank, 3000, rng)[1],
    ]
    print(f"{n}   {s_opt:<10} " + "   ".join(str(v) for v in vals))

# ------------------------------------------------------------------ 9
head(9, "Local search: restart va so buoc (N=16 ngau nhien / chung nhan)")
for label, mk in [("ngau nhien", lambda: random_instance(16, rng)),
                  ("chung nhan n=8",
                   lambda: lower_bound_instance(8, random.Random(8)))]:
    for restarts in (1, 5, 20, 100):
        ss, steps = [], []
        trials = 25 if label == "ngau nhien" else 5
        for _ in range(trials):
            rank = make_rank(mk())
            _, s, stp = local_search_restarts(rank, restarts, rng)
            ss.append(s)
            steps.append(stp)
        print(f"{label:<15} restart {restarts:<4} S TB {mean(ss):.2f} "
              f"max {max(ss)} buoc TB {mean(steps):.0f}")

# ----------------------------------------------------------------- 10
head(10, "Tuong quan so thich (chat luong chung + nhieu sigma), N=12")
print("sigma   P(t=1)  P(t=2)  P(t>=3)")
for sigma in (0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0):
    c = Counter()
    for _ in range(200):
        rank = make_rank(correlated_instance(12, sigma, rng))
        c[oracle_min(rank)[0] + 1] += 1
    print(f"{sigma:<7} {c[1]/200:.3f}   {c[2]/200:.3f}   "
          f"{sum(v for k, v in c.items() if k >= 3)/200:.3f}")

# ----------------------------------------------------------------- 11
head(11, "Trong cap doi yeu thich lan nhau (mutual favourites), N=12")
print("#cap   P(t=1)  P(t=2)")
for nc in range(0, 7):
    c = Counter()
    for _ in range(200):
        rank = make_rank(couples_instance(12, nc, rng))
        c[oracle_min(rank)[0] + 1] += 1
    print(f"{nc:<6} {c[1]/200:.3f}   {c[2]/200:.3f}")

# ----------------------------------------------------------------- 12
head(12, "Danh doi on dinh vs phuc loi (tong hang), N=12")
rows = []
for _ in range(100):
    rank = make_rank(random_instance(12, rng))
    s_opt, best, _ = oracle_min(rank)
    p_sum, _ = min_weight_matching(rank, "sum")
    p_max, _ = min_weight_matching(rank, "max")
    rows.append((s_opt, rank_sum(rank, best), rank_sum(rank, p_sum),
                 instability(rank, p_sum)[0], rank_sum(rank, p_max),
                 instability(rank, p_max)[0], happy_count(rank, best),
                 miserable_count(rank, best)))
for s in (0, 1):
    sub = [r for r in rows if r[0] == s]
    if not sub:
        continue
    print(f"S toi uu={s} ({len(sub)} instance): tong hang matching "
          f"toi-uu-on-dinh {mean([r[1] for r in sub]):.1f} vs "
          f"egalitarian {mean([r[2] for r in sub]):.1f} "
          f"(S cua egalitarian TB {mean([r[3] for r in sub]):.2f}) vs "
          f"min-max {mean([r[4] for r in sub]):.1f} "
          f"(S TB {mean([r[5] for r in sub]):.2f}); happy "
          f"{mean([r[6] for r in sub]):.1f}/12, miserable "
          f"{mean([r[7] for r in sub]):.2f}")

# ----------------------------------------------------------------- 13
head(13, "Matching ngau nhien: S va so cap chan (blocking pairs)")
print("N   S TB   S max   #cap chan TB   S toi uu TB (instance tuong ung)")
for N in (8, 12, 16, 20):
    ss, nb, so = [], [], []
    for _ in range(100):
        rank = make_rank(random_instance(N, rng))
        s, blocking = instability(rank, random_matching(N, rng))
        ss.append(s)
        nb.append(len(blocking))
        so.append(oracle_min(rank)[0])
    print(f"{N:<3} {mean(ss):.2f}   {max(ss):<7} {mean(nb):.1f}          "
          f"{mean(so):.2f}")

# ----------------------------------------------------------------- 14
head(14, "So agent le: K(m) = floor((m-1)/2) (Remark 2.1)")
print("m   chung nhan t_min   ngau nhien P(t=1)/P(t=2)/P(t>=3)")
for m in (7, 9, 11, 13):
    n = (m + 1) // 2
    rank = make_rank(odd_lower_bound_instance(n, random.Random(n)))
    s_lb, _ = odd_oracle_min(rank)
    c = Counter()
    trials = 60 if m <= 11 else 12
    for _ in range(trials):
        r = make_rank(random_instance(m, rng))
        c[odd_oracle_min(r)[0] + 1] += 1
    print(f"{m:<3} {s_lb+1} (K={m//2})          "
          f"{c[1]/trials:.2f}/{c[2]/trials:.2f}/"
          f"{sum(v for k, v in c.items() if k >= 3)/trials:.2f}")

# ----------------------------------------------------------------- 15
head(15, "Tim instance kho bang hill-climbing doi khang tren preference")
print("N   tu ngau nhien (t_min dat duoc / tau)   tu chung nhan + nhieu")
for N in (6, 8, 10):
    tau = N // 2 if N == 6 else N // 2 - 1
    got = []
    for seed in range(5):
        _, t_min = adversarial_hill_climb(N, random.Random(seed),
                                          iters=300)
        got.append(t_min)
    # start from the witness with 10 random adjacent swaps of noise
    got2 = []
    for seed in range(5):
        r2 = random.Random(100 + seed)
        if N == 6:
            prefs = [list(x) for x in tau3_instance()]
        else:
            prefs = [list(x) for x in
                     lower_bound_instance(N // 2, random.Random(N))]
        for _ in range(10):
            u = r2.randrange(N)
            i = r2.randrange(N - 2)
            prefs[u][i], prefs[u][i + 1] = prefs[u][i + 1], prefs[u][i]
        _, t_min = adversarial_hill_climb(N, r2, iters=300, start=prefs)
        got2.append(t_min)
    print(f"{N:<3} {got} / tau={tau}          {got2}")

# ----------------------------------------------------------------- 16
head(16, "Cau truc cap chan o matching toi uu vs egalitarian, N=12")
for label, pick in [("toi uu on dinh", "opt"), ("egalitarian", "sum"),
                    ("ngau nhien", "rand")]:
    strengths, happy, mis = [], [], []
    for _ in range(100):
        rank = make_rank(random_instance(12, rng))
        if pick == "opt":
            _, partner, _ = oracle_min(rank)
        elif pick == "sum":
            partner, _ = min_weight_matching(rank, "sum")
        else:
            partner = random_matching(12, rng)
        _, blocking = instability(rank, partner)
        strengths.append(len(blocking))
        happy.append(happy_count(rank, partner))
        mis.append(miserable_count(rank, partner))
    print(f"{label:<16} #cap chan TB {mean(strengths):.2f}   happy "
          f"{mean(happy):.1f}/12   miserable {mean(mis):.2f}")

print(f"\nTong thoi gian: {time.time()-T0:.1f} giay")
