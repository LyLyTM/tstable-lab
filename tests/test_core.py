import random
import unittest

from tstable_lab.core import (
    adversarial_hill_climb, all_matchings, bipartite_gs,
    correlated_instance, couples_instance, exists_t_stable,
    greedy_mutual, gs4_instance, happy_count, instability, is_t_stable,
    local_search, local_search_restarts, lower_bound_instance,
    make_rank, max_matching_dp, min_weight_matching, miserable_count,
    mutual_top_graph, n_matchings, odd_lower_bound_instance,
    odd_oracle_min, oracle_counts, oracle_min, random_instance,
    random_matching, rank_sum, simulated_annealing, t_min_of_matching,
    tau3_instance, upper_bound_matching,
)


class TestBasics(unittest.TestCase):
    def test_rank_validation(self):
        with self.assertRaises(ValueError):
            make_rank([[1, 1], [0, 2], [0, 1]])

    def test_n_matchings(self):
        self.assertEqual([n_matchings(n) for n in (2, 4, 6, 8, 10)],
                         [1, 3, 15, 105, 945])
        self.assertEqual(len(list(all_matchings(8))), 105)

    def test_instability_definition(self):
        # mutual favourites everywhere: stable, S = 0
        prefs = [[1, 3, 2], [0, 2, 3], [3, 1, 0], [2, 0, 1]]
        rank = make_rank(prefs)
        partner = [1, 0, 3, 2]
        s, blocking = instability(rank, partner)
        self.assertEqual((s, blocking), (0, []))
        self.assertTrue(is_t_stable(rank, partner, 1))
        self.assertEqual(t_min_of_matching(rank, partner), 1)

    def test_gs4_no_stable(self):
        rank = make_rank(gs4_instance())
        out = oracle_counts(rank)
        self.assertEqual(out["t_min"], 2)          # tau(2) = 2
        self.assertEqual(out["counts"], {1: 3})    # every matching S = 1

    def test_tau3_no_2stable(self):
        rank = make_rank(tau3_instance())
        out = oracle_counts(rank)
        self.assertEqual(out["t_min"], 3)          # tau(3) = 3
        self.assertNotIn(0, out["counts"])
        self.assertNotIn(1, out["counts"])


class TestConstructions(unittest.TestCase):
    def test_lower_bound_tight(self):
        # Theorem 1.4 lower half: no (n-2)-stable, but (n-1)-stable
        # exists on the construction, for n = 4..7 exactly.
        for n in range(4, 8):
            for seed in (n, 100 + n):
                rank = make_rank(lower_bound_instance(
                    n, random.Random(seed)))
                s, _, _ = oracle_min(rank)
                self.assertEqual(s + 1, n - 1, (n, seed))

    def test_lower_bound_structure(self):
        n, m = 6, 4
        prefs = lower_bound_instance(n, random.Random(0),
                                     shuffle_fill=False)
        rank = make_rank(prefs)
        # core cyclic ranks: favourite 1, next core rank n, d last
        self.assertEqual((rank[0][1], rank[0][2], rank[0][3]),
                         (1, n, 2 * n - 1))
        self.assertEqual((rank[1][2], rank[1][0], rank[1][3]),
                         (1, n, 2 * n - 1))
        self.assertEqual((rank[2][0], rank[2][1], rank[2][3]),
                         (1, n, 2 * n - 1))
        # couples are mutual favourites; no other mutually acceptable
        # pair among coupled agents (acceptable = rank <= m)
        for x in range(2 * m):
            u = 4 + x
            self.assertEqual(prefs[u][0], 4 + (x + m) % (2 * m))
            for y in range(2 * m):
                if y == x or y == (x + m) % (2 * m):
                    continue
                v = 4 + y
                self.assertFalse(rank[u][v] <= m and rank[v][u] <= m)

    def test_odd_construction(self):
        # Remark 2.1: K(2n-1) >= n-1 for n >= 4 (exact, small sizes)
        for n in (4, 5, 6):
            rank = make_rank(odd_lower_bound_instance(
                n, random.Random(n)))
            s, _ = odd_oracle_min(rank)
            self.assertEqual(s + 1, n - 1, n)

    def test_upper_bound_always_n_stable(self):
        rng = random.Random(7)
        for N in (6, 8, 10, 12, 16):
            for _ in range(30):
                rank = make_rank(random_instance(N, rng))
                partner, _ = upper_bound_matching(rank, rng)
                s, _ = instability(rank, partner)
                self.assertLess(s, N // 2)   # n-stable, paper Step 1

    def test_upper_bound_k_minus_1_fails_on_construction(self):
        # top-(n-2) recipe cannot beat tau(n) = n-1 on the witness
        for n in (4, 5, 6):
            rank = make_rank(lower_bound_instance(n, random.Random(n)))
            partner, _ = upper_bound_matching(rank, random.Random(1),
                                              k=n - 2)
            s, _ = instability(rank, partner)
            self.assertGreaterEqual(s, n - 2)


class TestOracle(unittest.TestCase):
    def test_bb_matches_brute(self):
        rng = random.Random(11)
        for N in (6, 8, 10):
            for _ in range(25):
                rank = make_rank(random_instance(N, rng))
                self.assertEqual(oracle_min(rank)[0],
                                 oracle_counts(rank)["best_s"])

    def test_exists_t_stable(self):
        rank = make_rank(gs4_instance())
        self.assertFalse(exists_t_stable(rank, 1)[0])
        self.assertTrue(exists_t_stable(rank, 2)[0])

    def test_max_matching_dp(self):
        # path 0-1-2-3 plus chord 0-3: perfect matching exists
        adj = [0b1010, 0b0101, 0b1010, 0b0101]
        size, partner = max_matching_dp(adj)
        self.assertEqual(size, 2)
        # star: size 1
        adj = [0b1110, 0b0001, 0b0001, 0b0001]
        self.assertEqual(max_matching_dp(adj)[0], 1)

    def test_mutual_top_graph(self):
        rank = make_rank(gs4_instance())
        adj = mutual_top_graph(rank, 1)
        # 0's favourite 1 ranks 0 second; nobody is mutual top-1
        self.assertEqual(adj, [0, 0, 0, 0])


class TestHeuristics(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(13)

    def test_min_weight_objectives(self):
        for _ in range(10):
            rank = make_rank(random_instance(10, self.rng))
            p_sum, c_sum = min_weight_matching(rank, "sum")
            p_max, c_max = min_weight_matching(rank, "max")
            self.assertEqual(rank_sum(rank, p_sum), c_sum[0])
            worst = max(rank[u][p_max[u]] for u in range(10))
            self.assertEqual(worst, c_max[0])
            self.assertLessEqual(rank_sum(rank, p_sum),
                                 rank_sum(rank, p_max))

    def test_local_search_never_worsens(self):
        for _ in range(10):
            rank = make_rank(random_instance(12, self.rng))
            p0 = random_matching(12, self.rng)
            s0, _ = instability(rank, p0)
            _, s1, _ = local_search(rank, p0)
            self.assertLessEqual(s1, s0)

    def test_heuristics_valid_matchings(self):
        rank = make_rank(random_instance(12, self.rng))
        cands = [greedy_mutual(rank), bipartite_gs(rank, self.rng),
                 local_search_restarts(rank, 5, self.rng)[0],
                 simulated_annealing(rank, 500, self.rng)[0]]
        for partner in cands:
            self.assertTrue(all(partner[partner[u]] == u
                                for u in range(12)))

    def test_happy_miserable(self):
        rank = make_rank(gs4_instance())
        partner = [1, 0, 3, 2]     # n = 2, happy = partner rank <= 1
        self.assertEqual(happy_count(rank, partner), 1)   # only agent 0
        # ranks: 0->1 is rank1, 1->0 rank2, 2->3 rank3=last, 3->2 rank3=last
        self.assertEqual(miserable_count(rank, partner), 2)


class TestFamilies(unittest.TestCase):
    def test_correlated_sigma_zero_stable(self):
        rng = random.Random(17)
        for _ in range(10):
            rank = make_rank(correlated_instance(10, 0.0, rng))
            self.assertEqual(oracle_min(rank)[0], 0)

    def test_couples_mutual_favourites(self):
        rng = random.Random(19)
        prefs = couples_instance(10, 3, rng)
        fav_pairs = [(u, prefs[u][0]) for u in range(10)
                     if prefs[prefs[u][0]][0] == u and u < prefs[u][0]]
        self.assertEqual(len(fav_pairs), 3)

    def test_adversarial_improves(self):
        prefs, t_min = adversarial_hill_climb(6, random.Random(23),
                                              iters=200)
        self.assertGreaterEqual(t_min, 2)
        self.assertEqual(oracle_min(make_rank(prefs))[0] + 1, t_min)


if __name__ == "__main__":
    unittest.main()
