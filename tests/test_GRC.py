import unittest

import pytest
from hypertiling.core import HyperbolicTiling, TilingKernels, HyperbolicGraph, GraphKernels

pqs = [
    (3, 7, 15),
    (3, 8, 16),
    (3, 12, 15),
    (4, 5, 10),
    (5, 4, 9),
    (6, 4, 8),
    (7, 3, 9),
    (7, 4, 7),
    (7, 5, 6),
    (14, 3, 5)
]

lengths = [4417, 19939, 39325, 7285, 7981, 23857, 11173, 23353, 9311, 15261]


class TestOperators(unittest.TestCase):

    def test_initSectorTrue(self):
        # test for sectors
        for (p, q, n), length in zip(pqs, lengths):
            t = HyperbolicTiling(p, q, n, kernel=TilingKernels.GRC, nbrs=True, sector=True)
            g = HyperbolicGraph(p, q, n, kernel=GraphKernels.GRC, tiling=False, sector=True)

            # test basic properties
            self.assertEqual(length, len(t))

            # special methods
            self.assertEqual(t[0][0], 0.0)
            self.assertEqual(len(g[0]), p)
            for verts in t:
                self.assertEqual(verts[0], 0.0)
                break

            # normal methods
            p1 = p + 1
            self.assertEqual(p1, len(t.get_vertices(0)))
            self.assertEqual(p1, len(t.get_vertices(len(t) - 1)))

            self.assertEqual(p, len(t.get_nbrs(0)))
            self.assertEqual(p, len(t.get_nbrs(len(t.coords) + 1)))

            self.assertEqual(0, t.get_reflection_level(0))
            self.assertEqual(n - 1, t.get_reflection_level(len(t.coords) - 1))
            self.assertEqual(1, t.get_reflection_level(len(t.coords)))

            nbrs_list = t.get_nbrs_list()
            self.assertEqual(len(t), len(nbrs_list))
            self.assertEqual(p, len(nbrs_list[0]))
            self.assertEqual(p, len(nbrs_list[len(t.coords)]))

            # check integrity of tesselation
            t.check_integrity()

    def test_initSectorFalse(self):

        # test for sectors
        for (p, q, n), length in zip(pqs, lengths):
            t = HyperbolicTiling(p, q, n, kernel=TilingKernels.GRC, nbrs=True, sector=False)

            # test basic properties
            self.assertEqual(length, len(t))
            self.assertEqual(length, len(t.coords))

            # special methods
            self.assertEqual(t[0][0], 0.0)
            for verts in t:
                self.assertEqual(verts[0], 0.0)
                break

            # normal methods
            p1 = p + 1
            self.assertEqual(p1, len(t.get_vertices(0)))
            self.assertEqual(p1, len(t.get_vertices(len(t) - 1)))

            self.assertEqual(p, len(t.get_nbrs(0)))

            self.assertEqual(0, t.get_reflection_level(0))
            self.assertEqual(n - 1, t.get_reflection_level(len(t.coords) - 1))

            nbrs_list = t.get_nbrs_list()
            self.assertEqual(len(t), len(nbrs_list))
            self.assertEqual(p, len(nbrs_list[0]))

            # check integrity of tesselation
            t.check_integrity()

    def test_raise(self):
        # test for missing neighbors
        t = HyperbolicTiling(3, 7, 5, kernel=TilingKernels.GRC, sector=True, nbrs=False)
        with self.assertRaises(AttributeError):
            t.get_nbrs(0)

        with self.assertRaises(AttributeError):
            t.get_nbrs_list()

        with self.assertRaises(AttributeError):
            t.check_integrity()

        # test for missing coordinates
        t = HyperbolicGraph(3, 7, 5, kernel=GraphKernels.GRC, sector=True)
        with self.assertRaises(AttributeError):
            for i in t:
                pass

        with self.assertRaises(AttributeError):
            t.get_vertices(0)


if __name__ == '__main__':
    unittest.main()

# GRC_util.n2polyN used to read its arrays at negative indices for odd q with 3 <= n <= (q - 1)/2 layers, which gave
# wrong layer sizes, an IndexError, or (with numba) reads of uninitialised memory.  The cases below cover that range.

odd_q_small_n = [(3, 7, 3), (5, 11, 3), (13, 13, 3), (3, 13, 4), (4, 15, 5), (3, 15, 6), (5, 9, 4)]


@pytest.mark.parametrize("p, q, n", odd_q_small_n + [(3, 7, 4), (3, 9, 5), (8, 8, 3), (4, 12, 3), (7, 3, 4)])
def test_layer_sizes_match_the_gr_estimate(p, q, n):
    from hypertiling.kernel.GRC_util import n2polyN
    from hypertiling.kernel.GR_util import get_reflection_n_estimation
    assert list(n2polyN(p, q, n)) == list(get_reflection_n_estimation(p, q, n))


@pytest.mark.parametrize("p, q, n", odd_q_small_n)
def test_graph_with_few_layers_for_odd_q(p, q, n):
    g = HyperbolicGraph(p, q, n, kernel=GraphKernels.GRC)
    assert len(g) == len(HyperbolicGraph(p, q, n, kernel=GraphKernels.GenerativeReflectionGraph))
    nbrs = g.get_nbrs_list()
    outer = max(g.get_reflection_level(i) for i in range(len(g)))
    for i in range(len(g)):
        assert all(i in nbrs[j] for j in nbrs[i])
        if g.get_reflection_level(i) < outer:
            assert len(set(nbrs[i])) == p and i not in nbrs[i]
