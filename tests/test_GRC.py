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

# GRC_util.n2polyN reads its arrays at negative indices for odd q with 3 <= n <= (q - 1)/2 layers, and GRC warns.


@pytest.mark.parametrize("p, q, n", [(3, 7, 3), (5, 11, 3)])
def test_warns_where_the_layers_are_miscounted(p, q, n, capsys):
    """With 3 layers and q <= 11 the tiling happens to come out right.  Most other cases read uninitialised memory
    (np.empty), so that what goes wrong varies from run to run, and they are left out here."""
    HyperbolicGraph(p, q, n, kernel=GraphKernels.GRC)
    assert (f"[hypertiling] Warning: GRC miscounts the cells per layer of a {{{p},{q}}} tiling with {n} layers"
            in capsys.readouterr().out)


def test_warns_before_failing(capsys):
    with pytest.raises(IndexError):  # n2polyN reads lengths[-4] of an array of 3
        HyperbolicGraph(13, 13, 3, kernel=GraphKernels.GRC)
    assert "GRC miscounts the cells per layer of a {13,13} tiling with 3 layers" in capsys.readouterr().out


@pytest.mark.parametrize("p, q, n", [(3, 7, 4), (3, 9, 2), (3, 9, 5), (8, 8, 3), (4, 12, 3), (7, 3, 4)])
def test_no_warning_where_the_layers_are_counted_right(p, q, n, capsys):
    HyperbolicGraph(p, q, n, kernel=GraphKernels.GRC)
    assert "miscounts" not in capsys.readouterr().out
