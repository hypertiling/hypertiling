import unittest
from hypertiling import HyperbolicTiling, HyperbolicGraph
from hypertiling import TilingKernels, GraphKernels
from hypertiling import pbc_menu
from hypertiling.ion import set_verbosity_level

set_verbosity_level("Warning")

class TestCore(unittest.TestCase):
    def test_num_neighbours(self):
        nlayer = 3
        for p,q in [(7,3), (8,3), (4,5), (4,6), (4,7), (4,8), (5,5), (5,6)]:
            for nl in range(2, nlayer):
                for cen in ["cell", "vertex"]:
                    T = HyperbolicTiling(p, q, nl, kernel=TilingKernels.StaticRotationalSector, center=cen)
                    
                    print(p, q, nl, cen, "RBF")
                    nbrs = T.get_nbrs_list(method="RBF")
                    for n in nbrs:
                        self.assertFalse(len(n) > p)
                        self.assertFalse(len(n) < 1)
                    
                    print(p, q, nl, cen, "RO")
                    nbrs = T.get_nbrs_list(method="RO")
                    for n in nbrs:
                        self.assertFalse(len(n) > p)
                        self.assertFalse(len(n) < 1)

                    print(p, q, nl, cen, "EMO")
                    nbrs = T.get_nbrs_list(method="EMO")
                    for n in nbrs:
                        self.assertFalse(len(n) > p)
                        self.assertFalse(len(n) < 1)

    def test_num_neighbours_pbc(self):
        # periodic boundary conditions: no boundary, so every site has exactly p neighbours,
        # counted with multiplicity where two sites share several edges
        for p, q in [(7, 3), (8, 3), (4, 5), (4, 6), (4, 7), (4, 8), (5, 5), (5, 6)]:
            menu = pbc_menu(p, q, max_sites=100)
            self.assertTrue(len(menu) > 0)

            for item in menu[:3]:
                print(p, q, item.label, "PBC")
                G = HyperbolicGraph(p, q, item.label, kernel=GraphKernels.PBC)
                nbrs = G.get_nbrs_list()
                self.assertEqual(len(nbrs), item.sites)
                for i, n in enumerate(nbrs):
                    self.assertEqual(len(n), p)
                    self.assertEqual(n, G.get_nbrs(i))
                    for j in n:
                        self.assertEqual(n.count(j), nbrs[j].count(i))  # i borders j as often as j borders i




if __name__ == '__main__':
    unittest.main()
