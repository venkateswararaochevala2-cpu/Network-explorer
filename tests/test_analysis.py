import unittest
import numpy as np
from api.analyze import analyze, sample_tests, SAMPLE, matmul, solve

class NetworkTests(unittest.TestCase):
    def test_examples(self):
        for case in sample_tests():
            self.assertTrue(case["passed"],case)
    def test_manual_matrix_products(self):
        a=np.array([[1.,2.],[3.,4.]])
        self.assertTrue(np.allclose(matmul(a,a),[[7,10],[15,22]]))
    def test_manual_system(self):
        x,d=solve([[2.,1.],[1.,3.]],[5.,7.])
        self.assertTrue(np.allclose(x,[1.6,1.8]))
        self.assertAlmostEqual(d,5)
    def test_rank_svds(self):
        for rank in range(1,7):
            r=analyze({**SAMPLE,"rank":rank})
            self.assertTrue(all(c["passed"] for c in r["checks"]))
            self.assertLess(r["svd_error"],1e-7)
    def test_community_details(self):
        r=analyze(SAMPLE)
        groups=r["community_details"]
        self.assertEqual([g["members"] for g in groups],[[0,1,2],[3,4,5]])
        self.assertEqual([g["internal_links"] for g in groups],[3,3])
        self.assertEqual([g["density"] for g in groups],[100,100])
        self.assertEqual([g["external_links"] for g in groups],[1,1])
        self.assertEqual(r["bridge_edges"],[[2,3]])
        self.assertEqual(sum(g["internal_links"] for g in groups)+len(r["bridge_edges"]),r["edge_count"])
    def test_community_details_no_links(self):
        r=analyze({"users":["A","B","C"],"edges":[]})
        self.assertEqual(r["bridge_edges"],[])
        self.assertEqual(len(r["community_details"]),3)
        self.assertTrue(all(g["density"] is None and g["internal_links"]==0 and g["member_count"]==1 for g in r["community_details"]))
    def test_community_details_unequal(self):
        r=analyze({"users":["A","B","C","D","E","F"],"edges":[[0,1],[0,2],[1,2],[3,4]]})
        self.assertEqual(sorted(g["member_count"] for g in r["community_details"]),[1,2,3])
        self.assertEqual(sorted(g["internal_links"] for g in r["community_details"]),[0,1,3])
        self.assertEqual(r["bridge_edges"],[])
    def test_invalid_users(self):
        with self.assertRaises(ValueError):analyze({"users":["A","a"],"edges":[]})

if __name__=="__main__":unittest.main()
