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
    def test_invalid_users(self):
        with self.assertRaises(ValueError):analyze({"users":["A","a"],"edges":[]})

if __name__=="__main__":unittest.main()
