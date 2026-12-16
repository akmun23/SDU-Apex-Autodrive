from unittest.mock import patch
import unittest

import casadi as ca
import numpy as np

from optimizer_literal_kernel import LiteralPrefixKernel


class LiteralWorkerParity(unittest.TestCase):
    def setUp(self):
        x=ca.MX.sym('x',24)
        self.native=ca.Function('test_literal_prefix',[x],
            [x[:21]+x[23]*(x[:21]+x[21])+x[22]])
        self.ticks=(15,1,2,250,10,15)
        self.z=np.arange(138,dtype=float).reshape(len(self.ticks),23)/600.+.1

        self.z[:, 3] = 2.
        self.z[:, 10] = .01

    def kernel(self,workers):
        with patch.object(ca, "external", return_value=self.native):
            return LiteralPrefixKernel("test-only", self.ticks, workers=workers)

    def test_exact_value_and_jacobian_order(self):
        serial=self.kernel(1); parallel=self.kernel(4)
        y1=serial.run(self.z); y4=parallel.run(self.z)
        np.testing.assert_array_equal(y1,y4)
        np.testing.assert_array_equal(serial.tangent(self.z,y1),parallel.tangent(self.z,y4))
        with self.assertRaises(ValueError):
            parallel.tangent(self.z,y1)

    def test_invalid_worker_count(self):
        for v in (0,17,True,2.0):
            with self.assertRaises(ValueError):
                self.kernel(v)
