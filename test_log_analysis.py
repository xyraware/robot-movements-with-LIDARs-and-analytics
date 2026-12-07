import unittest

import numpy as np
from log_analysis import estimate_speed


class SpeedTests(unittest.TestCase):
    def test_constant_speed(self):
        np.testing.assert_allclose(
            estimate_speed([0, 1, 2], [0, 3, 6], [0, 4, 8]), [5, 5, 5])

    def test_stationary(self):
        np.testing.assert_allclose(
            estimate_speed([0, 1, 2], [2, 2, 2], [3, 3, 3]), [0, 0, 0])

    def test_nonuniform_sampling(self):
        np.testing.assert_allclose(
            estimate_speed([0, 1, 3], [0, 2, 6], [0, 0, 0]), [2, 2, 2])

    def test_invalid_times(self):
        for times in ([0], [0, 0], [1, 0]):
            with self.subTest(times=times):
                self.assertIsNone(estimate_speed(times, times, times))

    def test_invalid_coordinates(self):
        for x in ([0], [[0, 1]], [0, float("nan")]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                estimate_speed([0, 1], x, [0, 1])
