# SPDX-License-Identifier: Apache-2.0
"""Array assertions without importing compiler/platform discovery helpers."""

import unittest

import numpy as np


def assert_array_equal(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if expected.ndim == 0:
        expected = np.broadcast_to(expected, actual.shape)
    unittest.TestCase().assertTrue(np.array_equal(actual, expected, equal_nan=True),
                                   f"Arrays differ: {actual!r} != {expected!r}")
