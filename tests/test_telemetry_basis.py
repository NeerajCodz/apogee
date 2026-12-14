"""Cross-check v1 viewer axes independently of quaternion multiplication."""

import math
import unittest

from apogee.telemetry import world_to_viewer_quaternion, world_to_viewer_vector


def rotate(q, v):
    """Active rotation matrix applied to a vector, scalar-first unit input."""
    w, x, y, z = q
    a, b, c = v
    return (
        (1 - 2 * (y * y + z * z)) * a
        + 2 * (x * y - z * w) * b
        + 2 * (x * z + y * w) * c,
        2 * (x * y + z * w) * a
        + (1 - 2 * (x * x + z * z)) * b
        + 2 * (y * z - x * w) * c,
        2 * (x * z - y * w) * a
        + 2 * (y * z + x * w) * b
        + (1 - 2 * (x * x + y * y)) * c,
    )


class ViewerBasisTests(unittest.TestCase):
    def test_rotating_then_converting_matches_converting_then_rotating(self):
        for axis in [(1, 2, 3, -4), (0, 1, -2, 3), (1, 1, 0, 0)]:
            for sign in (-1, 1):
                q = tuple(sign * n / math.hypot(*axis) for n in axis)
                viewer = world_to_viewer_quaternion(q)
                self.assertAlmostEqual(math.hypot(*viewer), 1.0, places=12)
                for v in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                    with self.subTest(q=q, vector=v):
                        x, y, z = rotate(q, v)
                        actual = rotate(viewer, world_to_viewer_vector(v))
                        for a, b in zip(actual, (x, z, -y), strict=True):
                            self.assertAlmostEqual(a, b, places=12)
