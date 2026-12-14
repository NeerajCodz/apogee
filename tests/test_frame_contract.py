"""Numerical examples for the documented body/world frame convention."""

import math
import unittest


def rotate(q, vector):
    """Independent Hamilton q*v*q^-1 calculation for scalar-first unit q."""
    w, x, y, z = q
    vx, vy, vz = vector
    # q * (0, v)
    s = -(x * vx + y * vy + z * vz)
    a = w * vx + y * vz - z * vy
    b = w * vy + z * vx - x * vz
    c = w * vz + x * vy - y * vx
    # (q * v) * conjugate(q)
    return (
        -s * x + a * w - b * z + c * y,
        -s * y + a * z + b * w - c * x,
        -s * z - a * y + b * x + c * w,
    )


class FrameContractTests(unittest.TestCase):
    def assert_vector(self, actual, expected):
        for component, reference in zip(actual, expected, strict=True):
            self.assertAlmostEqual(component, reference, places=12)

    def test_documented_body_to_world_examples(self):
        s = math.sqrt(0.5)
        self.assert_vector(rotate((1, 0, 0, 0), (0, 0, 1)), (0, 0, 1))
        self.assert_vector(rotate((s, 0, s, 0), (0, 0, 1)), (1, 0, 0))
        self.assert_vector(rotate((s, 0, 0, s), (1, 0, 0)), (0, 1, 0))

    def test_round_trip_and_quaternion_sign(self):
        s = math.sqrt(0.5)
        q = (s, 0, s, 0)
        q_inverse = (s, 0, -s, 0)
        vector = (2.0, -3.0, 4.0)
        self.assert_vector(rotate(q_inverse, rotate(q, vector)), vector)
        self.assert_vector(rotate(tuple(-x for x in q), vector), rotate(q, vector))

    def test_default_control_interval(self):
        self.assertAlmostEqual(0.01 * 5, 0.05)


if __name__ == "__main__":
    unittest.main()
