import copy
import json
import math
import unittest
from pathlib import Path

from apogee.telemetry import (
    TelemetryError,
    parse_recording,
    world_to_viewer_quaternion,
    world_to_viewer_vector,
)

FIXTURE = Path(__file__).parent / "fixtures" / "telemetry" / "landing-v1.json"


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.recording = json.loads(FIXTURE.read_text())

    def test_fixture_is_valid_and_not_mutated(self):
        original = copy.deepcopy(self.recording)
        self.assertIs(parse_recording(self.recording), self.recording)
        self.assertEqual(self.recording, original)

    def test_versions(self):
        for version in (0, 2, "1", True, None):
            self.recording["schema_version"] = version
            with self.subTest(version=version), self.assertRaises(TelemetryError):
                parse_recording(self.recording)

    def test_invalid_fields_and_numerics(self):
        mutations = [
            lambda d: d.update(extra=3),
            lambda d: d.update(frame="unknown"),
            lambda d: d.update(units="feet"),
            lambda d: d.update(samples=[]),
            lambda d: d["pad"].update(orientation_wxyz=[0, 0, 0, 0]),
            lambda d: d["pad"].update(position_m=[1, float("nan"), 0]),
            lambda d: d["samples"][0].update(time_s=float("inf")),
            lambda d: d["samples"][1].update(time_s=0),
            lambda d: d["samples"][0].update(action=[2, 0, 0, 0]),
            lambda d: d["samples"][0].update(action=[False, 0, 0, 0]),
            lambda d: d["samples"][0].update(outcome="landed"),
            lambda d: d["samples"][-1].update(outcome="bad"),
        ]
        for mutation in mutations:
            record = copy.deepcopy(self.recording)
            mutation(record)
            with self.subTest(mutation=mutation), self.assertRaises(TelemetryError):
                parse_recording(record)

    def test_axis_conversion(self):
        self.assertEqual(world_to_viewer_vector((0, 0, 1)), (0, 1, 0))
        self.assertEqual(world_to_viewer_vector((0, 1, 0)), (0, 0, -1))
        self.assertEqual(world_to_viewer_vector((1, 0, 0)), (1, 0, 0))

    def test_quaternion_basis_conversion(self):
        h = math.sqrt(0.5)
        identity = world_to_viewer_quaternion((1, 0, 0, 0))
        rot = world_to_viewer_quaternion((h, 0, 0, h))
        for got, expected in zip(identity, (1, 0, 0, 0)):
            self.assertAlmostEqual(got, expected)
        for got, expected in zip(rot, (h, 0, h, 0)):
            self.assertAlmostEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
