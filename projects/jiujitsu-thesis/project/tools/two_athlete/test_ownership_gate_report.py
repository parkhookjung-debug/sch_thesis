import copy
import unittest

from ownership_gate_report import validate_gate_records


def records():
    return [{"source_frame_index": 0, "ownership_gate": {
        "usable_for_kinematics": False, "pair_decision": "abstain",
        "athletes": [{"athlete_id": name, "identity_verified": False,
                      "usable_for_kinematics": False, "decision": "abstain",
                      "reasons": ["appearance_reference_unavailable"]} for name in "AB"]}}]


class GateReportTests(unittest.TestCase):
    def test_valid_counts(self):
        counts, reasons = validate_gate_records(records())
        self.assertEqual(counts, {"A:abstain": 1, "B:abstain": 1})
        self.assertEqual(reasons["B:appearance_reference_unavailable"], 1)

    def test_rejects_fabricated_authorization(self):
        for key in ("identity_verified", "usable_for_kinematics"):
            value = records()
            value[0]["ownership_gate"]["athletes"][0][key] = True
            with self.assertRaises(ValueError): validate_gate_records(value)

    def test_rejects_inconsistent_decision(self):
        value = records()
        value[0]["ownership_gate"]["athletes"][0]["decision"] = "appearance_consistent_unverified"
        with self.assertRaises(ValueError): validate_gate_records(value)

    def test_rejects_empty_and_wrong_ids(self):
        with self.assertRaises(ValueError): validate_gate_records([])
        value = records()
        value[0]["ownership_gate"]["athletes"][0]["athlete_id"] = "B"
        with self.assertRaises(ValueError): validate_gate_records(value)


if __name__ == "__main__":
    unittest.main()
