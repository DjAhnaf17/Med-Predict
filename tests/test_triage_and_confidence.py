"""Unit tests for emergency red-flag rules and confidence/follow-up helpers."""

import unittest

from backend.ml.confidence import assess_prediction_confidence
from backend.ml.evaluate_model import DEFAULT_CSV, audit_csv
from backend.ml.reranker import get_distinguishing_symptoms, rerank_with_symptom_overlap
from backend.tools.red_flag_checker import check_red_flags


class TriageAndConfidenceTests(unittest.TestCase):
    def test_red_flag_single_stroke_and_bleeding(self):
        flag, reason = check_red_flags(["slurred speech"])
        self.assertTrue(flag)
        self.assertIn("stroke", reason.lower())

        flag, reason = check_red_flags(["mild fever"], notes="patient is coughing blood")
        self.assertTrue(flag)
        self.assertIn("blood", reason.lower())

    def test_red_flag_combo_meningitis_and_cardiac(self):
        flag, reason = check_red_flags(["high fever", "stiff neck"])
        self.assertTrue(flag)
        self.assertIn("urgent", reason.lower())

        flag, reason = check_red_flags(["chest pain", "sweating"])
        self.assertTrue(flag)
        self.assertIsNotNone(reason)

    def test_non_emergency_symptoms_pass(self):
        flag, reason = check_red_flags(["runny nose", "sneezing"])
        self.assertFalse(flag)
        self.assertIsNone(reason)

    def test_low_confidence_with_few_symptoms(self):
        tier, note, qs = assess_prediction_confidence(
            [
                {"disease": "Dengue", "probability": 0.45},
                {"disease": "Malaria", "probability": 0.40},
            ],
            ["high fever"],
        )
        self.assertEqual(tier, "low")
        self.assertIn("Only 1 symptom", note)
        self.assertTrue(len(qs) >= 1)
        self.assertTrue(any("behind the eyes" in q or "chills" in q for q in qs))

    def test_high_confidence_clear_margin(self):
        tier, _, _ = assess_prediction_confidence(
            [
                {"disease": "Fungal infection", "probability": 0.88},
                {"disease": "Allergy", "probability": 0.05},
            ],
            ["itching", "skin rash", "nodal skin eruptions", "dischromic patches"],
        )
        self.assertEqual(tier, "high")

    def test_audit_csv_reports_duplication(self):
        if not DEFAULT_CSV.exists():
            self.skipTest("dataset.csv not present")
        stats = audit_csv(DEFAULT_CSV)
        self.assertEqual(stats["diseases"], 41)
        self.assertEqual(stats["raw_rows"], 4920)
        self.assertLess(stats["unique_patterns"], stats["raw_rows"])

    def test_reranker_fixes_sparse_dengue_and_malaria_queries(self):
        if not DEFAULT_CSV.exists():
            self.skipTest("dataset.csv not present")
        # Even when raw XGBoost favors unrelated low-symptom classes:
        skewed_ml = [
            {"disease": "Hepatitis D", "probability": 0.065},
            {"disease": "Paralysis (brain hemorrhage)", "probability": 0.035},
            {"disease": "Hepatitis E", "probability": 0.032},
        ]
        dengue_res = rerank_with_symptom_overlap(
            skewed_ml, ["high fever", "headache", "joint pain"], top_k=3
        )
        self.assertEqual(dengue_res[0]["disease"], "Dengue")

        malaria_res = rerank_with_symptom_overlap(
            skewed_ml, ["high fever", "chills", "sweating"], top_k=3
        )
        self.assertEqual(malaria_res[0]["disease"], "Malaria")

        uti_res = rerank_with_symptom_overlap(
            skewed_ml, ["burning micturition", "bladder discomfort"], top_k=3
        )
        self.assertEqual(uti_res[0]["disease"], "Urinary tract infection")

    def test_follow_up_questions_populate_for_unlisted_diseases(self):
        if not DEFAULT_CSV.exists():
            self.skipTest("dataset.csv not present")
        fallback_syms = get_distinguishing_symptoms("Hepatitis D", exclude={"fatigue"})
        self.assertTrue(len(fallback_syms) >= 2)
        _, _, qs = assess_prediction_confidence(
            [
                {"disease": "Hepatitis D", "probability": 0.25},
                {"disease": "Paralysis (brain hemorrhage)", "probability": 0.20},
            ],
            ["high fever", "headache", "joint pain"],
        )
        self.assertEqual(len(qs), 3)


if __name__ == "__main__":
    unittest.main()
