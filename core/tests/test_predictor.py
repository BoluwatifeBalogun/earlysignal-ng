import numpy as np
from django.test import SimpleTestCase

from core.services import predictor


class PredictorTests(SimpleTestCase):
    def test_model_is_available(self):
        self.assertTrue(predictor.model_ready())

    def test_result_shape_and_ranges(self):
        r = predictor.predict(55, 70, 60)
        self.assertGreaterEqual(r["probability"], 0)
        self.assertLessEqual(r["probability"], 1)
        self.assertIn(r["risk"], {"Low", "Medium", "High"})
        self.assertIn(r["outcome"], {predictor.OUTCOME_PASS, predictor.OUTCOME_UNDER})
        self.assertEqual([f["feature"] for f in r["factors"]],
                         ["ca_score", "attendance_rate", "previous_result"])
        self.assertTrue(r["advice"])

    def test_contributions_and_baseline_sum_to_the_probability(self):
        for x in [(20, 40, 30), (55, 70, 60), (85, 95, 90), (40, 90, 35), (75, 30, 80)]:
            r = predictor.predict(*x)
            total = r["baseline"] + sum(f["contribution"] for f in r["factors"])
            self.assertAlmostEqual(total, r["probability"], places=2, msg=str(x))

    def test_weak_and_strong_students_land_in_opposite_bands(self):
        weak = predictor.predict(15, 35, 25)
        strong = predictor.predict(88, 96, 90)
        self.assertEqual(weak["risk"], "High")
        self.assertEqual(weak["outcome"], predictor.OUTCOME_UNDER)
        self.assertEqual(strong["risk"], "Low")
        self.assertEqual(strong["outcome"], predictor.OUTCOME_PASS)

    def test_risk_falls_as_each_indicator_improves(self):
        low = np.array([[20, 60, 55], [55, 25, 55], [55, 60, 15]], dtype=float)
        high = np.array([[90, 60, 55], [55, 98, 55], [55, 60, 95]], dtype=float)
        for a, b in zip(predictor.predict_many(low), predictor.predict_many(high)):
            self.assertGreater(a["probability"], b["probability"])

    def test_bands_line_up_with_the_decision(self):
        from ml.pipeline import band_for
        self.assertEqual(band_for(0.29, 0.30), "Low")       # below the intervention threshold
        self.assertEqual(band_for(0.30, 0.30), "Medium")    # flagged, chance under 50%
        self.assertEqual(band_for(0.499, 0.30), "Medium")
        self.assertEqual(band_for(0.50, 0.30), "High")      # chance of 50% or more
        for kind in ("semester", "course"):
            edge = predictor.band_thresholds(kind)["flag_from"] / 100
            for x in [(20, 40, 30), (45, 70, 45), (50, 74, 50), (85, 95, 90)]:
                r = predictor.predict(*x, kind=kind)
                flagged = r["outcome"] == predictor.OUTCOME_UNDER
                self.assertEqual(flagged, r["risk"] != "Low", msg=str(x))
                self.assertEqual(flagged, r["probability"] >= edge - 1e-6, msg=str(x))
                self.assertEqual(r["risk"] == "High", r["probability"] >= 0.5, msg=str(x))

    def test_single_and_bulk_predictions_agree(self):
        rows = [(20, 40, 30), (52, 74, 55), (85, 95, 90)]
        for kind in ("semester", "course"):
            for row, bulk in zip(rows, predictor.predict_many(rows, kind=kind)):
                single = predictor.predict(*row, kind=kind)
                self.assertEqual((single["probability"], single["risk"], single["outcome"]),
                                 (bulk["probability"], bulk["risk"], bulk["outcome"]))

    def test_each_task_has_its_own_model(self):
        sem, course = predictor.load_bundle("semester"), predictor.load_bundle("course")
        self.assertEqual((sem["kind"], course["kind"]), ("semester", "course"))
        a = predictor.predict(45, 70, 45, kind="semester")
        b = predictor.predict(45, 70, 45, kind="course")
        self.assertNotEqual(a["probability"], b["probability"])
        self.assertNotEqual(a["model_version"], b["model_version"])

    def test_percent_is_shown_to_one_decimal_place(self):
        self.assertEqual(predictor.display_percent(0.0023), 0.2)
        self.assertEqual(predictor.display_percent(0.0061), 0.6)
        self.assertEqual(predictor.display_percent(0.0128), 1.3)
        self.assertEqual(predictor.display_percent(0.1244), 12.4)
        self.assertEqual(predictor.display_percent(0.0), 0.1)     # never shown as certain
        self.assertEqual(predictor.display_percent(1.0), 99.9)

    def test_risk_never_rises_when_an_indicator_improves(self):
        grid = np.arange(0, 101, 5)
        for kind in ("semester", "course"):
            rows = [(a, b, c) for a in grid for b in grid for c in grid]
            p = np.array([r["probability"] for r in predictor.predict_many(rows, kind=kind)])
            cube = p.reshape(len(grid), len(grid), len(grid))
            for axis in range(3):
                self.assertLessEqual(np.diff(cube, axis=axis).max(), 1e-6, msg=f"{kind} axis {axis}")

    def test_attendance_warning_is_separate_from_the_prediction(self):
        r = predictor.predict(82, 70, 85)   # strong student, attendance under 75%
        self.assertEqual(r["risk"], "Low")
        self.assertIn("separate from the academic prediction", r["attendance_warning"])
        self.assertEqual(predictor.predict(82, 75, 85)["attendance_warning"], "")

    def test_the_chance_shown_matches_what_happened_in_testing(self):
        for kind in ("semester", "course"):
            metrics = predictor.load_metrics(kind)
            for row in metrics["calibration"]["reliability"]:
                if row["n"] >= 50:
                    self.assertLess(abs(row["predicted"] - row["observed"]), 0.10, msg=row["range"])

    def test_figures_outside_the_training_range_carry_a_caution(self):
        self.assertTrue(predictor.predict(70, 2, 70)["cautions"])
        self.assertFalse(predictor.predict(60, 80, 60)["cautions"])

    def test_bad_inputs_are_rejected(self):
        for bad in [("x", 50, 50), (50, None, 50), (50, 50, 101), (-1, 50, 50), ("nan", 50, 50)]:
            with self.assertRaises(ValueError):
                predictor.predict(*bad)

    def test_single_prediction_is_fast(self):
        import time
        predictor.predict(50, 50, 50)  # warm the cache
        start = time.perf_counter()
        predictor.predict(61, 72, 48)
        self.assertLess(time.perf_counter() - start, 1.0)
