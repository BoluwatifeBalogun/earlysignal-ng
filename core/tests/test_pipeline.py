import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from ml import pipeline
from ml.dataset import COURSE_PASS_MARK, GPA_UNDER, generate, grade_points


class DatasetTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.semester, cls.course = generate(n=1500, seed=7)

    def test_semester_label_is_final_gpa_of_1_50_or_below(self):
        df = self.semester.dropna()
        under = df["outcome"] == "Under-perform"
        self.assertTrue((df.loc[under, "final_gpa"] <= GPA_UNDER).all())
        self.assertTrue((df.loc[~under, "final_gpa"] > GPA_UNDER).all())

    def test_course_label_is_final_score_below_45(self):
        df = self.course.dropna()
        under = df["outcome"] == "Under-perform"
        self.assertTrue((df.loc[under, "final_score"] < COURSE_PASS_MARK).all())
        self.assertTrue((df.loc[~under, "final_score"] >= COURSE_PASS_MARK).all())

    def test_grade_points_follow_each_scale(self):
        scores = np.array([[80, 62, 45, 39]])
        self.assertEqual(grade_points(scores, np.array([4.0])).tolist(), [[4.0, 3.0, 2.25, 0.0]])
        self.assertEqual(grade_points(scores, np.array([5.0])).tolist(), [[5.0, 4.0, 2.0, 0.0]])

    def test_no_attendance_cliff_is_built_into_the_outcome(self):
        """Just under and just over 75% attendance should fail at similar rates
        once CA is alike: attendance below the requirement is a separate warning."""
        df = self.course.dropna()
        mid = df[df["ca_score"].between(50, 60)]
        below = mid[mid["attendance_rate"].between(70, 74)]["outcome"].eq("Under-perform").mean()
        above = mid[mid["attendance_rate"].between(75, 79)]["outcome"].eq("Under-perform").mean()
        self.assertLess(abs(below - above), 0.12)


class CleaningTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.raw, cls.course_raw = generate(n=900, seed=7)

    def test_duplicates_and_incomplete_rows_are_removed_not_filled(self):
        clean, summary = pipeline.clean(self.raw)
        self.assertEqual(clean[pipeline.FEATURES].isna().sum().sum(), 0)
        self.assertEqual(clean.duplicated().sum(), 0)
        self.assertEqual(
            summary["rows_used"],
            summary["rows_raw"] - summary["duplicates_removed"] - summary["missing_removed"]
            - summary["out_of_range_removed"] - summary["unknown_label_removed"])

    def test_labels_are_computed_from_the_actual_outcome(self):
        sem, summary = pipeline.clean(self.raw, pipeline.SEMESTER)
        self.assertTrue(((sem["final_gpa"] <= 1.5) == (sem["target"] == 1)).all())
        self.assertEqual(summary["label_source"], "computed from final_gpa")
        course, _ = pipeline.clean(self.course_raw, pipeline.COURSE)
        self.assertTrue(((course["final_score"] < 45) == (course["target"] == 1)).all())

    def test_a_file_with_only_an_outcome_column_is_accepted(self):
        raw = self.raw.drop(columns=["final_gpa"])
        clean, summary = pipeline.clean(raw)
        self.assertEqual(summary["label_source"], "taken from the outcome column")
        self.assertGreater(clean["target"].sum(), 30)

    def test_names_never_reach_the_model(self):
        raw = self.raw.copy()
        raw["full_name"] = "Someone"
        clean, _ = pipeline.clean(raw)
        self.assertNotIn("full_name", clean.columns)

    def test_out_of_range_values_are_dropped(self):
        raw = self.raw.copy()
        raw.loc[raw.index[0], "ca_score"] = 140
        _, summary = pipeline.clean(raw)
        self.assertGreaterEqual(summary["out_of_range_removed"], 1)

    def test_gpa_is_converted_to_a_percentage_of_its_scale(self):
        clean, _ = pipeline.clean(self.raw)
        row = clean.iloc[0]
        self.assertAlmostEqual(row["previous_result"], row["previous_gpa"] / row["gpa_scale"] * 100, places=6)
        self.assertTrue(clean["previous_result"].between(0, 100).all())

    def test_unusable_files_raise_a_clear_error(self):
        with self.assertRaises(pipeline.DatasetError):
            pipeline.clean(pd.DataFrame({"ca_score": [1], "attendance_rate": [1]}))
        with self.assertRaises(pipeline.DatasetError):
            pipeline.clean(self.raw.head(50))


class SplitAndTrainingTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.dir = Path(tempfile.mkdtemp())
        semester, course = generate(n=2500, seed=11)
        semester.to_csv(cls.dir / "s.csv", index=False)
        course.to_csv(cls.dir / "c.csv", index=False)
        cls.course_df, _ = pipeline.clean(course, pipeline.COURSE)
        cls.course_df = cls.course_df.reset_index(drop=True)
        cls.metrics = pipeline.train(pipeline.SEMESTER, cls.dir / "s.csv", permutations=10,
                                     save=False, tune_models=False)

    def test_split_is_70_20_10(self):
        train, test, val = pipeline.split_70_20_10(self.course_df)
        n = len(self.course_df)
        self.assertEqual(len(train) + len(test) + len(val), n)
        self.assertAlmostEqual(len(train) / n, 0.70, delta=0.02)
        self.assertAlmostEqual(len(test) / n, 0.20, delta=0.02)
        self.assertAlmostEqual(len(val) / n, 0.10, delta=0.02)

    def test_no_student_is_in_two_parts(self):
        train, test, val = pipeline.split_70_20_10(self.course_df)
        ref = self.course_df["ref_code"]
        a, b, c = set(ref[train]), set(ref[test]), set(ref[val])
        self.assertFalse(a & b or a & c or b & c)

    def test_each_part_keeps_the_share_of_under_performers(self):
        train, test, val = pipeline.split_70_20_10(self.course_df)
        y = self.course_df["target"]
        for part in (train, test, val):
            self.assertAlmostEqual(y[part].mean(), y.mean(), delta=0.03)

    def test_training_beats_the_majority_baseline(self):
        m = self.metrics
        best = m["models"][m["selected"]]["test"]
        self.assertGreater(best["accuracy"], m["baseline"]["accuracy"])
        self.assertGreater(best["pr_auc"], m["baseline"]["pr_auc"] + 0.3)
        self.assertEqual(set(m["models"]), {"Random Forest", "Logistic Regression"})

    def test_report_has_every_metric_and_the_training_record(self):
        m = self.metrics
        for part in ("train", "validation", "test"):
            self.assertEqual(
                set(m["models"][m["selected"]][part]),
                {"accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier"})
        for key in ("version", "trained_at", "seed", "data_file", "target_definition", "threshold",
                    "selection_reason", "features"):
            self.assertIn(key, m)
        d = m["data"]
        self.assertEqual(d["train_rows"] + d["test_rows"] + d["validation_rows"], d["rows_used"])

    def test_threshold_comes_from_the_validation_range(self):
        lo, hi = pipeline.THRESHOLD_RANGE
        self.assertTrue(lo <= self.metrics["threshold"] <= hi)

    def test_course_model_trains_on_course_outcomes(self):
        m = pipeline.train(pipeline.COURSE, self.dir / "c.csv", permutations=5, save=False,
                           tune_models=False)
        self.assertIn("below 45%", m["target_definition"])
        self.assertGreater(m["models"][m["selected"]]["test"]["roc_auc"], 0.8)
