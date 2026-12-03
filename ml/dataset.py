"""Synthetic national dataset generator.

No institution has released records for this project, so the bundled training
data is synthetic. It is simulated course by course, the way a Nigerian
semester is actually assessed, rather than drawn at random:

* every student takes seven courses of 2 or 3 units in a semester
* each course has its own attendance, its own continuous assessment (CA)
  and an examination; the final course score is 30% CA and 70% examination
* CA, attendance and examination all track an underlying ability, with a
  minority of disengaged students who attend far less
* final scores become grade points on the institution's own scale
  (4.00 for polytechnics under NBTE, 5.00 for universities and colleges of
  education), and the semester GPA is the unit-weighted average
* the previous GPA comes from an earlier semester simulated the same way

Two labelled files come out of one simulated population:

  semester_records.csv   one row per student. Inputs are the CA and attendance
                         averaged over all courses and the previous GPA.
                         The outcome is the actual final GPA.
                         Under-perform means a GPA of 1.50 or below.
  course_records.csv     two courses per student. Inputs are that course's CA
                         and attendance and the previous GPA. The outcome is
                         the actual final score in the course.
                         Under-perform means a final score below 45%.

There is no attendance cliff in the simulation. Falling under the 75%
attendance requirement is reported to the lecturer as a separate warning; it
is not built into the outcome.

Both raw files deliberately contain duplicate rows and rows with a missing
indicator so the cleaning step in ml/pipeline.py has real work to do, as
section 3.5 of the report describes. Replace either file with real,
anonymised records whenever an institution grants access.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import nigeria

OUTCOME_PASS = "Pass"
OUTCOME_UNDER = "Under-perform"
GPA_UNDER = 1.50        # all courses: final GPA at or below this is under-performing
COURSE_PASS_MARK = 45   # one course: final score below this is under-performing
COURSES_PER_SEMESTER = 7
COURSES_SAMPLED = 2     # course rows kept per student


def grade_points(score: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Final course score (0 to 100) to grade points on the institution's scale."""
    s = np.asarray(score, dtype=float)
    four = np.select(  # NBTE, polytechnics
        [s >= 75, s >= 70, s >= 65, s >= 60, s >= 55, s >= 50, s >= 45, s >= 40],
        [4.0, 3.5, 3.25, 3.0, 2.75, 2.5, 2.25, 2.0], 0.0)
    five = np.select(  # universities and colleges of education
        [s >= 70, s >= 60, s >= 50, s >= 45, s >= 40], [5.0, 4.0, 3.0, 2.0, 1.0], 0.0)
    return np.where(np.asarray(scale)[:, None] == 4.0, four, five)


def _simulate_semester(rng, ability, away, scale, units):
    n, k = units.shape
    aptitude = ability[:, None] * 10 + rng.normal(0, 6, (n, k))
    attendance = (82 + 4 * ability[:, None] + rng.normal(0, 6, (n, 1))
                  + rng.normal(0, 6, (n, k)) - away[:, None])
    attendance = np.clip(np.round(attendance), 10, 100)
    ca = 60 + aptitude + 0.15 * (attendance - 80) + rng.normal(0, 8, (n, k))
    ca = np.clip(np.round(ca, 1), 0, 100)
    difficulty = rng.normal(0, 4, (n, k))
    exam = 56 + aptitude + 0.40 * (attendance - 80) - difficulty + rng.normal(0, 9, (n, k))
    exam = np.clip(exam, 0, 100)
    final = np.round(0.3 * ca + 0.7 * exam)
    gpa = (grade_points(final, scale) * units).sum(axis=1) / units.sum(axis=1)
    return attendance, ca, final, np.round(gpa, 2)


def _add_mess(df: pd.DataFrame, rng, seed: int) -> pd.DataFrame:
    """About 3% of rows lose one indicator and about 2% are entered twice."""
    for col in ("ca_score", "attendance_rate", "previous_gpa"):
        df.loc[rng.random(len(df)) < 0.011, col] = np.nan
    dupes = df.sample(frac=0.02, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def generate(n: int = 24000, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (semester_records, course_records) for n simulated students."""
    rng = np.random.default_rng(seed)
    k = COURSES_PER_SEMESTER

    inst = [nigeria.INSTITUTIONS[i] for i in rng.integers(0, len(nigeria.INSTITUTIONS), n)]
    inst_type = np.array([i[1] for i in inst])
    state = np.array([i[2] for i in inst])
    zone = np.array([nigeria.zone_for(s) for s in state])
    scale = np.array([nigeria.scale_for(t) for t in inst_type])
    level = np.array([rng.choice(nigeria.LEVELS[t]) for t in inst_type])
    semester = rng.choice(["First", "Second"], n)
    ref = np.array([f"NG-{i:06d}" for i in range(1, n + 1)])

    ability = rng.normal(0, 1, n)
    disengaged = rng.random(n) < 0.14
    units = rng.choice([2, 3], size=(n, k))

    # The semester before: only its GPA is kept, as the "previous result".
    away_before = disengaged * rng.uniform(12, 38, n) * 0.6
    _, _, _, previous_gpa = _simulate_semester(rng, ability, away_before, scale, units)
    # The semester being predicted.
    away_now = disengaged * rng.uniform(12, 38, n)
    attendance, ca, final, final_gpa = _simulate_semester(rng, ability, away_now, scale, units)

    semester_df = pd.DataFrame({
        "ref_code": ref,
        "institution_type": inst_type,
        "state": state,
        "zone": zone,
        "level": level,
        "semester": semester,
        "ca_score": np.round(ca.mean(axis=1), 1),
        "attendance_rate": np.round(attendance.mean(axis=1)),
        "previous_gpa": previous_gpa,
        "gpa_scale": scale,
        "final_gpa": final_gpa,
        "outcome": np.where(final_gpa <= GPA_UNDER, OUTCOME_UNDER, OUTCOME_PASS),
    })

    picks = np.array([rng.choice(k, COURSES_SAMPLED, replace=False) for _ in range(n)])
    rows = np.repeat(np.arange(n), COURSES_SAMPLED)
    cols = picks.ravel()
    course_final = final[rows, cols]
    course_df = pd.DataFrame({
        "ref_code": ref[rows],
        "institution_type": inst_type[rows],
        "zone": zone[rows],
        "level": level[rows],
        "semester": semester[rows],
        "course_no": cols + 1,
        "course_unit": units[rows, cols],
        "ca_score": ca[rows, cols],
        "attendance_rate": attendance[rows, cols],
        "previous_gpa": previous_gpa[rows],
        "gpa_scale": scale[rows],
        "final_score": course_final,
        "outcome": np.where(course_final < COURSE_PASS_MARK, OUTCOME_UNDER, OUTCOME_PASS),
    })
    return _add_mess(semester_df, rng, seed), _add_mess(course_df, rng, seed + 1)
