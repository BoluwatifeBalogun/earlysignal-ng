# EarlySignal NG: algorithm, flow and work plan

Implementation plan for *Design and Implementation of an AI-Based Student Performance
Prediction System* (Olasimbo Bilaal Olaotan, YabaTech Computer Science, 2026), with the
case study set to Nigeria as a whole.

## 1. What the write-up requires

| Area | Requirement (section) |
|---|---|
| Inputs | Three indicators only: CA score, attendance, previous result (1.7, 3.5) |
| Model | Random Forest, compared with a Logistic Regression baseline, chosen on accuracy and interpretability (3.8.4, 3.9) |
| Data rules | Remove duplicates, exclude records with a missing indicator (never impute), replace names with reference codes (3.5, 3.5.1) |
| Stack | Python, Django, scikit-learn, pandas, relational database, HTML/CSS/JS (3.6) |
| Architecture | Three tiers: presentation, application, data (3.8.1) |
| Database | STUDENT, ACADEMIC RECORD, PREDICTION, USER (3.8.2) |
| Users | Lecturer or adviser, administrator (3.8.3) |
| Testing | Unit and integration tests, train/test split, accuracy, precision, recall, F1, confusion matrix, k-fold, UAT (3.10) |
| Hypothesis | H0: the indicators have no significant relationship with performance (1.5) |

## 2. The algorithm

### 2.1 Training (run once per task, or whenever new data arrives)

There are two prediction tasks, each with its own dataset and its own model:

- All courses together: under-perform means a final semester GPA of 1.50 or below.
- One course: under-perform means a final score in the course below 45%.

```
1. LOAD the records with their actual outcomes (CSV)
2. CLEAN
   a. drop name columns; keep reference codes only
   b. drop exact duplicate rows
   c. drop any row missing CA score, attendance or previous result (no imputation)
   d. drop rows with a value outside 0 to 100
   e. previous_result = previous_gpa / gpa_scale * 100
      (4.00 scale for polytechnics, 5.00 for universities and colleges of education)
3. LABEL from the actual outcome
      all courses: target = 1 if final_gpa <= 1.50, else 0
      one course:  target = 1 if final_score < 45, else 0
4. SPLIT by student, stratified on the target, fixed seed
      70% training, 20% testing, 10% validation
5. TUNE on the training set only: grid search with cross-validation
   a. Random Forest: 300 trees, balanced class weights, risk constrained never to rise
      when an indicator improves; depth, leaf size and features per split searched
   b. Logistic Regression: standardised inputs, balanced class weights; C searched
6. TRAIN both on the training set (5-fold cross-validation there is reported as a check)
7. VALIDATE on the 10%
   a. calibrate each model's score into an honest chance (Platt scaling)
   b. choose the flag threshold: the chance between 10% and 50% with the best F1
   c. choose the model with the higher validation F1; within 0.005, keep Logistic
      Regression because it is easier to interpret
8. TEST once on the untouched 20%: accuracy, precision, recall, specificity, F1,
   ROC AUC, PR AUC, Brier score, confusion matrix, McNemar's test between the models,
   and what each model costs to train and run (section 1.8)
9. TEST THE HYPOTHESIS, as section 1.5 frames it
   a. test accuracy against the majority-class baseline
   b. permutation test: the model's score against its score on shuffled labels
   c. point-biserial correlation of each indicator with the target, with p-values
10. SAVE the model with its calibration, threshold and training ranges, and a report:
    date, dataset, rows removed, the three part sizes, features, target definition,
    algorithm and settings, seed, validation results, threshold, test metrics, version
```

### 2.2 Prediction (every request)

```
INPUT  ca_score, attendance_rate, previous_gpa, institution_type, and whether the
       record is for all courses or one course
1. validate: each figure is a number in range; GPA does not exceed its scale
2. previous_result = previous_gpa / scale * 100
3. pick the model for the task (all courses, or one course)
4. score  = model.predict_proba([ca_score, attendance_rate, previous_result])
5. chance = calibrate(score)                 -> shown to one decimal place
6. outcome = "At risk of under-performing" if chance >= the model's threshold,
             else "On track to pass"
7. risk    = Low if below the threshold; Medium if flagged and chance < 50%;
             High if chance >= 50%
8. explain = contribution of each indicator, rescaled so that
             starting point + the three shares = the chance shown
9. attendance warning, separate from the prediction, if attendance is under 75%
10. caution if any figure lies outside the range the model was trained on
11. advice  = plain-language next steps from the band and the weakest indicators
12. store PREDICTION against the ACADEMIC RECORD, with the model version and who asked
OUTPUT outcome, risk band, chance, explanation, warnings, advice
```

### 2.3 Why these choices

- **F1 on the under-perform class** drives selection because a missed struggling student
  costs more than a false alarm, and plain accuracy rewards guessing "pass" for everyone.
- **Balanced class weights** stop the model ignoring the smaller under-perform group.
- **Depth and leaf limits** on the forest keep it from memorising a three-column dataset.
- **Per-prediction explanation** answers section 2.4.4: a lecturer sees why, not just what.

## 3. System flow

```
                         PRESENTATION TIER (browser)
   Landing page   Sign in   Dashboard   Students   Record form   CSV import
   Prediction result   History   Model performance   User accounts
                                   |
                                   v
                         APPLICATION TIER (Django)
   urls -> views -> forms (validation, role checks)
                 -> services/records.py   (save, bulk import)
                 -> services/predictor.py (load model, predict, explain, advise)
                 -> ml/pipeline.py        (retrain, administrators only)
                                   |
                 +-----------------+------------------+
                 v                                    v
            DATA TIER                           MODEL ARTEFACTS
   USER, STUDENT, ACADEMIC RECORD,        two models and their reports,
   PREDICTION (SQLite, any Django DB)     training dataset (CSV)
```

Lecturer flow: sign in, add or find a student, enter a record (or import a class list),
request a prediction, read the risk band and explanation, act, review the history later.

Administrator flow: everything above, plus create and deactivate accounts, reset
passwords, correct or delete records (the prediction is refreshed), retrain the model.

## 4. Work plan (the five sprints of section 3.9)

| Sprint | Write-up | Delivered here |
|---|---|---|
| 1 | Clean and explore the data | `ml/dataset.py`, the cleaning step in `ml/pipeline.py`, cleaning report on the Model performance page |
| 2 | Train and compare the algorithms | Random Forest against Logistic Regression for both tasks, 70/20/10 split, grid search, validation-based selection, hypothesis test, `metrics.json` |
| 3 | Database, authentication, data entry | `core/models.py`, sign in and roles, student and record forms, CSV import with row-level errors |
| 4 | Integrate the model and show results | `services/predictor.py`, record page with gauge, explanation, advice and a what-if panel |
| 5 | History, admin functions, refinement, testing | History with filters and CSV export, user accounts, record correction with audit trail, retraining, dashboard by zone, 76 automated tests, UAT form |

## 5. Tools

| Purpose | Tool |
|---|---|
| Language | Python 3.12 |
| Web framework | Django 5.2 |
| Machine learning | scikit-learn 1.8 (RandomForestClassifier, LogisticRegression) |
| Data handling | pandas, NumPy, SciPy (point-biserial test) |
| Model storage | joblib |
| Database | SQLite through the Django ORM (PostgreSQL or MySQL by changing one setting) |
| Front end | Django templates, hand-written CSS and JavaScript, self-hosted fonts |
| Serving | WhiteNoise for static files, Gunicorn |
| Testing | Django test runner (unit and integration) |
| Version control | Git |

## 6. Traceability to the write-up

| Write-up item | Where it lives |
|---|---|
| Objective: build a model from CA, attendance, previous result | `ml/pipeline.py` |
| Objective: web application for data entry and prediction | `core/` |
| Objective: evaluate with accuracy, precision, recall, F1 | Model performance page, `metrics_semester.json`, `metrics_course.json` |
| FR: user authentication | `/login/`, hashed passwords, roles |
| FR: single and bulk data entry | Record form, `/app/import/` |
| FR: prediction with risk indication | Record page |
| FR: prediction history | `/app/history/` |
| FR: administrative functions | `/app/users/`, record correction and deletion |
| NFR: usability (TAM) | Plain-language results, visible labels, errors beside fields, mobile layout |
| NFR: response time | One prediction takes well under 25 ms on a single core |
| NFR: security | Role checks on every admin view, CSRF, hashed passwords, POST-only sign out, sign-in pause after 5 wrong passwords, formula-safe CSV export |
| NFR: reliability | Bad CSV rows are reported and skipped, good rows still save |
| NFR: maintainability | Model, services and views are separate modules; retraining needs no code change |
| Figure 3.2 ERD | `core/models.py` |
| Figure 3.3 use cases | Lecturer and Administrator roles |
| 3.5.1 ethics | Training file has reference codes only; names never reach the model |
| 3.10 testing | `core/tests/`, Model performance page, `docs/UAT_QUESTIONNAIRE.md` |
| 1.5 hypothesis | Hypothesis test card on the Model performance page |

## 7. Results on the bundled datasets

Retrained on 3 December 2026 with corrected labels, two models and a 70/20/10 split.

| | All courses together | One course |
|---|---|---|
| Rows in file | 24,480 | 48,960 |
| Duplicates / incomplete removed | 480 / 751 | 960 / 1,590 |
| Rows used | 23,249 | 46,410 |
| Training / testing / validation | 16,274 / 4,650 / 2,325 | 32,475 / 9,285 / 4,650 |
| Under-performed | 15.3% | 21.1% |
| Deployed | Logistic Regression (C = 0.1) | Logistic Regression (C = 0.01) |
| Flag threshold from validation | 37% | 32% |
| Validation F1, LR against RF | 0.866 against 0.832 | 0.707 against 0.693 |

Test results:

| Task | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC AUC | PR AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| All courses | Logistic Regression | 0.944 | 0.793 | 0.858 | 0.960 | 0.824 | 0.984 | 0.926 | 0.036 |
| All courses | Random Forest | 0.944 | 0.804 | 0.838 | 0.963 | 0.820 | 0.979 | 0.902 | 0.041 |
| One course | Logistic Regression | 0.874 | 0.682 | 0.769 | 0.902 | 0.723 | 0.931 | 0.807 | 0.083 |
| One course | Random Forest | 0.865 | 0.658 | 0.765 | 0.892 | 0.708 | 0.921 | 0.780 | 0.089 |

Majority-class baseline accuracy: 0.848 (all courses), 0.786 (one course).

Confusion matrices for the deployed models. All courses: 3,782 passes left alone, 159
passes flagged, 101 under-performers missed, 608 caught. One course: 6,581, 715, 459 and
1,530.

Is it well trained? Training and test accuracy are level for both tasks (0.944 and 0.944;
0.866 and 0.874), so there is no over-fitting, and both sit well above the baseline. The
learning curves flatten early: PR AUC on unseen folds is 0.910 at 2,000 rows and 0.914 at
12,628 for all courses, and 0.781 and 0.786 for one course. More rows no longer add skill.

Why Logistic Regression won: the simulated outcome depends on the three indicators in a
nearly straight-line way, which a linear model captures exactly, while a forest has to
approximate it in steps. McNemar's test: no significant difference on the all-courses
test set (74 against 74 discordant records, p = 1.0); Logistic Regression significantly
better on the one-course test set (290 against 207, p = 0.0002). Real records may well
behave differently, which is why both are retrained and compared every time.

One-course predictions are harder than all-courses ones (F1 0.72 against 0.82) because a
single examination carries more chance than an average over seven courses.

Risk bands on the test sets (share that actually under-performed). All courses: Low 2.6%
of 3,883, Medium 35.4% of 82, High 84.5% of 685. One course: Low 6.5% of 7,040, Medium
45.1% of 670, High 78.0% of 1,575. Brier score after calibration: 0.036 and 0.083.

Hypothesis. All courses: point-biserial r = -0.618 (CA), -0.411 (attendance), -0.619
(previous result). One course: -0.574, -0.350, -0.528. Every p is below 0.001. Permutation
test (balanced accuracy): 0.917 on real labels against 0.502 on shuffled labels for all
courses, 0.830 against 0.501 for one course, p = 0.0099 for both. H0 is rejected.

Indicator importance (share of PR AUC lost when scrambled). All courses: CA 85%,
attendance 10%, previous result 6%. One course: CA 76%, previous result 14%, attendance
10%.

## 8. Where the build differs from the write-up (to reconcile before the defence)

1. **Scope.** Sections 1.7, 3.3 and 3.4 limit the study to the Department of Computer
   Science, YabaTech. The build is Nigeria-wide as requested. Those sections, the title
   page and the abstract need to say so, or the panel will see a mismatch.
2. **Data source.** Section 3.5 describes secondary data from departmental records.
   The bundled dataset is synthetic. Either collect real anonymised records and retrain,
   or state in Chapter Three that a simulated dataset modelled on Nigerian assessment
   rules was used and list it as a limitation.
3. **Extra Student fields.** Institution, institution type, state and zone were added to
   STUDENT. Figure 3.2 needs those attributes.
4. **Previous result.** Stored as GPA on the institution's own scale and converted to a
   percentage for the model, so 4.00 and 5.00 scales can share one model.
5. **Extra Prediction fields.** Probability, explanation, model name and version, and the
   requesting user were added for interpretability and audit.
6. **Record to student.** A student can hold several records (one per semester or
   reassessment), which matches section 3.3. Each record has at most one prediction.
7. **Students as users.** Section 1.7 names students among the intended users, but
   Figure 3.3 gives only lecturers and administrators a role. The build follows the
   figure. Either drop "students" from 1.7 or describe them as indirect beneficiaries.
8. **Additions.** A public "try the model" panel (stores nothing), a what-if panel on
   each record, CSV export, a national dashboard and in-app retraining go beyond the
   stated requirements.
9. **Hypothesis method.** Section 1.5 says H0 is tested indirectly: accuracy on unseen
   data meaningfully better than chance. The build does exactly that (88.7% against a
   73.0% baseline, permutation p = 0.0099) and adds point-biserial correlations. Name
   the permutation test and the correlations in section 3.10.
10. **Research question 1** asks about "students at Yaba College of Technology". With a
   national case study it needs rewording.
11. **Calibration and risk bands.** Not in the write-up. Section 3.10.2 should mention
   that the score is calibrated and how the three bands are defined.
12. **One-course records and a second model.** Added at the author's request: a record
   can cover a single course (name, optional code and units, that course's CA and
   attendance, previous GPA). ACADEMIC RECORD gains course_title, course_code and
   course_unit, so Figure 3.2 and section 3.7.2 need a line for it. One-course records
   are predicted by their own model, trained on course outcomes.
13. **Definitions of under-performance.** All courses: final GPA of 1.50 or below. One
   course: final score below 45%. State both in section 1.9 or 3.5. The 1.50 cut-off is
   applied on each institution's own scale (4.00 or 5.00); say so, or choose a different
   cut-off for the 5.00 scale.
14. **Split.** 70% training, 20% testing, 10% validation, replacing the 80/20 split in
   section 3.10.2.
15. **The baseline was deployed.** Logistic Regression scored slightly higher than Random
   Forest on validation for both tasks, so by the rule in 3.8.4 (accuracy, then
   interpretability) it is the deployed model. If the supervisor expects Random Forest
   to be the deployed model, either report this result honestly as a finding, or change
   the tie rule so Random Forest is kept when the two are close. The all-courses gap is
   not statistically significant; the one-course gap is.
16. **Still to do by the author:** run the user acceptance test with real lecturers
   (3.10.3), put the code under Git (3.6), and decide how first-semester students with
   no previous result are handled. See docs/AUDIT.md.

## 9. Front-end design notes

- Design rules came from the ui-ux-pro-max skill: data-dense dashboard layout, bento grid
  landing page, 4.5:1 text contrast, 44 px touch targets, visible labels, errors next to
  the field, colour never the only signal (every risk band has an icon and text),
  reduced-motion support, tabular numerals. Its suggested blue palette was replaced with
  green and white.
- Effects modelled on 21st.dev components (border beam, spotlight card, shimmer button,
  number ticker, marquee, blur-fade reveal, dot grid) were rewritten in plain CSS and
  JavaScript. The originals are React and Tailwind components, so they could not be
  dropped into Django templates as they are.
- Layout ideas in the style of Framer sites: floating pill navigation, large tight
  display type, bento tiles, a full-width call-to-action band.
- Fonts: Bricolage Grotesque and Instrument Sans, self-hosted under the SIL Open Font
  License.
