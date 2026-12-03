# EarlySignal NG

An AI-based student performance prediction system for Nigerian tertiary institutions.
It is the implementation of the HND seminar write-up *Design and Implementation of an
AI-Based Student Performance Prediction System* (Olasimbo Bilaal Olaotan, F/HD/24/3211030,
Department of Computer Science, Yaba College of Technology), with the case study widened
from one department to Nigeria as a whole.

A lecturer or academic adviser enters three figures for a student (continuous assessment
score, attendance rate, previous GPA). The system returns the predicted outcome, a risk
band, and an explanation of which figure pushed the estimate up or down.

## Run it

Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py bootstrap        # creates the database, loads the model, adds demo data
python manage.py runserver
```

Open http://127.0.0.1:8000

| Account | Username | Password |
|---|---|---|
| Administrator | `admin` | `Admin@2026` |
| Lecturer / adviser | `lecturer` | `Lecturer@2026` |

Change both passwords before showing the system to anyone outside the project.

If the model fails to load after installing different library versions, rebuild it with
`python manage.py train_model` (about 30 seconds).

## Commands

| Command | What it does |
|---|---|
| `python manage.py bootstrap` | Migrate, train the model if none exists, seed demo data |
| `python manage.py train_model` | For both tasks: clean, split 70/20/10, tune and train Random Forest and Logistic Regression, choose on validation, report on test (about 2 minutes) |
| `python manage.py train_model --kind course --data file.csv` | Train one task on your own records with actual outcomes |
| `python manage.py seed_demo` | Add the demo accounts and 280 demo students |
| `python manage.py test` | Run the 76 unit and integration tests |

## What is inside

```
config/                 Django project settings and root URLs
core/                   The web application (presentation and application tiers)
  models.py             User, Student, AcademicRecord, Prediction (the ERD in Figure 3.2)
  views.py, forms.py    Pages, validation, role checks
  services/predictor.py Loads the trained model, predicts, explains, suggests next steps
  services/records.py   Saves predictions, imports CSV files row by row
  nigeria.py            36 states and the FCT, six zones, institution types, GPA scales
  templates/, static/   Green and white interface, self-hosted fonts, no CDN needed
  tests/                Unit and integration tests
ml/                     The machine learning tier
  dataset.py            Synthetic Nigeria-wide generator (course by course)
  pipeline.py           Cleaning, 70/20/10 split, tuning, validation, testing, hypothesis test
  explain.py            Per-prediction contribution of each indicator
  artifacts/            model_semester.joblib, model_course.joblib and their metrics JSON
  data/                 semester_records.csv and course_records.csv
notebooks/              01_eda.ipynb, the sprint 1 cleaning and exploratory analysis (already run)
docs/                   PLAN.md (algorithm, flow, work plan, traceability to the write-up)
                        AUDIT.md (audit of the build against the write-up, with a field scenario)
                        UAT_QUESTIONNAIRE.md (user acceptance testing form)
```

## Two predictions, two models

| | All courses together | One course |
|---|---|---|
| Under-perform means | final semester GPA of 1.50 or below | final score in the course below 45% |
| Inputs | CA and attendance averaged over all courses, previous GPA | CA and attendance in that course, previous GPA |
| Training file | `ml/data/semester_records.csv` | `ml/data/course_records.csv` |
| Outcome column | `final_gpa` | `final_score` |

On the record form the lecturer chooses "All courses together" or "One course". For one
course they enter the course name (code and credit units are optional). "Save, predict
and add another course" keeps the session, semester and GPA so a student's courses can
be entered one after another, and the student page ranks the courses by risk. The CSV
import takes the optional columns `course_code`, `course_title`, `course_unit`, one row
per course.

Attendance below 75% is shown as a separate attendance warning. It is not part of either
label and does not by itself make a student "at risk".

## The model in brief

- Inputs: CA score (%), attendance (%), previous GPA as a percentage of its scale
  (4.00 for polytechnics, 5.00 for universities and colleges of education).
- Each record is labelled from its actual outcome, as in the table above.
- The cleaned records are divided **70% training, 20% testing, 10% validation**, by
  student and stratified.
- Random Forest and Logistic Regression are tuned by grid search with cross-validation
  inside the training set (24 and 5 settings), then fitted on the training set.
- The validation set calibrates each model's score (Platt scaling), sets the flag
  threshold (the chance, between 10% and 50%, with the best F1) and decides which model
  is deployed. On a near tie (within 0.005) the simpler Logistic Regression is kept.
- The test set is used once, for the final figures.
- Risk bands: low is below the flag threshold, medium is flagged but under a 50% chance,
  high is a 50% chance or more. The chance is shown to one decimal place.
- The Random Forest is constrained so that risk can never rise when CA, attendance or
  the previous result improves.

Results on the test sets (Logistic Regression was deployed for both tasks):

| Task | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC AUC | PR AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| All courses (4,650 test records) | Logistic Regression, deployed | 94.4% | 79.3% | 85.8% | 96.0% | 82.4% | 98.4% | 92.6% | 0.036 |
| | Random Forest | 94.4% | 80.4% | 83.8% | 96.3% | 82.0% | 97.9% | 90.2% | 0.041 |
| One course (9,285 test records) | Logistic Regression, deployed | 87.4% | 68.2% | 76.9% | 90.2% | 72.3% | 93.1% | 80.7% | 0.083 |
| | Random Forest | 86.5% | 65.8% | 76.5% | 89.2% | 70.8% | 92.1% | 78.0% | 0.089 |

Predicting "pass" for everyone would score 84.8% (all courses) and 78.6% (one course).
Flag thresholds chosen on validation: 37% and 32%.

The write-up proposes Random Forest and names Logistic Regression as the baseline. On
this data the baseline did slightly better on the validation set for both tasks, so it is
the one deployed. Random Forest is still trained and reported every time. To deploy
Random Forest whenever the two are close, raise `TIE_MARGIN` or change the tie rule in
`ml/pipeline.py`. See the note in docs/PLAN.md section 8.

## The data is synthetic

No real student records were available, so `ml/dataset.py` simulates 24,000 students
course by course: seven courses each, with their own attendance, CA and examination; a
final score of 30% CA plus 70% examination; grade points on the NBTE 4.00 or the 5.00
scale; and a unit-weighted semester GPA. It writes 24,480 semester rows and 48,960 course
rows (two courses per student), including deliberate duplicates and gaps so the cleaning
step has work to do.

The figures above describe how well the method works on that data. They are not evidence
about real students. To use real data, export anonymised records with the columns
`ref_code, ca_score, attendance_rate, previous_gpa, gpa_scale` plus `final_gpa` (all
courses) or `final_score` (one course), then retrain from the Model performance page or
with `python manage.py train_model --kind semester --data yourfile.csv`.

## Hosting

Set these environment variables on the host (Render, Railway, PythonAnywhere, a VPS):

```
DJANGO_SECRET_KEY=<a long random string>
DJANGO_DEBUG=0
DJANGO_ALLOWED_HOSTS=yourdomain.com
DJANGO_CSRF_TRUSTED_ORIGINS=https://yourdomain.com
```

With `DJANGO_DEBUG=0` the app refuses to start on the default secret key, marks cookies
as secure and redirects to HTTPS. Set `DJANGO_SSL_REDIRECT=0` only if you need to test
production mode on plain HTTP.

Build command: `pip install -r requirements.txt && python manage.py collectstatic --noinput && python manage.py bootstrap`

Start command: `gunicorn config.wsgi --timeout 120` (retraining from the Model performance page
takes about 20 seconds, close to Gunicorn's default 30 second limit)

SQLite is fine for a defence demo. On hosts with a temporary disk the database resets on
each deploy, so point `DATABASES` at PostgreSQL for anything that has to last. With
`DJANGO_DEBUG=0` the sign-in page no longer shows the demo account buttons.

## Limits worth stating in the defence

- A prediction is an estimate that supports an adviser's judgement. It is not a grade.
- Three indicators cannot capture everything that affects a student (health, finance,
  family). The write-up scopes the system to these three on purpose.
- The explanation shows what moved the model's estimate. It does not prove cause.
- Logistic Regression, the baseline, was deployed for both tasks because it scored
  slightly higher on validation. Be ready to explain that in the defence.
