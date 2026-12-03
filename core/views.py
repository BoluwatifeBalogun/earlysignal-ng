"""Application tier: request handling, validation, access control."""
import csv
import tempfile
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView
from django.core.cache import cache
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.http import urlencode
from django.views.decorators.http import require_GET, require_POST

from ml import pipeline

from . import nigeria
from .forms import (ImportForm, LoginForm, OwnPasswordForm, RecordForm, StudentForm,
                    TrainingUploadForm, UserCreateForm, UserEditForm)
from .models import AcademicRecord, Prediction, Student, User
from .services import predictor, records as record_service

RISK_ORDER = [Prediction.HIGH, Prediction.MEDIUM, Prediction.LOW]


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapper(request, *args, **kwargs):
        if not request.user.is_administrator:
            return render(request, "core/forbidden.html", status=403)
        return view(request, *args, **kwargs)
    return wrapper


def _share(part, whole):
    return round(part / whole * 100) if whole else 0


# ---------------------------------------------------------------- public

def landing(request):
    metrics = predictor.load_metrics()
    selected = metrics["models"][metrics["selected"]] if metrics else None
    course = predictor.load_metrics("course")
    compare = []
    if metrics:
        for name, res in metrics["models"].items():
            compare.append({"name": name, "short": name.replace("Regression", "Reg."),
                            "pct": round(res["test"]["accuracy"] * 100, 1),
                            "selected": name == metrics["selected"]})
    return render(request, "core/landing.html", {
        "metrics": metrics,
        "selected": selected,
        "compare": compare,
        "accuracy_pct": round(selected["test"]["accuracy"] * 100, 1) if selected else None,
        "recall_pct": round(selected["test"]["recall"] * 100, 1) if selected else None,
        "records_total": (metrics["data"]["rows_used"] + (course["data"]["rows_used"] if course else 0)) if metrics else 0,
        "zones": nigeria.ZONES,
        "state_count": len(nigeria.STATES),
    })


MAX_SIGN_IN_ATTEMPTS = 5
SIGN_IN_LOCK_SECONDS = 15 * 60


class SignIn(LoginView):
    """Sign in, with a pause after repeated wrong passwords for one username."""

    template_name = "core/login.html"
    authentication_form = LoginForm
    redirect_authenticated_user = True

    def _key(self):
        return "signin-fail:" + (self.request.POST.get("username") or "").strip().lower()[:150]

    def post(self, request, *args, **kwargs):
        if cache.get(self._key(), 0) >= MAX_SIGN_IN_ATTEMPTS:
            form = self.get_form()
            form.is_valid()
            form.errors.clear()
            form.add_error(None, "Too many wrong attempts for this username. Wait 15 minutes, "
                                 "or ask an administrator to reset the password.")
            return self.render_to_response(self.get_context_data(form=form), status=429)
        return super().post(request, *args, **kwargs)

    def form_invalid(self, form):
        key = self._key()
        cache.set(key, cache.get(key, 0) + 1, SIGN_IN_LOCK_SECONDS)
        return super().form_invalid(form)

    def form_valid(self, form):
        cache.delete(self._key())
        return super().form_valid(form)

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        from django.conf import settings
        ctx["show_demo"] = settings.DEBUG and User.objects.filter(username="lecturer").exists()
        return ctx


@require_GET
def api_try(request):
    """Run the deployed model on three numbers. Nothing is stored, and no
    student is identified, so the public page and the what-if panel share it."""
    try:
        result = predictor.predict(
            request.GET.get("ca"), request.GET.get("att"), request.GET.get("prev"),
            kind=request.GET.get("kind") or "semester")
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except predictor.ModelNotTrained as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    return JsonResponse({k: result[k] for k in (
        "kind", "percent", "outcome", "risk", "baseline_percent", "factors", "advice",
        "cautions", "attendance_warning", "model_name")})


def current_signals(predictions):
    """Each student's current signal: their latest whole-semester prediction.
    A student who only has course records is represented by the course where
    the risk is highest, so one good course never hides a weak one."""
    semester, course = {}, {}
    for p in predictions:  # oldest first, so the last whole-semester one wins
        sid = p.record.student_id
        if p.record.is_course:
            if sid not in course or p.probability >= course[sid].probability:
                course[sid] = p
        else:
            semester[sid] = p
    return {**course, **semester}


# ---------------------------------------------------------------- dashboard

@login_required
def dashboard(request):
    zone_filter = request.GET.get("zone", "")
    students = Student.objects.all()
    if zone_filter in nigeria.ZONE_NAMES:
        students = students.filter(zone=zone_filter)
    else:
        zone_filter = ""

    predictions = (Prediction.objects.select_related("record__student")
                   .filter(record__student__in=students).order_by("record__created_at", "id"))
    current = list(current_signals(predictions).values())
    total = len(current)
    risk_counts = Counter(p.risk_category for p in current)

    by_zone = defaultdict(Counter)
    by_type = defaultdict(Counter)
    for p in current:
        s = p.record.student
        by_zone[s.zone][p.risk_category] += 1
        by_type[s.institution_type][p.risk_category] += 1

    def rows(groups, names):
        out = []
        for name in names:
            c = groups.get(name, Counter())
            n = sum(c.values())
            out.append({
                "name": name, "total": n,
                "high": c[Prediction.HIGH], "medium": c[Prediction.MEDIUM], "low": c[Prediction.LOW],
                "high_pct": _share(c[Prediction.HIGH], n),
                "medium_pct": _share(c[Prediction.MEDIUM], n),
                "low_pct": _share(c[Prediction.LOW], n),
            })
        return out

    watchlist = sorted(
        (p for p in current if p.risk_category == Prediction.HIGH),
        key=lambda p: -p.probability)[:8]
    awaiting = AcademicRecord.objects.filter(
        prediction__isnull=True, student__in=students).count()

    return render(request, "core/dashboard.html", {
        "zone_filter": zone_filter,
        "zone_names": nigeria.ZONE_NAMES,
        "student_count": students.count(),
        "record_count": AcademicRecord.objects.filter(student__in=students).count(),
        "prediction_total": total,
        "awaiting": awaiting,
        "risk": [
            {"name": r, "count": risk_counts[r], "pct": _share(risk_counts[r], total)}
            for r in RISK_ORDER
        ],
        "high_count": risk_counts[Prediction.HIGH],
        "high_pct": _share(risk_counts[Prediction.HIGH], total),
        "zone_rows": rows(by_zone, nigeria.ZONE_NAMES),
        "type_rows": rows(by_type, nigeria.INSTITUTION_TYPES),
        "watchlist": watchlist,
        "recent": Prediction.objects.select_related("record__student")
                  .filter(record__student__in=students)[:6],
    })


# ---------------------------------------------------------------- students

@login_required
def student_list(request):
    q = request.GET.get("q", "").strip()
    zone = request.GET.get("zone", "")
    inst_type = request.GET.get("type", "")
    qs = Student.objects.annotate(n_records=Count("records")).order_by("full_name", "id")
    if q:
        qs = qs.filter(Q(full_name__icontains=q) | Q(student_id__icontains=q)
                       | Q(institution__icontains=q) | Q(department__icontains=q))
    if zone in nigeria.ZONE_NAMES:
        qs = qs.filter(zone=zone)
    if inst_type in nigeria.INSTITUTION_TYPES:
        qs = qs.filter(institution_type=inst_type)
    page = Paginator(qs, 20).get_page(request.GET.get("page"))
    latest = current_signals(
        Prediction.objects.filter(record__student__in=list(page.object_list))
        .select_related("record").order_by("record__created_at", "id"))
    for s in page.object_list:
        s.signal = latest.get(s.id)
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "core/student_list.html", {
        "page": page, "q": q, "zone": zone, "type": inst_type,
        "zone_names": nigeria.ZONE_NAMES, "types": nigeria.INSTITUTION_TYPES,
        "total": qs.count(), "querystring": params.urlencode(),
        "filtered": bool(q or zone or inst_type),
    })


def _student_form_context(form, title, student=None):
    return {
        "form": form, "title": title, "student": student,
        "institutions": sorted({i[0] for i in nigeria.INSTITUTIONS}
                               | set(Student.objects.values_list("institution", flat=True))),
        "departments": sorted(set(nigeria.DEPARTMENTS)
                              | set(Student.objects.values_list("department", flat=True))),
        "levels_by_type": nigeria.LEVELS,
        "institution_lookup": {i[0]: {"type": i[1], "state": i[2]} for i in nigeria.INSTITUTIONS},
    }


@login_required
def student_create(request):
    form = StudentForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        student = form.save()
        messages.success(request, f"Added {student.full_name}. Now enter an academic record.")
        return redirect("record_create", pk=student.pk)
    return render(request, "core/student_form.html", _student_form_context(form, "Add a student"))


@admin_required
def student_edit(request, pk):
    student = get_object_or_404(Student, pk=pk)
    form = StudentForm(request.POST or None, instance=student)
    if request.method == "POST" and form.is_valid():
        form.save()
        for record in student.records.all():  # scale may have changed
            record.save()
        messages.success(request, "Saved changes to the student's details.")
        return redirect("student_detail", pk=student.pk)
    return render(request, "core/student_form.html",
                  _student_form_context(form, "Correct student details", student))


def _band_lines(kind="semester"):
    """Band edges for the sparkline (viewBox y = 70 - percent * 0.6)."""
    if not predictor.model_ready(kind):
        return None
    t = predictor.band_thresholds(kind)
    return {**t, "flag_y": round(70 - t["flag_from"] * 0.6, 1), "high_y": round(70 - t["high_from"] * 0.6, 1)}


def _band_evidence(band, kind="semester"):
    """How students in this band actually turned out on the held-out test set."""
    metrics = predictor.load_metrics(kind) or {}
    for row in metrics.get("calibration", {}).get("bands", []):
        if row["band"] == band and row["observed"] is not None:
            return {"n": row["n"], "pct": round(row["observed"] * 100)}
    return None


@login_required
def student_detail(request, pk):
    student = get_object_or_404(Student, pk=pk)
    records = list(student.records.select_related("prediction", "entered_by").order_by("created_at"))
    # The trend line follows whole-semester records only; courses are compared
    # side by side in their own card.
    points = [
        {"label": f"{r.session} {r.semester}", "pct": r.prediction.percent,
         "risk": r.prediction.risk_category}
        for r in records if r.has_prediction and not r.is_course
    ]
    n = len(points)
    for i, pt in enumerate(points):
        pt["x"] = round(20 + (260 * i / (n - 1) if n > 1 else 130), 1)
        pt["y"] = round(70 - pt["pct"] * 0.6, 1)

    # Latest prediction per course in the most recent semester that has any.
    courses, course_term = {}, None
    for r in reversed(records):
        if not (r.is_course and r.has_prediction):
            continue
        term = (r.session, r.semester)
        course_term = course_term or term
        if term == course_term:
            courses.setdefault(r.course_label.lower(), r)
    course_rows = sorted(courses.values(), key=lambda r: -r.prediction.probability)
    signal = current_signals(r.prediction for r in records if r.has_prediction).get(student.pk)
    return render(request, "core/student_detail.html", {
        "bands": _band_lines(),
        "student": student,
        "records": list(reversed(records)),
        "points": points,
        "polyline": " ".join(f"{p['x']},{p['y']}" for p in points),
        "current": signal,
        "course_rows": course_rows,
        "course_term": f"{course_term[0]} {course_term[1].lower()} semester" if course_term else "",
        "course_flagged": sum(r.prediction.risk_category != Prediction.LOW for r in course_rows),
    })


# ---------------------------------------------------------------- records

def _course_names(student):
    """Courses already entered for students of the same department, to save typing."""
    return sorted(set(
        AcademicRecord.objects.filter(student__department=student.department,
                                      student__institution=student.institution)
        .exclude(course_title="").values_list("course_title", flat=True)[:300]))


@login_required
def record_create(request, pk):
    student = get_object_or_404(Student, pk=pk)
    initial = {k: request.GET[k] for k in ("scope", "session", "semester", "previous_gpa")
               if request.GET.get(k)}
    form = RecordForm(request.POST or None, student=student, initial=initial)
    if request.method == "POST" and form.is_valid():
        record = form.save(commit=False)
        record.student = student
        record.entered_by = request.user
        record.save()
        what = f"the {record.course_label} record" if record.is_course else "the record"
        if "predict" in request.POST or "another" in request.POST:
            try:
                prediction = record_service.store_prediction(record, request.user)
                messages.success(request, f"Saved {what} and generated a prediction"
                                 + (f": {prediction.percent}%, {prediction.risk_category.lower()} risk."
                                    if "another" in request.POST else "."))
            except predictor.ModelNotTrained as exc:
                messages.error(request, f"Saved {what}, but no prediction was made. {exc}")
        else:
            messages.success(request, f"Saved {what}. Request a prediction when you are ready.")
        if "another" in request.POST:
            query = urlencode({"scope": RecordForm.COURSE, "session": record.session,
                               "semester": record.semester, "previous_gpa": record.previous_gpa})
            return redirect(f"{reverse('record_create', args=[student.pk])}?{query}")
        return redirect("record_detail", pk=record.pk)
    return render(request, "core/record_form.html", {
        "form": form, "student": student, "title": "Enter an academic record",
        "requirement": nigeria.ATTENDANCE_REQUIREMENT, "course_names": _course_names(student),
    })


@admin_required
def record_edit(request, pk):
    record = get_object_or_404(AcademicRecord.objects.select_related("student"), pk=pk)
    before = {"ca_score": str(record.ca_score), "attendance_rate": str(record.attendance_rate),
              "previous_gpa": str(record.previous_gpa)}
    old = getattr(record, "prediction", None)
    superseded = None
    if old:
        superseded = {**before, "percent": old.percent, "risk": old.risk_category,
                      "date": timezone.localtime(old.date_generated).strftime("%d %b %Y, %H:%M")}
    form = RecordForm(request.POST or None, instance=record)
    if request.method == "POST" and form.is_valid():
        record = form.save(commit=False)
        record.corrected_by = request.user
        record.corrected_at = timezone.now()
        record.save()
        if old and predictor.model_ready(record.kind):
            prediction = record_service.store_prediction(record, request.user)
            # Keep what the system said before the correction, for the audit trail.
            prediction.explanation["superseded"] = superseded
            prediction.save(update_fields=["explanation"])
            messages.success(request, "Corrected the record and refreshed its prediction.")
        else:
            messages.success(request, "Corrected the record.")
        return redirect("record_detail", pk=record.pk)
    return render(request, "core/record_form.html", {
        "form": form, "student": record.student, "record": record,
        "title": "Correct an academic record", "requirement": nigeria.ATTENDANCE_REQUIREMENT,
        "course_names": _course_names(record.student),
    })


@admin_required
@require_POST
def record_delete(request, pk):
    record = get_object_or_404(AcademicRecord, pk=pk)
    student_pk = record.student_id
    record.delete()
    messages.success(request, "Deleted the record and its prediction.")
    return redirect("student_detail", pk=student_pk)


@login_required
def record_detail(request, pk):
    record = get_object_or_404(
        AcademicRecord.objects.select_related("student", "entered_by", "corrected_by"), pk=pk)
    prediction = getattr(record, "prediction", None)
    kind = record.kind
    if prediction and predictor.model_ready(kind):
        prediction = record_service.ensure_explanation(prediction)
    factors = []
    if prediction:
        factors = prediction.explanation.get("factors", [])
        peak = max((abs(f["points"]) for f in factors), default=1) or 1
        for f in factors:
            f["width"] = max(round(abs(f["points"]) / peak * 100), 3)
    return render(request, "core/record_detail.html", {
        "record": record, "student": record.student, "prediction": prediction,
        "factors": factors,
        "advice": prediction.explanation.get("advice", []) if prediction else [],
        "baseline_pct": round(prediction.explanation.get("baseline", 0) * 100, 1) if prediction else 0,
        "attendance_warning": predictor.attendance_warning(float(record.attendance_rate)),
        "kind": kind,
        "target_definition": pipeline.KINDS[kind]["target"],
        "cautions": prediction.explanation.get("cautions", []) if prediction else [],
        "superseded": prediction.explanation.get("superseded") if prediction else None,
        "evidence": _band_evidence(prediction.risk_category, kind) if prediction else None,
        "thresholds": predictor.band_thresholds(kind) if predictor.model_ready(kind) else None,
        "requirement": nigeria.ATTENDANCE_REQUIREMENT,
        "gauge_offset": round(251.3 * (1 - prediction.probability), 1) if prediction else 251.3,
    })


@login_required
@require_POST
def record_predict(request, pk):
    record = get_object_or_404(AcademicRecord, pk=pk)
    try:
        record_service.store_prediction(record, request.user)
        messages.success(request, "Generated a prediction.")
    except predictor.ModelNotTrained as exc:
        messages.error(request, str(exc))
    return redirect("record_detail", pk=record.pk)


# ---------------------------------------------------------------- import

@login_required
def import_records(request):
    form = ImportForm(request.POST or None, request.FILES or None)
    result = None
    if request.method == "POST" and form.is_valid():
        result = record_service.import_csv(
            form.cleaned_data["file"], request.user, form.cleaned_data["predict"])
        if result["fatal"]:
            form.add_error("file", result["fatal"])
            result = None
        else:
            form = ImportForm()
    return render(request, "core/import.html", {
        "form": form, "result": result, "columns": record_service.IMPORT_COLUMNS,
        "optional_columns": record_service.OPTIONAL_COLUMNS,
        "max_rows": record_service.MAX_IMPORT_ROWS,
    })


@login_required
def import_template(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="earlysignal_import_template.csv"'
    writer = csv.writer(response)
    writer.writerow(record_service.IMPORT_COLUMNS + record_service.OPTIONAL_COLUMNS)
    # First row: all courses together. Next two: one row per course.
    writer.writerow(["F/HD/24/3210001", "Adaeze Okonkwo", "Yaba College of Technology",
                     "Polytechnic", "Lagos", "Computer Science", "HND 2", "2025/2026",
                     "First", "62.5", "88", "3.12", "", "", ""])
    writer.writerow(["F/HD/24/3210001", "Adaeze Okonkwo", "Yaba College of Technology",
                     "Polytechnic", "Lagos", "Computer Science", "HND 2", "2025/2026",
                     "First", "18/30", "92", "3.12", "COM 412", "Compiler Construction", "3"])
    writer.writerow(["UNN/2023/184220", "Ibrahim Danjuma", "University of Nigeria, Nsukka",
                     "University", "Enugu", "Statistics", "300 Level", "2025/2026",
                     "First", "41", "69", "2.45", "STA 301", "Probability Theory", "3"])
    return response


# ---------------------------------------------------------------- history

def _history_queryset(request):
    qs = Prediction.objects.select_related("record__student", "requested_by")
    q = request.GET.get("q", "").strip()
    risk = request.GET.get("risk", "")
    zone = request.GET.get("zone", "")
    scope = request.GET.get("scope", "")
    if q:
        qs = qs.filter(Q(record__student__full_name__icontains=q)
                       | Q(record__student__student_id__icontains=q)
                       | Q(record__student__institution__icontains=q)
                       | Q(record__course_title__icontains=q)
                       | Q(record__course_code__icontains=q))
    if scope == "course":
        qs = qs.exclude(record__course_title="")
    elif scope == "semester":
        qs = qs.filter(record__course_title="")
    else:
        scope = ""
    if risk in RISK_ORDER:
        qs = qs.filter(risk_category=risk)
    if zone in nigeria.ZONE_NAMES:
        qs = qs.filter(record__student__zone=zone)
    return qs, q, risk, zone, scope


@login_required
def history(request):
    qs, q, risk, zone, scope = _history_queryset(request)
    page = Paginator(qs, 25).get_page(request.GET.get("page"))
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "core/history.html", {
        "page": page, "q": q, "risk": risk, "zone": zone, "risks": RISK_ORDER,
        "zone_names": nigeria.ZONE_NAMES, "total": qs.count(), "scope": scope,
        "querystring": params.urlencode(), "filtered": bool(q or risk or zone or scope),
    })


@login_required
def history_export(request):
    qs, *_ = _history_queryset(request)
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="earlysignal_prediction_history.csv"'
    writer = csv.writer(response)

    def safe(value):
        """Spreadsheets run cells that start with = + - @ as formulas."""
        text = str(value)
        return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text

    writer.writerow(["date_generated", "student_id", "full_name", "institution", "state", "zone",
                     "session", "semester", "course_code", "course_title", "course_unit",
                     "ca_score", "attendance_rate", "previous_gpa",
                     "predicted_outcome", "risk_category", "chance_of_under_performing",
                     "model", "model_version", "requested_by"])
    for p in qs.iterator():
        r, s = p.record, p.record.student
        writer.writerow([
            timezone.localtime(p.date_generated).strftime("%Y-%m-%d %H:%M"), safe(s.student_id),
            safe(s.full_name), safe(s.institution),
            s.state, s.zone, r.session, r.semester, safe(r.course_code), safe(r.course_title),
            r.course_unit or "", r.ca_score, r.attendance_rate, r.previous_gpa,
            p.predicted_outcome, p.risk_category, f"{p.probability:.4f}", p.model_name,
            p.model_version, p.requested_by.username if p.requested_by else "",
        ])
    return response


# ---------------------------------------------------------------- model

def _matrix(conf):
    total = sum(conf.values()) or 1
    return [
        {"key": "tn", "label": "Passed, predicted pass", "n": conf["tn"], "good": True},
        {"key": "fp", "label": "Passed, flagged anyway", "n": conf["fp"], "good": False},
        {"key": "fn", "label": "Under-performed, missed", "n": conf["fn"], "good": False},
        {"key": "tp", "label": "Under-performed, caught", "n": conf["tp"], "good": True},
    ], total


METRIC_NAMES = [
    ("accuracy", "Accuracy", "Share of all predictions that were right."),
    ("precision", "Precision", "Of the students flagged, the share who really under-performed."),
    ("recall", "Recall", "Of the students who under-performed, the share the model caught."),
    ("specificity", "Specificity", "Of the students who passed, the share correctly left alone."),
    ("f1", "F1-score", "Balance of precision and recall."),
    ("roc_auc", "ROC AUC", "How well the two groups are separated across all thresholds."),
    ("pr_auc", "PR AUC", "The same, focused on the smaller under-performing group."),
]


def _report(kind):
    """Shape one model's training report for the page."""
    metrics = predictor.load_metrics(kind)
    if not metrics:
        return None, []
    pct = lambda v: round(v * 100, 1)
    models = []
    for name, res in metrics["models"].items():
        cells, total = _matrix(res["confusion"])
        for c in cells:
            c["pct"] = round(c["n"] / total * 100, 1)
        models.append({
            "name": name, "selected": name == metrics["selected"],
            "rows": [{"label": label, "hint": hint, "test": pct(res["test"][key]),
                      "validation": pct(res["validation"][key]), "train": pct(res["train"][key])}
                     for key, label, hint in METRIC_NAMES],
            "brier": res["test"]["brier"],
            "threshold_pct": round(res["threshold"] * 100),
            "cv_f1": {"mean": pct(res["cv"]["f1"]["mean"]), "std": pct(res["cv"]["f1"]["std"])},
            "cells": cells,
            "timing": res.get("timing"),
            "test": {k: pct(v) for k, v in res["test"].items()},
            "train": {k: pct(v) for k, v in res["train"].items()},
            "settings": ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in res["params"].items()),
        })
    models.sort(key=lambda m: not m["selected"])
    for item in metrics["importance"]:
        item["pct"] = round(item["share"] * 100)
    for t in metrics["hypothesis"]["indicators"]:
        t["p_text"] = "< 0.001" if t["p_value"] < 0.001 else f"{t['p_value']:.3f}"
    data = metrics["data"]
    metrics["baseline_pct"] = pct(metrics["baseline"]["accuracy"])
    metrics["threshold_pct"] = round(metrics["threshold"] * 100)
    data["under_pct"] = pct(data["under_perform_share"])
    data["parts"] = [
        {"name": "Training", "rows": data["train_rows"], "pct": pct(data["split_shares"]["train"]),
         "under": pct(data["under_share"]["train"]), "use": "Teaches the models and tunes their settings"},
        {"name": "Validation", "rows": data["validation_rows"], "pct": pct(data["split_shares"]["validation"]),
         "under": pct(data["under_share"]["validation"]), "use": "Calibrates, sets the threshold, chooses the model"},
        {"name": "Testing", "rows": data["test_rows"], "pct": pct(data["split_shares"]["test"]),
         "under": pct(data["under_share"]["test"]), "use": "Final figures only, never used to choose anything"},
    ]
    perm = metrics["hypothesis"]["permutation"]
    perm["score_pct"], perm["shuffled_pct"] = pct(perm["score"]), pct(perm["shuffled_mean"])
    curve = metrics.get("learning_curve") or []
    for i, row in enumerate(curve):  # points for a 300 x 120 chart, PR AUC from 50% to 100%
        row["train_pct"], row["cv_pct"] = pct(row["train"]), pct(row["cv"])
        row["x"] = round(34 + 256 * i / max(len(curve) - 1, 1), 1)
        row["y_train"] = round(100 - (max(row["train_pct"], 50) - 50) / 50 * 90, 1)
        row["y_cv"] = round(100 - (max(row["cv_pct"], 50) - 50) / 50 * 90, 1)
    metrics["curve_train"] = " ".join(f"{r['x']},{r['y_train']}" for r in curve)
    metrics["curve_cv"] = " ".join(f"{r['x']},{r['y_cv']}" for r in curve)
    tuning = []
    for name, t in (metrics.get("tuning") or {}).items():
        tuning.append({"name": name, "combinations": t["combinations"],
                       "settings": ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in t["chosen_params"].items()),
                       "worst_pct": pct(t["worst_cv_score"]), "best_pct": pct(t["best_cv_score"])})
    metrics["tuning_rows"] = tuning
    cal = metrics["calibration"]
    cal["flag_pct"], cal["high_pct"] = round(cal["flag_from"] * 100), round(cal["high_from"] * 100)
    for row in cal["reliability"]:
        row["predicted_pct"], row["observed_pct"] = pct(row["predicted"]), pct(row["observed"])
    for row in cal["bands"]:
        row["observed_pct"] = None if row["observed"] is None else pct(row["observed"])
    return metrics, models


@login_required
def model_report(request):
    kind = request.GET.get("kind")
    if kind not in pipeline.KINDS:
        kind = pipeline.SEMESTER
    metrics, models = _report(kind)
    return render(request, "core/model.html", {
        "metrics": metrics, "models": models, "form": TrainingUploadForm(initial={"kind": kind}),
        "kind": kind,
        "kinds": [{"key": k, "label": v["label"], "target": v["target"]} for k, v in pipeline.KINDS.items()],
        "definition": pipeline.KINDS[kind],
    })


@admin_required
@require_POST
def model_retrain(request):
    form = TrainingUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.error(request, "Choose which model to retrain and, if you have one, a CSV file.")
        return redirect("model_report")
    kind = form.cleaned_data["kind"]
    upload = form.cleaned_data.get("file")
    back = f"{reverse('model_report')}?kind={kind}"
    # Retraining from the browser reuses the tuned settings of the deployed
    # model. The full grid search runs from the command line (train_model).
    quick = {"tune_models": False, "params": {}}
    if predictor.model_ready(kind):
        quick["params"] = predictor.load_bundle(kind).get("params") or {}
    try:
        if upload:
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                for chunk in upload.chunks():
                    tmp.write(chunk)
                tmp_path = Path(tmp.name)
            try:
                metrics = pipeline.train(kind, tmp_path, permutations=30, **quick)
                # Only a file that trained successfully replaces the dataset.
                pipeline.data_path(kind).write_bytes(tmp_path.read_bytes())
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            metrics = pipeline.train(kind, permutations=30, **quick)
    except pipeline.DatasetError as exc:
        messages.error(request, f"The model was not retrained. {exc}")
        return redirect(back)
    acc = metrics["models"][metrics["selected"]]["test"]["accuracy"] * 100
    messages.success(
        request, f"Retrained the '{metrics['kind_label']}' model on {metrics['data']['rows_used']:,} "
                 f"records. {metrics['selected']} is deployed at {acc:.1f}% test accuracy.")
    return redirect(back)


@admin_required
def user_list(request):
    form = UserCreateForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        messages.success(request, f"Created the account {user.username}.")
        return redirect("user_list")
    users = User.objects.annotate(
        n_records=Count("records_entered", distinct=True),
        n_predictions=Count("predictions_requested", distinct=True)).order_by("username")
    return render(request, "core/users.html", {"users": users, "form": form})


@admin_required
def user_edit(request, pk):
    account = get_object_or_404(User, pk=pk)
    form = UserEditForm(request.POST or None, instance=account)
    if request.method == "POST" and form.is_valid():
        is_self = account.pk == request.user.pk
        if is_self and (not form.cleaned_data["is_active"]
                        or form.cleaned_data["role"] != User.ADMIN):
            form.add_error(None, "You cannot deactivate your own account or remove your own "
                                 "administrator role. Ask another administrator to do it.")
        else:
            form.save()
            if is_self and form.cleaned_data.get("new_password"):
                update_session_auth_hash(request, account)
            messages.success(request, f"Saved changes to {account.username}.")
            return redirect("user_list")
    return render(request, "core/user_edit.html", {"form": form, "account": account})


@login_required
def own_password(request):
    form = OwnPasswordForm(request.user, request.POST or None)
    if request.method == "POST" and form.is_valid():
        request.user.set_password(form.cleaned_data["new_password"])
        request.user.save()
        update_session_auth_hash(request, request.user)
        messages.success(request, "Changed your password.")
        return redirect("dashboard")
    return render(request, "core/password.html", {"form": form})
