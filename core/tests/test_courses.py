"""One-course records: the same three indicators, for a single course."""
from django.urls import reverse

from core.models import AcademicRecord, Prediction
from core.services import records as record_service
from core.views import current_signals

from .base import AppTestCase
from .test_views import HEADER, csv_file

COURSE_HEADER = HEADER + ",course_code,course_title,course_unit"


def course_csv(*rows):
    from django.core.files.uploadedfile import SimpleUploadedFile
    return SimpleUploadedFile("c.csv", ("\n".join([COURSE_HEADER, *rows]) + "\n").encode(),
                              content_type="text/csv")


class CourseRecordTests(AppTestCase):
    def post(self, **extra):
        data = {"scope": "course", "session": "2026/2027", "semester": "First",
                "course_title": "Compiler Construction", "course_code": "com 412",
                "course_unit": "3", "ca_score": "28", "attendance_rate": "55",
                "previous_gpa": "2.10", "predict": "1"}
        data.update(extra)
        return self.client.post(reverse("record_create", args=[self.poly.pk]), data)

    def test_lecturer_enters_one_course_and_gets_a_prediction(self):
        self.as_lecturer()
        response = self.post()
        rec = AcademicRecord.objects.get()
        self.assertRedirects(response, reverse("record_detail", args=[rec.pk]))
        self.assertTrue(rec.is_course)
        self.assertEqual((rec.course_label, rec.course_unit), ("COM 412 Compiler Construction", 3))
        self.assertEqual(rec.prediction.risk_category, Prediction.HIGH)
        page = self.client.get(reverse("record_detail", args=[rec.pk]))
        self.assertContains(page, "COM 412 Compiler Construction")
        self.assertContains(page, "final score in the course is below 45%")
        self.assertTrue(rec.prediction.model_version.startswith("course-"))

    def test_course_name_is_required_for_a_course_record(self):
        self.as_lecturer()
        response = self.post(course_title="")
        self.assertEqual(response.status_code, 200)
        self.assertIn("course_title", response.context["form"].errors)
        self.assertEqual(AcademicRecord.objects.count(), 0)

    def test_whole_semester_record_drops_stray_course_details(self):
        self.as_lecturer()
        self.post(scope="semester")
        rec = AcademicRecord.objects.get()
        self.assertFalse(rec.is_course)
        self.assertEqual((rec.course_title, rec.course_code, rec.course_unit), ("", "", None))

    def test_save_and_add_another_keeps_the_semester_and_gpa(self):
        self.as_lecturer()
        data = {"another": "1"}
        response = self.post(**data)
        self.assertEqual(response.status_code, 302)
        self.assertIn("scope=course", response["Location"])
        form = self.client.get(response["Location"]).context["form"]
        self.assertEqual(form.initial["session"], "2026/2027")
        self.assertEqual(form.initial["previous_gpa"], "2.10")
        self.assertTrue(AcademicRecord.objects.get().has_prediction)

    def test_student_page_compares_courses_side_by_side(self):
        weak = AcademicRecord.objects.create(student=self.poly, session="2026/2027", semester="First",
            course_title="Compiler Construction", ca_score=25, attendance_rate=50, previous_gpa=2.0)
        strong = AcademicRecord.objects.create(student=self.poly, session="2026/2027", semester="First",
            course_title="Database Design", ca_score=85, attendance_rate=95, previous_gpa=2.0)
        for r in (weak, strong):
            record_service.store_prediction(r, self.lecturer)
        self.as_lecturer()
        page = self.client.get(reverse("student_detail", args=[self.poly.pk]))
        rows = page.context["course_rows"]
        self.assertEqual([r.course_title for r in rows], ["Compiler Construction", "Database Design"])
        self.assertEqual(page.context["course_flagged"], 1)
        # With no whole-semester record, the weakest course stands for the student.
        self.assertEqual(page.context["current"].record, weak)

    def test_whole_semester_signal_takes_precedence_over_courses(self):
        overall = self.record(ca=80, att=92, gpa=3.5)
        course = AcademicRecord.objects.create(student=self.poly, session="2025/2026", semester="First",
            course_title="Compiler Construction", ca_score=25, attendance_rate=50, previous_gpa=3.5)
        for r in (overall, course):
            record_service.store_prediction(r, self.lecturer)
        signals = current_signals(Prediction.objects.select_related("record").order_by("record__created_at", "id"))
        self.assertEqual(signals[self.poly.pk].record, overall)

    def test_history_filters_and_exports_course_records(self):
        record_service.store_prediction(self.record(), self.lecturer)
        course = AcademicRecord.objects.create(student=self.uni, session="2025/2026", semester="First",
            course_title="Probability Theory", course_code="STA 301", ca_score=40, attendance_rate=60,
            previous_gpa=2.5)
        record_service.store_prediction(course, self.lecturer)
        self.as_lecturer()
        only_courses = self.client.get(reverse("history"), {"scope": "course"})
        self.assertContains(only_courses, "STA 301 Probability Theory")
        self.assertNotContains(only_courses, self.poly.full_name)
        self.assertContains(self.client.get(reverse("history"), {"q": "probability"}), self.uni.full_name)
        export = self.client.get(reverse("history_export")).content.decode()
        self.assertIn("course_title", export.splitlines()[0])
        self.assertIn("Probability Theory", export)

    def test_import_takes_one_row_per_course(self):
        base = "F/HD/24/0000001,,,,,,,2026/2027,First"
        result = record_service.import_csv(course_csv(
            f"{base},62,88,3.1,,,",
            f"{base},18/30,92,3.1,com 412,Compiler Construction,3",
            f"{base},35,60,3.1,COM 413,Database Design,3",
            f"{base},35,60,3.1,COM 413,Database Design,3",       # repeated
            f"{base},50,70,3.1,COM 415,,3",                      # code without a name
            f"{base},50,70,3.1,COM 416,Networks,thirty",         # bad unit
        ), self.lecturer)
        self.assertEqual((result["imported"], result["courses"], result["duplicates"]), (3, 2, 1))
        self.assertEqual([e["line"] for e in result["errors"]], [6, 7])
        self.assertEqual(Prediction.objects.count(), 3)
        rec = AcademicRecord.objects.get(course_title="Compiler Construction")
        self.assertEqual((rec.course_code, float(rec.ca_score)), ("COM 412", 60.0))

    def test_old_files_without_course_columns_still_import(self):
        result = record_service.import_csv(
            csv_file("F/HD/24/0000001,,,,,,,2026/2027,First,62,88,3.1"), self.lecturer)
        self.assertEqual((result["imported"], result["courses"]), (1, 0))
