from django.core.management.base import BaseCommand, CommandError

from ml import pipeline


class Command(BaseCommand):
    help = ("Tune and train Random Forest and the Logistic Regression baseline for each "
            "prediction task (all courses together, one course), then deploy the better one.")

    def add_arguments(self, parser):
        parser.add_argument("--kind", choices=["all", *pipeline.KINDS], default="all",
                            help="Which model to train. Default: both.")
        parser.add_argument("--data", help="Path to a labelled CSV (needs --kind). "
                                           "Defaults to the bundled dataset.")
        parser.add_argument("--permutations", type=int, default=100)
        parser.add_argument("--no-tune", action="store_true", help="Skip the grid search.")

    def handle(self, *args, **opts):
        if opts["data"] and opts["kind"] == "all":
            raise CommandError("Say which model the file is for: --kind semester or --kind course.")
        kinds = list(pipeline.KINDS) if opts["kind"] == "all" else [opts["kind"]]
        self.stdout.write("Tuning and training. Allow a few minutes for 20,000 or more rows...")
        for kind in kinds:
            try:
                m = pipeline.train(kind, opts["data"], permutations=opts["permutations"],
                                   tune_models=not opts["no_tune"])
            except pipeline.DatasetError as exc:
                raise CommandError(str(exc))
            d = m["data"]
            self.stdout.write(self.style.MIGRATE_HEADING(f"{m['kind_label']}: {m['target_definition']}"))
            self.stdout.write(
                f"  Records: {d['rows_raw']:,} raw, {d['duplicates_removed']} duplicates and "
                f"{d['missing_removed']} incomplete removed, {d['rows_used']:,} used "
                f"({d['train_rows']:,} train / {d['test_rows']:,} test / "
                f"{d['validation_rows']:,} validation), {d['under_perform_share']:.1%} under-perform")
            for name, res in m["models"].items():
                t = res["test"]
                self.stdout.write(
                    f"  {name:<20} accuracy {t['accuracy']:.3f}  precision {t['precision']:.3f}  "
                    f"recall {t['recall']:.3f}  specificity {t['specificity']:.3f}  F1 {t['f1']:.3f}  "
                    f"PR AUC {t['pr_auc']:.3f}  Brier {t['brier']:.3f}  "
                    f"(validation F1 {res['validation']['f1']:.3f}, flag from {res['threshold']:.0%})")
            self.stdout.write(self.style.SUCCESS(f"  Deployed: {m['selected']}. {m['selection_reason']}"))
