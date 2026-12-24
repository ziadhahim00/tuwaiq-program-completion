"""Build the features, splits and data dictionary:  python -m p02.build   (run with PYTHONPATH=src)"""

import json

from . import paths, registry
from .data import END, RECORD, START, STUDENT, TARGET, load_source
from .features import build_audit_table, build_features
from .splits import WINDOWS, build_splits


def to_csv_bytes(frame):
    return frame.to_csv(lineterminator="\n").encode("utf-8")


def split_summary(df, splits):
    """Sizes only. No individual record."""
    indexed = df.set_index(RECORD)
    summary = {}
    for window, (opens, closes) in WINDOWS.items():
        entry = {"opens": opens, "closes_before": closes}
        for role in ("train", "embargo", "evaluate", "unused_future"):
            rows = indexed[splits[window] == role]
            entry[role] = {"records": len(rows), "y1": int(rows[TARGET].sum())}
            if role in ("train", "evaluate"):
                entry[role].update(first_start=str(rows[START].min().date()), last_start=str(rows[START].max().date()),
                                   last_end=str(rows[END].max().date()), cohorts=int(rows.groupby(["Program ID", START]).ngroups))
        train, evaluate = (indexed[splits[window] == r] for r in ("train", "evaluate"))
        entry["evaluate"]["records_of_students_in_train"] = int(evaluate[STUDENT].isin(train[STUDENT]).sum())
        entry["evaluate"]["records_of_programs_in_train"] = int(evaluate["Program ID"].isin(train["Program ID"]).sum())
        entry["evaluate"]["usable_for_decisions"] = int((splits.loc[evaluate.index, "final"] == "train").sum())
        summary[window] = entry
    return summary


def data_dictionary():
    lines = ["# Data dictionary", "",
             "Generated from `src/p02/registry.py`; do not edit by hand. Prediction moment: the day before the program starts.\n\nD1 to D10 are the design decisions listed in the [case study](CASE_STUDY.md#design-decisions).", "",
             "## Model features", "",
             "| Feature | Type | Sets | Source | Calculation | Availability | Risk |", "|---|---|---|---|---|---|---|"]
    for f in registry.FEATURES:
        sets = ", ".join(s.split("_")[0] for s in f["sets"])
        kind = "categorical" if f["kind"] == "categorical" else "numeric"
        lines.append(f"| `{f['name']}` | {kind} | {sets} | {f['source']} | {f['calculation']} | {f['availability']} | {f['risk']} |")
    lines += ["", "## Audit columns (never model inputs)", "",
              "| Column | Source | Use |", "|---|---|---|"]
    lines += [f"| `{name}` | {source} | slice analysis (D7) |" for name, source in registry.AUDIT_COLUMNS.items()]
    lines += ["| `returning_student` | prior_started_count > 0 | new / returning slice |",
              "| `cohort_id` | Program ID + Program Start Date | resampling unit for confidence intervals |",
              "| `identical_except_y` | all original columns | sensitivity analysis D10 (derived from conflicting Y) |",
              "| `y_conflict_same_program` | Y Conflict | tracing only (derived from Y) |",
              "", "## Excluded features", "", "| Feature | Reason |", "|---|---|"]
    lines += [f"| {name} | {reason} |" for name, reason in registry.EXCLUDED]
    return "\n".join(lines) + "\n"


def build_outputs():
    """All artifacts as bytes, keyed by path relative to the workspace."""
    df = load_source()
    splits = build_splits(df)
    outputs = {
        "artifacts/features.csv": to_csv_bytes(build_features(df)),
        "artifacts/target.csv": to_csv_bytes(df.set_index(RECORD)[[TARGET]]),
        "artifacts/audit.csv": to_csv_bytes(build_audit_table(df)),
        "artifacts/splits.csv": to_csv_bytes(splits),
        "artifacts/split_summary.json": (json.dumps(split_summary(df, splits), indent=2) + "\n").encode(),
        "artifacts/feature_sets.json": (json.dumps(
            {s: {k: registry.feature_names(s, k) for k in ("numeric", "categorical")} for s in registry.FEATURE_SETS},
            indent=2) + "\n").encode(),
        "docs/DATA_DICTIONARY.md": data_dictionary().encode("utf-8"),
    }
    manifest = {
        "source": {"file": paths.SOURCE.name, "sha256": paths.sha256(paths.SOURCE.read_bytes())},
        "protocol_sha256": paths.sha256(paths.PROTOCOL.read_bytes()),
        "outputs": {name: paths.sha256(content) for name, content in outputs.items()},
    }
    outputs["artifacts/manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return outputs


def main():
    for name, content in build_outputs().items():
        path = paths.DEV_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(f"{paths.sha256(content)[:16]}  {name}")


if __name__ == "__main__":
    main()
