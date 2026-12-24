"""Read-only interpretation of the frozen models (run with PYTHONPATH=src):

  python -m p02.interpretation

Everything new is measured on the validation periods. The final period is not scored or analysed here.
`p02.experiment` does not save the validation-period models, so the approved configurations are refitted on
the same records and must reproduce the saved validation scores before anything is computed.
Outputs are aggregated: no record, student or cohort identifiers.
"""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from . import paths, registry
from .evaluation import confusion, evaluate
from .experiment import DEVELOPMENT, OUT as EVALUATION, Dataset, label
from .models import degree_rule_scores
from .preprocessing import select_inputs

OUT = paths.RUNS / "interpretation"
FROZEN_SELECTION = "48d404498cd4a1ce98a57170d563082aeff0fa654f1ce9d86e917a040a1e381d"
REPEATS = 20
BINS = 10
RESAMPLES = 300
INTERVALS = ("brier_skill", "slope", "intercept_at_slope_1")
MIN_RECORDS, MIN_CLASS = 30, 5
GROUPS = {
    "Program": ["program_days", "program_main_category", "program_sub_category", "program_technology_type",
                "program_skill_level", "program_presentation_method"],
    "Start month": ["start_month_sin", "start_month_cos"],
    "Prior history": ["prior_started_count", "prior_ongoing_count", "prior_same_category_count",
                      "prior_same_program_count", "days_since_last_start", "prior_finished_count",
                      "days_since_last_end", "prior_noncompletion_count", "prior_noncompletion_rate"],
    "Student profile": ["age", "degree_score_ratio", "education_level", "education_specialty", "college",
                        "degree_score_system", "employment_status", "job_type", "still_working"],
    "Completed degree": ["completed_degree"],
}
GROUP_OF = {feature: group for group, features in GROUPS.items() for feature in features}


def write_csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, lineterminator="\n")


def refit_validation_models(data, selection):
    """The approved configuration on each validation period's own training records, checked against the saved scores."""
    saved = pd.read_csv(EVALUATION / "validation_predictions.csv", float_precision="round_trip")
    known = data.records("final", "train")
    models, frames, worst = {}, [], 0.0
    for name, chosen in selection.items():
        rows = saved[(saved["feature_set"] == name) & (saved["family"] == chosen["family"])
                     & (saved["params"] == label(chosen["params"]))]
        for window in DEVELOPMENT:
            model = data.fit(chosen["family"], chosen["params"], name, data.records(window, "train"))
            expected = rows[rows["window"] == window].set_index("record_id")["score"]
            gap = float(np.abs(model.score(data.features.loc[expected.index]) - expected).max())
            if gap > 1e-9:
                raise ValueError(f"{name} {window}: refit differs from the saved scores by {gap}")
            worst = max(worst, gap)
            models[name, window] = model
            usable = expected[expected.index.isin(known)]
            frames.append(pd.DataFrame({"feature_set": name, "window": window, "record_id": usable.index,
                                        "score": usable.to_numpy()}))
    scores = pd.concat(frames, ignore_index=True)
    scores["y"] = data.y[scores["record_id"]].to_numpy()
    scores["flagged"] = scores["score"] >= scores["feature_set"].map(lambda n: selection[n]["threshold"])
    return models, scores, worst


# ------------------------------------------------------------------ coefficients and importance
def term_features(model):
    """Original feature behind each transformed column."""
    names = registry.feature_names(model.feature_set)
    longest_first = sorted(names, key=len, reverse=True)

    def owner(term):
        term = term.removeprefix("missingindicator_")
        return next(n for n in longest_first if term == n or term.startswith(n + "_"))
    return [owner(t) for t in model.preprocessor.get_feature_names_out()]


def coefficients(models, final_models, train):
    terms, contributions = [], []
    for name, model in final_models.items():
        names = model.preprocessor.get_feature_names_out()
        X = model.preprocessor.transform(select_inputs(train, name))
        owners, weights = np.array(term_features(model)), model.estimator.coef_[0]
        folds = [dict(zip(models[name, w].preprocessor.get_feature_names_out(), models[name, w].estimator.coef_[0]))
                 for w in DEVELOPMENT]
        for term, owner, weight, column in zip(names, owners, weights, X.to_numpy().T):
            seen = [f[term] for f in folds if term in f]
            terms.append({"feature_set": name, "group": GROUP_OF[owner], "feature": owner, "term": term,
                          "kind": "category" if owner in registry.feature_names(name, "categorical") else "numeric",
                          "coefficient": weight, "odds_ratio": np.exp(weight),
                          "training_records": int(column.sum()) if set(np.unique(column)) <= {0.0, 1.0} else len(column),
                          "validation_folds_with_term": len(seen),
                          "validation_folds_same_sign": sum(np.sign(v) == np.sign(weight) for v in seen)})
        per_term = X.to_numpy() * weights
        for owner in dict.fromkeys(owners):
            contributions.append({"feature_set": name, "group": GROUP_OF[owner], "feature": owner,
                                  "contribution_sd": per_term[:, owners == owner].sum(axis=1).std()})
    write_csv("coefficients.csv", terms)
    write_csv("contributions.csv", contributions)


def permutation(data, models, scores):
    """AP lost when a feature (or a whole group, moved together) is shuffled among one period's records."""
    def job(name, window, model):
        part, rows = scores[(scores["feature_set"] == name) & (scores["window"] == window)], []
        inputs, y = data.features.loc[part["record_id"]], part["y"].to_numpy()
        base = average_precision_score(y, part["score"])
        used = registry.feature_names(name)
        blocks = [("feature", f, [f]) for f in used]
        blocks += [("group", g, [f for f in fs if f in used]) for g, fs in GROUPS.items() if set(fs) & set(used)]
        for level, title, columns in blocks:
            rng, drops = np.random.default_rng(42), []
            for _ in range(REPEATS):
                shuffled = inputs.copy()
                moved = inputs[columns].iloc[rng.permutation(len(inputs))]
                for column in columns:
                    shuffled[column] = moved[column].array
                drops.append(base - average_precision_score(y, model.score(shuffled)))
            rows.append({"feature_set": name, "level": level, "name": title, "window": window,
                         "ap_drop": np.mean(drops), "ap_drop_sd": np.std(drops)})
        return rows

    done = joblib.Parallel(n_jobs=4)(joblib.delayed(job)(*key, model) for key, model in models.items())
    write_csv("permutation_importance.csv", [row for rows in done for row in rows])


# ------------------------------------------------------------------ errors
def pair_auc(part, cohort, within):
    """AUC over (Y=1, Y=0) pairs drawn from the same cohort, or from different cohorts."""
    positive, negative = part[part["y"] == 1], part[part["y"] == 0]
    difference = positive["score"].to_numpy()[:, None] - negative["score"].to_numpy()[None, :]
    same = cohort[positive.index].to_numpy()[:, None] == cohort[negative.index].to_numpy()[None, :]
    chosen = difference[same if within else ~same]
    return {"auc": float((chosen > 0).mean() + 0.5 * (chosen == 0).mean()), "pairs": int(chosen.size),
            "tied_pairs": float((chosen == 0).mean())}


def ranking_limits(data, scores):
    """How much of the ranking is between cohorts, and what a perfect cohort-level ranking could reach."""
    result = {}
    for name in scores["feature_set"].unique():
        part = scores[scores["feature_set"] == name].reset_index(drop=True)
        cohort = data.audit.loc[part["record_id"], "cohort_id"].reset_index(drop=True)
        returning = data.audit.loc[part["record_id"], "returning_student"].reset_index(drop=True).astype(int)
        by_window = {}
        for window, rows in part.groupby("window"):
            cohort_rate = rows["y"].groupby(cohort[rows.index]).transform("mean")
            new = rows[returning[rows.index] == 0]
            by_window[window] = {
                "records": len(rows), "cohorts": int(cohort[rows.index].nunique()),
                "ap": float(average_precision_score(rows["y"], rows["score"])),
                "auc_within_cohort": pair_auc(rows, cohort, True), "auc_between_cohorts": pair_auc(rows, cohort, False),
                "true_cohort_rate_ap": float(average_precision_score(rows["y"], cohort_rate)),
                "true_cohort_rate_auc": float(roc_auc_score(rows["y"], cohort_rate)),
                "new_students": len(new),
                "distinct_scores_per_cohort_new_students": float(
                    new["score"].round(12).groupby(cohort[new.index]).nunique().mean()),
            }
        result[name] = by_window
    return result


def cohort_spread(data):
    """Observed cohort rates against what chance alone would give, on the decision records."""
    known = data.records("final", "train")
    records = pd.Index(np.concatenate([data.records(w, "evaluate") for w in DEVELOPMENT]))
    records = records[records.isin(known)]
    table = data.y[records].groupby(data.audit.loc[records, "cohort_id"]).agg(["size", "mean"])
    table = table[table["size"] >= 10]
    overall = np.average(table["mean"], weights=table["size"])
    observed = np.average((table["mean"] - overall) ** 2, weights=table["size"])
    chance = np.average(overall * (1 - overall) / table["size"], weights=table["size"])
    return {"cohorts_with_10_or_more": len(table), "overall_rate": float(overall),
            "observed_sd": float(observed ** 0.5), "sd_expected_by_chance": float(chance ** 0.5),
            "rate_quartiles": [float(v) for v in np.percentile(table["mean"], [25, 50, 75])],
            "cohorts_below_5_percent": int((table["mean"] < .05).sum()),
            "cohorts_above_30_percent": int((table["mean"] > .30).sum())}


def slices(data, scores):
    """Aggregated errors by period, student history, delivery, duration, category and degree."""
    features, audit = data.features, data.audit
    days = pd.cut(features["program_days"], [0, 5, 12, 30, 60, 10 ** 6],
                  labels=["1-5 days", "6-12 days", "13-30 days", "31-60 days", "61+ days"]).astype(str)
    dimensions = {
        "Student history": audit["returning_student"].astype(int).map({0: "New student", 1: "Returning student"}),
        "Delivery": features["program_presentation_method"].map({"حضوري": "In person", "عن بعد": "Remote"}),
        "Duration": days,
        "Program category": features["program_main_category"],
        "Completed degree": features["completed_degree"].map({"لا": "No degree", "نعم": "Degree completed"}),
    }
    rows = []

    def add(name, dimension, value, part):
        y1 = int(part["y"].sum())
        if len(part) < MIN_RECORDS or min(y1, len(part) - y1) < MIN_CLASS:
            return
        c = confusion(part["y"], part["flagged"])
        both = part["score"].nunique() > 1
        rows.append({"feature_set": name, "dimension": dimension, "value": value, "records": len(part), "y1": y1,
                     "rate": y1 / len(part), "mean_score": part["score"].mean(), **c,
                     "precision": c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None,
                     "recall": c["tp"] / y1, "f1": 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]),
                     "share_flagged": part["flagged"].mean(),
                     "ap": average_precision_score(part["y"], part["score"]),
                     "auc": roc_auc_score(part["y"], part["score"]) if both else 0.5})

    for name, part in scores.groupby("feature_set", sort=False):
        add(name, "All", "All validation", part)
        for window, rows_ in part.groupby("window"):
            add(name, "Period", window, rows_)
        for dimension, values in dimensions.items():
            value = values.reindex(part["record_id"]).to_numpy()
            for v in sorted(pd.unique(value[pd.notna(value)])):
                add(name, dimension, v, part[value == v])
    write_csv("validation_slices.csv", rows)


# ------------------------------------------------------------------ completed degree
def degree_value(data, scores, models, threshold):
    f2 = scores[scores["feature_set"] == "F2_profile"].set_index("record_id")
    f3 = scores[scores["feature_set"] == "F3_profile_degree"].set_index("record_id")
    y, no_degree = f3["y"], pd.Series(degree_rule_scores(data.features.loc[f3.index]), f3.index).astype(bool)
    by_window = {}
    for window in DEVELOPMENT:
        rows = f3.index[f3["window"] == window]
        by_window[window] = {
            "f2_ap": evaluate(y[rows], f2.loc[rows, "score"], .5)["ap"],
            "f3_ap": evaluate(y[rows], f3.loc[rows, "score"], .5)["ap"],
            "rule_ap": evaluate(y[rows], no_degree[rows].astype(float), .5)["ap"],
            "rate_no_degree": float(y[rows][no_degree[rows]].mean()),
            "rate_degree": float(y[rows][~no_degree[rows]].mean()),
            "share_no_degree": float(no_degree[rows].mean())}
    flagged = f3["flagged"]

    def split(mask):
        part = f3[mask]
        c = confusion(part["y"], part["flagged"])
        return {"records": len(part), "y1": int(part["y"].sum()), **c,
                "auc_f3": float(roc_auc_score(part["y"], part["score"])),
                "auc_f2": float(roc_auc_score(part["y"], f2.loc[part.index, "score"])),
                "ap_f3": float(average_precision_score(part["y"], part["score"]))}

    status, degree = data.features["employment_status"], data.features["completed_degree"]
    # What F3 loses if part of the "no degree" values were only written after the program: those values are
    # changed to "completed" for that share of non-completers. An assumption test, not evidence of leakage.
    late = []
    windows = f3["window"]
    for share in (0, .1, .25, .5, .75, 1):
        repeats = []
        for seed in range(1 if share in (0, 1) else REPEATS):
            rng = np.random.default_rng(seed)
            inputs = data.features.loc[f3.index].copy()
            candidates = f3.index[no_degree & (y == 1)]
            changed = rng.choice(candidates, int(round(share * len(candidates))), replace=False)
            inputs.loc[changed, "completed_degree"] = "نعم"
            score = pd.concat([pd.Series(models["F3_profile_degree", w].score(inputs[windows == w]),
                                         inputs.index[windows == w]) for w in DEVELOPMENT])
            c = confusion(y[score.index], score >= threshold)
            repeats.append((np.mean([average_precision_score(y[windows == w], score[windows[score.index] == w])
                                     for w in DEVELOPMENT]),
                            2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]), c["tp"] / (c["tp"] + c["fn"])))
        ap, f1, recall = np.mean(repeats, axis=0)
        late.append({"share_recorded_late": share, "mean_validation_ap": ap, "f1": f1, "recall": recall})
    write_csv("degree_timing_scenarios.csv", late)
    return {
        "by_window": by_window, "no_degree": split(no_degree), "degree": split(~no_degree),
        "agreement_with_rule": float((flagged == no_degree).mean()),
        "f3_flags_but_rule_does_not": int((flagged & ~no_degree).sum()),
        "rule_flags_but_f3_does_not": int((~flagged & no_degree).sum()),
        "y1_in_rule_flags_but_f3_does_not": int(y[~flagged & no_degree].sum()),
        "whole_file": {
            "graduate_without_degree": int(((status == "خريج") & (degree == "لا")).sum()),
            "student_with_degree": int(((status == "طالب") & (degree == "نعم")).sum()),
            "graduates": int((status == "خريج").sum()), "students": int((status == "طالب").sum())}}


# ------------------------------------------------------------------ calibration
def calibration_numbers(y, p):
    y, p = np.asarray(y), np.asarray(p)
    base = y.mean()
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(clipped / (1 - clipped))
    slope_fit = LogisticRegression(C=1e12, max_iter=1000).fit(x[:, None], y)
    # Intercept with the slope held at 1: the log-odds shift that makes the mean score equal the observed rate.
    low, high = -10.0, 10.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if (1 / (1 + np.exp(-x - middle))).mean() < base else (low, middle)
    brier = float(((p - y) ** 2).mean())
    order = np.array_split(np.argsort(p, kind="stable"), BINS)
    return {"records": len(y), "observed_rate": float(base), "mean_score": float(p.mean()), "brier": brier,
            "brier_reference": float(base * (1 - base)), "brier_skill": float(1 - brier / (base * (1 - base))),
            "slope": float(slope_fit.coef_[0, 0]), "intercept_at_slope_1": (low + high) / 2,
            "ece": float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in order) / len(y))}


def calibration_interval(y, p, groups):
    """95% intervals from resampling whole cohorts."""
    members, rng, draws = [np.flatnonzero(groups == c) for c in np.unique(groups)], np.random.default_rng(42), []
    for _ in range(RESAMPLES):
        take = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        result = calibration_numbers(y[take], p[take])
        draws.append([result[k] for k in INTERVALS])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {f"{k}_{end}": v for k, a, b in zip(INTERVALS, low, high) for end, v in (("low", a), ("high", b))}


def calibration(data, scores):
    summary, bins, jobs = [], [], []
    cohorts = data.audit["cohort_id"]
    for name, part in scores.groupby("feature_set", sort=False):
        for window in ("all", *DEVELOPMENT):
            rows = part if window == "all" else part[part["window"] == window]
            entry = {"feature_set": name, "window": window, **calibration_numbers(rows["y"], rows["score"])}
            if window != "all":
                entry["training_rate"] = float(data.y[data.records(window, "train")].mean())
            jobs.append((rows["y"].to_numpy(), rows["score"].to_numpy(), cohorts[rows["record_id"]].to_numpy()))
            summary.append(entry)
        rank = np.ceil(rankdata(part["score"], method="average") / len(part) * BINS).astype(int)
        for b in range(1, BINS + 1):
            rows = part[rank == b]
            if len(rows) >= MIN_RECORDS:
                bins.append({"feature_set": name, "bin": b, "records": len(rows), "mean_score": rows["score"].mean(),
                             "observed_rate": rows["y"].mean()})
    intervals = joblib.Parallel(n_jobs=4)(joblib.delayed(calibration_interval)(*job) for job in jobs)
    write_csv("calibration_summary.csv", [{**entry, **i} for entry, i in zip(summary, intervals)])
    write_csv("calibration_bins.csv", bins)


def main():
    OUT.mkdir(exist_ok=True)
    raw = (EVALUATION / "selection.json").read_bytes()
    if paths.sha256(raw) != FROZEN_SELECTION:
        print("Note: this selection.json is not the approved one, so the numbers can differ from results/.")
    selection, data = json.loads(raw)["selected"], Dataset()
    models, scores, gap = refit_validation_models(data, selection)
    final_models = {name: joblib.load(EVALUATION / "models" / f"{name}.joblib") for name in selection}
    coefficients(models, final_models, data.features.loc[data.records("final", "train")])
    permutation(data, models, scores)
    slices(data, scores)
    analysis = {"largest_difference_from_saved_scores": gap, "decision_records": int(len(scores) / 3),
                "ranking": ranking_limits(data, scores), "cohort_spread": cohort_spread(data),
                "completed_degree": degree_value(data, scores, models,
                                                 selection["F3_profile_degree"]["threshold"])}
    calibration(data, scores)
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
