"""Model selection and evaluation, in two separate steps (run with PYTHONPATH=src):

  python -m p02.experiment develop   validation periods, then selection.json with frozen thresholds
  python -m p02.experiment final     scores the final period once; refuses to run a second time
"""

import json
import sys
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

from . import paths, registry
from .data import START, load_source
from .evaluation import best_threshold, bootstrap, choose_family, evaluate
from .models import FAMILIES, PROTOCOL, SEED, degree_rule_scores, dummy_scores, fit, grid
from .features import build_audit_table, build_features
from .splits import build_splits

OUT = paths.RUNS / "evaluation"
DEVELOPMENT = PROTOCOL["splits"]["development"]
EXTRA_SEEDS = PROTOCOL["seeds"]["stability_on_validation_only"]
FROZEN_PROTOCOL = "705ba36e0be96a432b0c381fda076a74aab050bd6af6b7bbc9c02577ed43da22"
RULE = "degree_rule"


class Dataset:
    def __init__(self):
        if paths.sha256(paths.PROTOCOL.read_bytes()) != FROZEN_PROTOCOL:
            raise ValueError("evaluation protocol differs from the approved version 1.0")
        source = load_source()
        self.features, self.audit, self.splits = build_features(source), build_audit_table(source), build_splits(source)
        self.y = source.set_index("record_id")["Y"]
        self.start = source.set_index("record_id")[START]

    def records(self, window, role, exclude=()):
        roles = self.splits[window]
        return roles.index[(roles == role) & ~roles.index.isin(exclude)]

    def fit(self, family, params, feature_set, records, seed=SEED):
        return fit(family, params, feature_set, self.features.loc[records], self.y[records], self.start[records], seed)


def write_json(name, content):
    data = (json.dumps(content, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (OUT / name).write_bytes(data)
    return paths.sha256(data)


def write_csv(name, frame):
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def log(message):
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC  {message}"
    print(line)
    with open(OUT / "run_log.txt", "a", encoding="utf-8") as file:
        file.write(line + "\n")


def label(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


# ------------------------------------------------------------------ develop
def validation_job(data, feature_set, family, params, window, seed):
    model = data.fit(family, params, feature_set, data.records(window, "train"), seed)
    records = data.records(window, "evaluate")
    return pd.DataFrame({"feature_set": feature_set, "family": family, "params": label(params), "seed": seed,
                         "window": window, "record_id": records, "score": model.score(data.features.loc[records]),
                         "fit_seconds": model.fit_seconds})


def summarise(data, predictions):
    """AP per window for every configuration: on decision records, and on all validation records."""
    known = data.records("final", "train")
    rows = []
    keys = ["feature_set", "family", "params", "seed", "window"]
    for key, group in predictions.groupby(keys, sort=False):
        decision = group[group["record_id"].isin(known)]
        rows.append({
            **dict(zip(keys, key)), "records": len(decision),
            "ap": evaluate(data.y[decision["record_id"]], decision["score"], 0.5)["ap"],
            "roc_auc": evaluate(data.y[decision["record_id"]], decision["score"], 0.5)["roc_auc"],
            "ap_all_records": evaluate(data.y[group["record_id"]], group["score"], 0.5)["ap"],
            "fit_seconds": group["fit_seconds"].iloc[0]})
    return pd.DataFrame(rows)


def select(data, predictions):
    """Apply the protocol's selection and threshold rules to the main-seed validation predictions."""
    main = predictions[predictions["seed"] == SEED]
    scores = summarise(data, main).groupby(["feature_set", "family", "params"], sort=False)["ap"].mean()
    known = data.records("final", "train")
    selection = {}
    for feature_set in registry.FEATURE_SETS:
        best = {}
        for family in FAMILIES:
            values = scores[feature_set, family]
            chosen = next(p for p in grid(family) if label(p) == values.idxmax())
            best[family] = {"params": chosen, "mean_validation_ap": float(values.max())}
        family = choose_family({f: b["mean_validation_ap"] for f, b in best.items()})
        pooled = main[(main["feature_set"] == feature_set) & (main["family"] == family)
                      & (main["params"] == label(best[family]["params"])) & main["record_id"].isin(known)]
        threshold = best_threshold(data.y[pooled["record_id"]], pooled["score"])
        selection[feature_set] = {
            "family": family, **best[family], "threshold": threshold, "threshold_records": len(pooled),
            "pooled_validation": evaluate(data.y[pooled["record_id"]], pooled["score"], threshold),
            "best_of_each_family": best}
    return selection


def develop():
    if (OUT / "selection.json").exists():
        raise SystemExit("selection.json exists: selection is already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    log("develop: start")
    data = Dataset()
    jobs = [(s, f, p, w, SEED) for s in registry.FEATURE_SETS for f in FAMILIES for p in grid(f) for w in DEVELOPMENT]
    # Longest fits first keeps the four workers busy; the saved order is the protocol's.
    order = sorted(range(len(jobs)), key=lambda i: (FAMILIES.index(jobs[i][1]), jobs[i][3]), reverse=True)
    done = joblib.Parallel(n_jobs=4)(joblib.delayed(validation_job)(data, *jobs[i]) for i in order)
    predictions = pd.concat([part for _, part in sorted(zip(order, done), key=lambda pair: pair[0])])

    selection = select(data, predictions)
    digest = write_json("selection.json", {"protocol_sha256": FROZEN_PROTOCOL, "selected": selection})
    log(f"develop: {len(jobs)} fits; selection frozen, sha256 {digest}")

    # Seed stability of the best configuration of each seeded family. Reported, never used to choose.
    jobs = [(s, f, selection[s]["best_of_each_family"][f]["params"], w, seed) for s in registry.FEATURE_SETS
            for f in FAMILIES[1:] for w in DEVELOPMENT for seed in EXTRA_SEEDS]
    extra = pd.concat(joblib.Parallel(n_jobs=4)(joblib.delayed(validation_job)(data, *job) for job in jobs))
    predictions = pd.concat([predictions, extra])
    write_csv("validation_predictions.csv", predictions.drop(columns="fit_seconds"))
    write_csv("validation_results.csv", summarise(data, predictions))

    known, baselines = data.records("final", "train"), []
    for window in DEVELOPMENT:
        records = data.records(window, "evaluate")
        records = records[records.isin(known)]
        y = data.y[records]
        rate = data.y[data.records(window, "train")].mean()
        rule = degree_rule_scores(data.features.loc[records])
        baselines += [{"window": window, "system": "dummy", **evaluate(y, dummy_scores(data.y[data.records(window, "train")], len(y)), rate)},
                      {"window": window, "system": RULE, **evaluate(y, rule, 1.0)}]
    write_csv("validation_baselines.csv", pd.DataFrame(baselines))
    log("develop: end")


# ------------------------------------------------------------------ final
def score_window(data, selection, window, exclude=()):
    """Refit each selected configuration on the window's training records and score the window."""
    train, records = data.records(window, "train", exclude), data.records(window, "evaluate", exclude)
    y_train, inputs = data.y[train], data.features.loc[records]
    models, systems, seconds = {}, {}, {}
    for feature_set, chosen in selection.items():
        model = data.fit(chosen["family"], chosen["params"], feature_set, train)
        began = time.perf_counter()
        scores = model.score(inputs)
        seconds[feature_set] = {"fit": model.fit_seconds, "predict": time.perf_counter() - began}
        models[feature_set], systems[feature_set] = model, (scores, chosen["threshold"])
    systems["dummy"] = (dummy_scores(y_train, len(records)), float(y_train.mean()))
    systems[RULE] = (degree_rule_scores(inputs), 1.0)
    return records, models, systems, seconds


def slice_results(data, records, systems):
    minimum, rows = PROTOCOL["slices"]["minimum"], []
    for column in PROTOCOL["slices"]["columns"]:
        values = data.audit.loc[records, column]
        for value in sorted(values.dropna().unique(), key=str):
            mask = (values == value).to_numpy()
            y = data.y[records][mask]
            enough = (len(y) >= minimum["records"] and y.sum() >= minimum["positives"]
                      and (1 - y).sum() >= minimum["negatives"])
            for name, (scores, threshold) in systems.items():
                if name == "dummy" or not enough:
                    continue
                rows.append({"column": column, "value": value, "system": name, **evaluate(y, scores[mask], threshold)})
    return pd.DataFrame(rows)


def final():
    if (OUT / "final_results.json").exists():
        raise SystemExit("final_results.json exists: the final period has already been scored")
    selection_bytes = (OUT / "selection.json").read_bytes()
    selection = json.loads(selection_bytes)["selected"]
    log(f"final: start, selection sha256 {paths.sha256(selection_bytes)}")
    data = Dataset()
    f1, f2, f3 = registry.FEATURE_SETS
    pairs = [(f1, "dummy"), (f2, f1), (f3, f2), (f3, f1), (f3, RULE)]

    records, models, systems, seconds = score_window(data, selection, "final")
    y, cohorts = data.y[records], data.audit.loc[records, "cohort_id"]
    intervals, differences = bootstrap(y, cohorts, systems, pairs)

    conflicted = data.audit.index[data.audit["identical_except_y"] == 1]
    kept, _, sensitivity, _ = score_window(data, selection, "final", exclude=conflicted)

    predictions = pd.DataFrame({"record_id": records, "y": y.to_numpy(),
                                **{name: scores for name, (scores, _) in systems.items()}})
    write_csv("final_predictions.csv", predictions)
    write_csv("final_slices.csv", slice_results(data, records, systems))
    (OUT / "models").mkdir(exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, OUT / "models" / f"{name}.joblib", compress=3)
    digest = write_json("final_results.json", {
        "name": PROTOCOL["splits"]["final_period_name"],
        "selection_sha256": paths.sha256(selection_bytes),
        "results": {name: {"threshold": t, **evaluate(y, s, t), "interval_95": intervals[name],
                           **({"seconds": seconds[name]} if name in seconds else {})}
                    for name, (s, t) in systems.items()},
        "paired_differences": differences,
        "sensitivity_without_identical_except_y": {
            "excluded_from_training": len(data.records("final", "train")) - len(data.records("final", "train", conflicted)),
            "excluded_from_evaluation": len(records) - len(kept),
            "results": {name: evaluate(data.y[kept], s, t) for name, (s, t) in sensitivity.items()}},
    })
    log(f"final: scored once, results sha256 {digest}")


if __name__ == "__main__":
    {"develop": develop, "final": final}[sys.argv[1]]()
