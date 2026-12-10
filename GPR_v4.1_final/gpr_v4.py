"""PNAS v4.1 CLI. Configuration and model math live beside this file."""
import argparse
import datetime
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from gpr_model import A_TIP, CONFIG, GP, Mean, M_of, N_RESTART_CV, SwitchGP, build, build_inputs


HERE = Path(__file__).resolve().parent
TARGET = "target_pull_off_four_tip_mN"
GROUP = "split_group"
TEST_PARENTS = set(CONFIG["test_parents"])
INPUT_COLS = [
    "sample_id", "parent_id", "tip_height_um", "preload_total_mN",
    "physical_retract_speed_um_s", "nontip_down_mean_um",
    "contact_fraction_reference_surface", "tip_closed_node_fraction",
    "nontip_closed_node_fraction",
]
CSV_FILES = {
    "GPR data": "pnas_gpr_data.csv",
    "Parent features": "pnas_parent_features.csv",
    "Source QA": "pnas_source_qa.csv",
}
LEDGER_FIELDS = [
    "sample_id", "parent_id", "registered_at", "train_sha1", "n_train", "A_bar",
    "gp_used", "gap_flag", "pred_mN", "lo95_mN", "hi95_mN", "log_sd",
    "observed_mN", "ratio", "in95", "z",
]


def find_data():
    workbook = HERE / CONFIG["data_file"]
    if workbook.is_file():
        return workbook
    if all((HERE / name).is_file() for name in CSV_FILES.values()):
        return HERE / CSV_FILES["GPR data"]
    raise FileNotFoundError(f"Training data not found: {workbook}")


def read_sheet(path, sheet):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet)
    return pd.read_csv(path.parent / CSV_FILES[sheet], encoding="utf-8-sig")


def data_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def tier_mult(verdict, approval):
    quality = CONFIG["quality"]
    raw = str(verdict).upper()
    approval = str(approval).upper()
    if "APPROVED" in approval or "ACCEPTED" in approval:
        return quality["user_approved_multiplier"], "USER_OK"
    for label, weight in quality["verdict_multipliers"].items():
        if raw.startswith(label):
            return weight, label
    return quality["default_multiplier"], "OTHER"


def load_tables(path):
    samples = read_sheet(path, "GPR data")
    parents = read_sheet(path, "Parent features")
    quality = read_sheet(path, "Source QA")
    geometry_columns = [
        "parent_id", "contact_fraction_reference_surface", "tip_closed_node_fraction",
        "nontip_closed_node_fraction",
    ]
    samples = samples.merge(parents[geometry_columns], left_on=GROUP, right_on="parent_id",
                            how="left", validate="many_to_one")
    return samples.merge(quality[["sample_id", "raw_verdict", "user_approval_status"]],
                         on="sample_id", how="left", validate="one_to_one")


def load_train(path, verbose=True):
    data = load_tables(path)
    test = data[GROUP].isin(TEST_PARENTS)
    train = data.loc[~test & data[TARGET].notna()].copy()
    tiers = [tier_mult(row.raw_verdict, row.user_approval_status) for row in train.itertuples()]
    train["sn_mult"] = [weight for weight, _ in tiers]
    train["tier"] = [tier for _, tier in tiers]
    if train.empty or not np.isfinite(train[TARGET]).all() or (train[TARGET] <= 0).any():
        raise ValueError("Training requires positive, finite four-tip force labels.")
    if verbose:
        print(f"[data] {Path(path).name} sha1 {data_hash(path)}")
        print(f"       Training: {train[GROUP].nunique()} parents, {len(train)} rows. Held out: {test.sum()} rows.")
        print(f"       QA tiers: {train['tier'].value_counts().to_dict()}")
    return train


def load_test_inputs(path):
    table = load_tables(path)
    return table.loc[table[GROUP].isin(TEST_PARENTS)].drop(
        columns=[TARGET, "target_pull_off_one_tip_mN", "label_status"])


def prediction_frame(model, data):
    X, M = build_inputs(data)
    if not np.isfinite(X).all() or not np.isfinite(M).all():
        raise ValueError("Inputs must be finite and retract speeds must be positive.")
    force, log_sd, branch, gap = model.predict(X, M)
    return pd.DataFrame(dict(
        sample_id=data["sample_id"].to_numpy(), pred_mN=force, log_sd=log_sd, gp_used=branch, gap_flag=gap,
        lo95_mN=force*np.exp(-1.96*log_sd), hi95_mN=force*np.exp(1.96*log_sd),
    ))


def fit_model(train):
    X, force, _, noise = build(train)
    return SwitchGP(X, M_of(train, X), force, noise)


def train_and_report(path, train, model, output):
    X, force, parents, noise = build(train)
    M = M_of(train, X)
    folds = []
    for parent in np.unique(parents):
        held = parents == parent
        fold = SwitchGP(X[~held], M[~held], force[~held], noise[~held], N_RESTART_CV)
        rows = prediction_frame(fold, train.loc[held])
        rows["parent"] = parent
        rows["A_bar"] = M[held, 0]
        rows["obs_mN"] = force[held]
        folds.append(rows)
    scores = pd.concat(folds).set_index("sample_id").loc[train["sample_id"]].reset_index()
    scores = scores[["sample_id", "parent", "A_bar", "obs_mN", "pred_mN", "lo95_mN",
                     "hi95_mN", "log_sd", "gp_used", "gap_flag"]]
    error = np.log(scores["pred_mN"]/scores["obs_mN"])
    coverage = scores["obs_mN"].between(scores["lo95_mN"], scores["hi95_mN"])
    print(f"[LOPO] exp(log RMSE): {np.exp(np.sqrt(np.mean(error**2))):.3f}x")
    print(f"       95% interval coverage: {coverage.mean():.1%} | GapGuard: {scores['gap_flag'].sum()} rows")
    for branch, group in scores.groupby("gp_used"):
        fold_error = np.exp(np.sqrt(np.mean(error.loc[group.index]**2)))
        print(f"       {branch}: {fold_error:.3f}x, coverage {coverage.loc[group.index].mean():.1%}")
    scores.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"       Saved {output}")

    truth = load_tables(path).set_index("sample_id")[TARGET]
    test = load_test_inputs(path)
    if test.empty:
        return
    print("[seen test] Historical holdout, scored against available workbook labels")
    for row in prediction_frame(model, test).itertuples():
        observed = truth.loc[row.sample_id]
        observed_text = f"{observed:.6g} mN" if pd.notna(observed) else "missing"
        print(f"  {row.sample_id}  {row.gp_used:>3s}  predicted {row.pred_mN:.6g} mN  FE {observed_text}")


def read_ledger(path):
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_FIELDS)
    return pd.read_csv(path, dtype={"sample_id": str, "parent_id": str, "train_sha1": str})


def write_ledger(path, table):
    temp = path.with_suffix(path.suffix+".tmp")
    table.reindex(columns=LEDGER_FIELDS).to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def register_new(data_path, train, model, input_file, ledger_path):
    pending = pd.read_csv(input_file, encoding="utf-8-sig")
    if TARGET in pending.columns:
        raise ValueError("Prediction input must omit force labels.")
    forbidden = set(pending["parent_id"]) & (TEST_PARENTS | set(train[GROUP]))
    if forbidden:
        raise ValueError(f"Parents already in the model protocol: {sorted(forbidden)}")
    if not pending["sample_id"].is_unique:
        raise ValueError("Duplicate sample_id in prediction inputs.")
    ledger = read_ledger(ledger_path)
    pending = pending.loc[~pending["sample_id"].isin(ledger["sample_id"])]
    if pending.empty:
        print("All requested predictions are already registered.")
        return
    if pending[INPUT_COLS].isna().any().any():
        raise ValueError("Fill the missing input features before registering predictions.")
    rows = prediction_frame(model, pending)
    rows["parent_id"] = pending["parent_id"].to_numpy()
    rows["A_bar"] = pending["contact_fraction_reference_surface"].to_numpy()
    rows["registered_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    rows["train_sha1"] = data_hash(data_path)
    rows["n_train"] = len(train)
    write_ledger(ledger_path, rows if ledger.empty else pd.concat([ledger, rows], ignore_index=True))
    print(f"Registered {len(rows)} predictions in {ledger_path}")


def evaluate_new(truth_path, ledger_path):
    ledger = read_ledger(ledger_path)
    if ledger.empty:
        raise ValueError("Register predictions before scoring.")
    truth = pd.read_csv(truth_path, encoding="utf-8-sig").set_index("sample_id")[TARGET]
    if not truth.index.is_unique:
        raise ValueError("Duplicate sample_id in the force truth table.")
    observed = ledger["sample_id"].map(truth)
    selected = ledger["observed_mN"].isna() & observed.notna()
    if not np.isfinite(observed[selected]).all() or (observed[selected] <= 0).any():
        raise ValueError("New scores require positive, finite four-tip force labels.")
    if not selected.any():
        print("No newly labeled predictions to score.")
        return
    ledger.loc[selected, "observed_mN"] = observed[selected]
    ledger.loc[selected, "ratio"] = ledger.loc[selected, "pred_mN"]/observed[selected]
    ledger["in95"] = ledger["in95"].astype(object)
    ledger.loc[selected, "in95"] = observed[selected].between(
        ledger.loc[selected, "lo95_mN"], ledger.loc[selected, "hi95_mN"])
    ledger.loc[selected, "z"] = np.log(observed[selected]/ledger.loc[selected, "pred_mN"])/ledger.loc[selected, "log_sd"]
    write_ledger(ledger_path, ledger)
    print(f"Scored {selected.sum()} registered predictions in {ledger_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", nargs="?", default="train", choices=["train", "predict", "register-new", "evaluate-new"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--inputs", type=Path, default=HERE/"new_runs_inputs.csv")
    parser.add_argument("--truth", type=Path, default=HERE/"new_runs_truth.csv")
    parser.add_argument("--ledger", type=Path, default=HERE/"prediction_log_v4.csv")
    parser.add_argument("--lopo-output", type=Path, default=HERE/"lopo_v4.csv")
    for field in ("h", "v", "dmid", "A", "atip", "amid"):
        parser.add_argument("--"+field, type=float)
    args = parser.parse_args(argv)
    if args.cmd == "evaluate-new":
        evaluate_new(args.truth, args.ledger)
        return
    if args.cmd == "predict" and (any(getattr(args, k) is None for k in ("h", "v", "dmid", "A", "atip", "amid"))
                                  or args.v <= 0):
        parser.error("predict requires --h, --v (positive), --dmid, --A, --atip and --amid")
    path = args.data or find_data()
    train = load_train(path)
    model = fit_model(train)
    if args.cmd == "train":
        train_and_report(path, train, model, args.lopo_output)
    elif args.cmd == "register-new":
        register_new(path, train, model, args.inputs, args.ledger)
    else:
        inputs = pd.DataFrame([dict(sample_id="predict", tip_height_um=args.h,
            physical_retract_speed_um_s=args.v, nontip_down_mean_um=args.dmid,
            contact_fraction_reference_surface=args.A, tip_closed_node_fraction=args.atip,
            nontip_closed_node_fraction=args.amid)])
        result = prediction_frame(model, inputs).iloc[0]
        print(f"GP_{result.gp_used} {result.pred_mN:.6g} mN "
              f"[{result.lo95_mN:.6g}, {result.hi95_mN:.6g}] "
              f"GapGuard {'ON' if result.gap_flag else 'OFF'}")


if __name__ == "__main__":
    main()
