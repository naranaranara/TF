"""Evaluate Hold rollouts, validate the GPR (gpr), or predict pull-off forces (force)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "main/core"))
import gpr as branch
import pgr as readout

from pgr import (
    design,
    graph_geometry,
    read_split,
    gpr_features,
    AREA,
    fe_contact,
    load_fold_model,
    rollout,
    digest,
    seed_all,
    write_json,
)

DATA = ROOT / "data_files/PNAS_dataset_v2"
RUN = ROOT / "runs/pgr"
REGIONS = ("region_tip", "region_middle")


def fit_heads(data, parents, positions):
    """Fit regional contact diagnostics using training parents only."""
    blocks = [[], []]
    for pid in parents:
        geo, truth, _ = fe_contact(data, pid)
        index, features = readout.node_features(geo, positions[pid], *readout.parent_design(pid))
        for block, region in zip(blocks, REGIONS):
            take = geo[region][index].astype(bool)
            block.append((features[take], truth[index[take]], np.full(take.sum(), 1 / len(index))))
    heads = []
    for block in blocks:
        x, y, w = [np.concatenate(col) for col in zip(*block)]
        heads.append(HistGradientBoostingClassifier(**readout.READOUT_PARAMS).fit(x, y, sample_weight=w))
    return heads


def features(geo, pos, h, p, heads):
    index, x = readout.node_features(geo, pos, h, p)
    closed = np.zeros(len(pos), bool)
    for head, region in zip(heads, REGIONS):
        take = geo[region][index].astype(bool)
        closed[index[take]] = head.predict_proba(x[take])[:, 1] >= readout.PROBABILITY_CUTOFF
    return gpr_features(geo, pos, closed)


def evaluate(run, fold, data, table, out, device, cache=None):
    split, fp = read_split(data, run / fold / "split.json")
    weights = run / fold / "best.pt"
    final = torch.load(weights, map_location="cpu", weights_only=True)
    if (final["epoch"] != readout.L_EPOCHS or final["smoke_only"] or final["split"] != split
            or split.get("rollout_end") != "hold" or final["data_fingerprint"] != fp
            or final["stage"] != "r15_joint_refiner"):
        raise ValueError("Expected a matching final 100-epoch Hold checkpoint.")
    epoch = str(final["epoch"])
    method = f"separate_{epoch}"
    protocol = dict(split=split, fingerprint=fp, weights={epoch: digest(weights)}, device=device)
    parents = split["train"] + split["test"]
    if cache:
        prev = json.loads((cache / "protocol.json").read_text())
        if (
            prev["fingerprint"] != fp
            or prev["split"] != split
            or prev["weights"].get(epoch) != protocol["weights"][epoch]
        ):
            raise ValueError("Cached rollouts do not match this dataset, fold or checkpoint.")
        with np.load(cache / "positions.npz", allow_pickle=False) as saved:
            positions = {pid: saved[f"{pid}_{epoch}"] for pid in parents}
        protocol["device"] = prev["device"]
    else:
        seed_all(final.get("seed", readout.SEED))
        positions = {}
        networks = {}
        for pid in parents:
            graphs, info = readout.load_case(data / "cases" / pid / "graphs_coarse.pt")
            radius = info["collision_radius_m"]
            if radius not in networks:
                net, stats = load_fold_model(run, fold, device, radius, checkpoint=final)
                networks[radius] = net, stats
            net, stats = networks[radius]
            positions[pid] = rollout(net, graphs, stats, radius)
        np.savez_compressed(out / "positions.npz", **{f"{p}_{epoch}": x for p, x in positions.items()})
    heads = fit_heads(data, split["train"], positions)
    df = branch.load_train(table, verbose=False)
    train = df[df.split_group.isin(split["train"])]
    gp, boundary = branch.fit_split(train, dataset=data)
    cases = []
    for pid in split["test"]:
        held = df[df.split_group == pid]
        if held.empty:
            raise ValueError(f"No force labels for {pid}")
        obs = held[branch.TARGET].to_numpy() * 1000
        geo, _, _ = fe_contact(data, pid)
        pos = positions[pid]
        feat = features(geo, pos, *readout.parent_design(pid), heads)
        feat[branch.COLLAPSE] = readout.tip_collapse_fraction(geo, pos)
        inputs = held[["preload_total_mN", "tip_height_um", "physical_retract_speed_um_s"]].assign(**feat)
        force, small = gp.predict(inputs)
        force *= 1000
        area = float(feat[AREA] * 100)
        fe_area = float(held[AREA].iloc[0] * 100)
        ape = 100 * abs(force / obs - 1)
        low = bool(branch.low_force(held)[0])
        result = dict(
            area_pct=area,
            area_error_pp=abs(area - fe_area),
            force_uN=force.tolist(),
            correct=bool(small[0] == low),
            mape=float(ape.mean()),
            ape_pct=ape.tolist(),
            mae_uN=float(np.mean(abs(force - obs))),
            features=feat,
        )
        effective, _ = gp.inputs(inputs)
        result["force_area_pct"] = 100 * float(effective[AREA].iloc[0])
        result["load_height_mN_per_um"] = float(branch.load_height(inputs)[0])
        result["geometry_checks"] = gp.diagnostics(inputs)
        cases.append(
            dict(
                parent=pid,
                samples=held.sample_id.tolist(),
                observed_uN=obs.tolist(),
                speeds=held.physical_retract_speed_um_s.tolist(),
                low=low,
                fe_area_pct=fe_area,
                methods={method: result},
            )
        )
    values = [c["methods"][method] for c in cases]
    summary = {k: float(np.mean([s[k] for s in values])) for k in ("area_error_pp", "mape", "mae_uN")}
    summary["correct"] = sum(s["correct"] for s in values)
    summary["parents"] = len(values)
    summary["review_parents"] = [
        c["parent"] for c in cases if any(c["methods"][method]["geometry_checks"].values())
    ]
    write_json(out / "protocol.json", protocol)
    write_json(
        out / "region_heads.json",
        dict(
            protocol=protocol,
            train_sample_ids=train.sample_id.tolist(),
            force_model=branch.TIP_MODEL,
            table_sha256=digest(table),
            boundary=boundary,
            cases=cases,
            summary={method: summary},
        ),
    )
    print(fold, summary)


def lopo():
    parser = argparse.ArgumentParser(description="Leave-one-parent-out validation of the v2 split GPR.")
    parser.add_argument("--data", type=Path, default=branch.TABLE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surfaces", type=Path, default=branch.SURFACES)
    args = parser.parse_args()
    data = branch.with_fe_state(branch.load_train(args.data, verbose=False), args.surfaces)
    rows = []
    for parent, held in data.groupby("split_group"):
        train = data[data.split_group != parent]
        model, info = branch.fit_split(train)
        pred, small = model.predict(held)
        obs = held[branch.TARGET].to_numpy()
        rows.append(
            dict(
                parent=parent,
                threshold=info,
                predicted_uN=(1000 * pred).tolist(),
                observed_uN=(1000 * obs).tolist(),
                low=bool(small[0]),
                mape=float(100 * np.mean(abs(pred / obs - 1))),
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        dict(table_sha256=digest(args.data), force_model=branch.TIP_MODEL, cases=rows,
             mape=float(np.mean([r["mape"] for r in rows]))),
    )


def force():
    """Use a trusted local model exported by train.py gpr on a new design."""
    import joblib
    import pandas as pd

    parser = argparse.ArgumentParser(description=force.__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--height", type=float, help="Tip height in um.")
    parser.add_argument("--preload", type=float, help="Total preload in mN.")
    parser.add_argument("--speed", type=float, nargs="+", required=True, help="Retraction speeds in um/s.")
    parser.add_argument("--down", type=float, help="Mean middle displacement at Hold end in um (positive down).")
    parser.add_argument("--collapse", type=float, help="Fractional reduction of tip relief, from PGR.")
    parser.add_argument("--graph", type=Path, help="Prepared trajectory for a PGR rollout.")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--fold", help="Trained PGR fold for --graph.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    payload = joblib.load(args.model)
    mode = payload.get("force_model")
    if mode != branch.TIP_MODEL:
        parser.error("Expected a tip_collapse model from train.py gpr.")
    fields = (args.height, args.preload, args.down, args.collapse)
    if args.graph:
        if not args.fold or any(x is not None for x in fields):
            parser.error("Use --graph with --fold and omit the manual design and deformation inputs.")
        graphs, info = readout.load_case(args.graph)
        radius = info["collision_radius_m"]
        net, stats = load_fold_model(args.run, args.fold, args.device, radius)
        pos = rollout(net, graphs, stats, radius)
        geo = graph_geometry(graphs[0])
        args.height, args.preload = design(graphs[0])
        args.down = readout.middle_down_um(geo, pos)
        args.collapse = readout.tip_collapse_fraction(geo, pos)
    elif args.fold or any(x is None for x in fields) or not np.isfinite(fields).all():
        parser.error("Supply finite --height, --preload, --down and --collapse, or use --graph with --fold.")
    if not np.isfinite(args.speed).all() or min(args.speed) <= 0:
        parser.error("Speeds must be finite and positive.")
    frame = pd.DataFrame(dict(tip_height_um=args.height, preload_total_mN=args.preload,
                              physical_retract_speed_um_s=args.speed))
    frame[branch.DOWN] = args.down
    frame[branch.COLLAPSE] = args.collapse
    gp = payload["model"]
    values, _ = gp.inputs(frame)
    predicted, low = gp.predict(frame)
    ratio = float(branch.load_height(frame)[0])
    info = payload["boundary"]
    checks = gp.diagnostics(frame)
    print(json.dumps(dict(
        geometry_checks=checks, review_required=any(checks.values()),
        height_um=args.height, preload_mN=args.preload, down_um=args.down, collapse=args.collapse,
        force_model=mode, ratio_mN_per_um=ratio, threshold_mN_per_um=gp.threshold,
        between_training_regimes=info["largest_low_ratio"] < ratio < info["smallest_high_ratio"],
        outside_training_ratio=not (gp.area_curve.X_min_ <= np.log(ratio) <= gp.area_curve.X_max_),
        branch="low" if low[0] else "high", estimated_area_pct=float(values[AREA].iloc[0]) * 100,
        predictions=[dict(speed_um_s=v, force_uN=1000 * float(f)) for v, f in zip(args.speed, predicted)],
    ), indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1:2] == ["force"]:
        del sys.argv[1]
        force()
        raise SystemExit(0)
    if sys.argv[1:2] == ["gpr"]:
        del sys.argv[1]
        lopo()
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=["A", "B", "C"])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--table", type=Path, default=branch.TABLE)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Reuse a validated fold's final positions in a separate report."
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.cache and not args.output:
        parser.error("--cache requires a separate --output for the report")
    out = args.output or args.run / (args.fold + "_force")
    if not (args.run / args.fold / "best.pt").is_file():
        parser.error("This fold has not finished training.")
    out.mkdir(exist_ok=False, parents=True)
    evaluate(args.run, args.fold, args.data, args.table, out, args.device, args.cache)
