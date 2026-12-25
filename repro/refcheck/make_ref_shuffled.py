"""Build ref_shuffled_msmarco100m_r{2,5}.json from the shuffled-order hnswlib rebuilds of the
MS MARCO-100M merge-2 and merge-5 live sets, and recompute H of the hnswlib operators against them.

Usage: python3 make_ref_shuffled.py RAW_JSON RUN_INSERT_JSON RUN_SEPARATE_JSON OUT_DIR
"""
import json
import math
import sys


def interp_cost_at_recall(curve, target, cost_index=2):
    pts = sorted(curve, key=lambda t: t[cost_index])
    if pts and pts[0][1] >= target:
        return pts[0][cost_index]
    for p0, p1 in zip(pts, pts[1:]):
        r0, c0 = p0[1], p0[cost_index]
        r1, c1 = p1[1], p1[cost_index]
        if r0 < target <= r1:
            return c0 + (c1 - c0) * (target - r0) / (r1 - r0)
    if pts and pts[-1][1] >= target:
        return pts[-1][cost_index]
    return float("nan")


def nanfix(v):
    return None if isinstance(v, float) and math.isnan(v) else v


raw_path, ins_path, sep_path, out_dir = sys.argv[1:5]
raw = json.load(open(raw_path))
runs = {"hnsw_insert": json.load(open(ins_path)), "hnsw_separate": json.load(open(sep_path))}
T = ["0.9", "0.95"]
report = {}

for rnd in (2, 5):
    builds = []
    for rep in (1, 2):
        b = raw[f"r{rnd}_shuffled_rep{rep}"]
        cost = {t: interp_cost_at_recall(b["curve"], float(t)) for t in T}
        for t in T:  # the recomputation must reproduce the job's own value
            assert abs(cost[t] - b["cost"][t]) < 1e-6, (rnd, rep, t, cost[t], b["cost"][t])
        builds.append({
            "order": "shuffled", "seed": raw["_meta"]["shuffle_seed"], "rep": rep,
            "n": b["n"], "build_dcs": b["build_dcs"], "build_cpu_s": b["build_cpu_s"],
            "build_wall_s": b["build_wall_s"], "avg_degree": b["avg_degree"],
            "recall_max": b["recall_max"], "curve": b["curve"],
            "cost": {t: nanfix(cost[t]) for t in T},
        })
    mean = lambda k: sum(x[k] for x in builds) / len(builds)
    ref = {
        "dataset": "msmarco100m", "round": rnd, "n": builds[0]["n"],
        "order": "shuffled", "seed": raw["_meta"]["shuffle_seed"],
        "hnsw": {"M": raw["_meta"]["M"], "ef_construction": raw["_meta"]["ef_construction"],
                 "seed": raw["_meta"]["seed"], "threads": raw["_meta"]["threads"],
                 "dtype": raw["_meta"]["dtype"]},
        "medoid": raw[f"_medoid_r{rnd}"]["recomputed"],
        "n_builds": len(builds),
        "cost": {t: sum(x["cost"][t] for x in builds) / len(builds) for t in T},
        "cost_min_max": {t: [min(x["cost"][t] for x in builds), max(x["cost"][t] for x in builds)] for t in T},
        "build_dcs": mean("build_dcs"), "build_cpu_s": mean("build_cpu_s"),
        "avg_degree": mean("avg_degree"), "recall_max": min(x["recall_max"] for x in builds),
        "curve": builds[0]["curve"],
        "curve_note": "curve is build rep 1; every build's curve is in builds[]; cost is the mean over builds",
        "builds": builds,
        "recall_note": "use recall 0.9: recall_max is about 0.985-0.991, and at 0.95 the two builds differ by up to 29%",
    }
    if rnd == 5:
        s = raw["r5_sorted_rep1"]
        ref["dataset_order_rebuild"] = {
            "order": "dataset", "build_dcs": s["build_dcs"], "build_cpu_s": s["build_cpu_s"],
            "build_wall_s": s["build_wall_s"], "avg_degree": s["avg_degree"],
            "recall_max": s["recall_max"], "curve": s["curve"],
            "cost": {t: interp_cost_at_recall(s["curve"], float(t)) for t in T},
        }
    json.dump(ref, open(f"{out_dir}/ref_shuffled_msmarco100m_r{rnd}.json", "w"), indent=1)

    # H against the shuffled reference, and against the run's own dataset-order reference
    rep_out = {"shuffled_cost": ref["cost"], "shuffled_cost_min_max": ref["cost_min_max"]}
    for op, d in runs.items():
        r = next(x for x in d["rounds"] if x["round"] == rnd)
        merged = {t: interp_cost_at_recall(r["curve"], float(t)) for t in T}
        for t in T:
            assert abs(merged[t] - r["cost"][t]) < 1e-6, (op, rnd, t)
        own = r["fresh_cost"]
        rep_out[op] = {
            "merged_cost": merged, "own_ref_cost": own,
            "H_own": {t: merged[t] / own[t] for t in T},
            "H_shuffled": {t: merged[t] / ref["cost"][t] for t in T},
            "H_shuffled_range": {t: [merged[t] / ref["cost_min_max"][t][1], merged[t] / ref["cost_min_max"][t][0]] for t in T},
            "avg_degree": r["avg_degree"],
        }
        if op == "hnsw_insert":
            rep_out[op]["cum_dcs_over_shuffled_build"] = r["cum_dcs"] / ref["build_dcs"]
            rep_out[op]["cum_dcs_over_own_build"] = r["cum_dcs"] / d["fresh_refs"][str(rnd)]["dcs"]
    sorted_costs = [runs["hnsw_insert"]["fresh_refs"][str(rnd)]["cost"]["0.9"],
                    runs["hnsw_separate"]["fresh_refs"][str(rnd)]["cost"]["0.9"]]
    if rnd == 5:
        sorted_costs.append(ref["dataset_order_rebuild"]["cost"]["0.9"])
    rep_out["dataset_order_costs_0.9"] = sorted_costs
    rep_out["f_shuffled_over_dataset_0.9_all"] = ref["cost"]["0.9"] / (sum(sorted_costs) / len(sorted_costs))
    rep_out["f_shuffled_over_dataset_0.9_original_two"] = ref["cost"]["0.9"] / (sum(sorted_costs[:2]) / 2)
    report[f"round{rnd}"] = rep_out

# D_R over the two measured rounds (2 and 5), the same rounds the run's own D_R uses
for op in runs:
    report[f"D_R_{op}_rounds_2_5"] = {
        k: {t: sum(report[f"round{r}"][op][k][t] - 1 for r in (2, 5)) / 2 for t in T}
        for k in ("H_own", "H_shuffled")}
    for t in T:  # the run's own D_R must be reproduced
        own_dr = runs[op]["D_R"]["D_r"][t] if "D_r" in runs[op]["D_R"] else runs[op]["D_R"][t]
        assert abs(report[f"D_R_{op}_rounds_2_5"]["H_own"][t] - own_dr) < 1e-9, (op, t, own_dr)
json.dump(report, open(f"{out_dir}/msm100_H_recomputed.json", "w"), indent=1)
print(json.dumps(report, indent=1, default=str))
