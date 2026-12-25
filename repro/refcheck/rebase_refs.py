"""Robustness check: recompute H against the mean of every reference build of the same live set.

At 10M and 100M each job builds its own fresh reference, and two builds over the same vectors differ in
search cost by a few percent. This script pools, for every live set, all reference builds of the same
graph family and insertion order, and recomputes each operator's H at recall 0.9 and 0.95 against
their mean, with the interval spanned by the most and least expensive build.

Live sets: the last checkpoint of every 100M (or 10M) history holds all vectors, whatever the schedule,
the number of merges or the input order, so its references are pooled across histories. An earlier
checkpoint is the same live set only within one dataset, schedule, number of merges and input order.

Families and orders (an operator is only divided by references of its own family and order):
  hnswlib, dataset order   lifecycle.py and lifecycle_ext.py runs (Ins-hnsw, unmerged, HM, HM-port)
  hnswlib, shuffled order  lifecycle_del.py runs (JoinPath), and the MS MARCO shuffled references
  flat graph               Ins-flat and Closure (entry: centroid-nearest vertex, as reported)
  other                    a builder used by one operator only (e.g. FGIM's own graph)
On MS MARCO-100M the hnswlib operators are divided by the shuffled references
(ref_shuffled_msmarco100m_r{2,5}.json): the dataset-order reference is biased there (consecutive ids
are similar passages).

Usage: python3 rebase_refs.py RESULTS_DIR OUT_JSON [--msmarco-refs DIR]
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st

T = ("0.9", "0.95")
FLAT_OPS = ("closure", "insert")


def ok(v):
    return isinstance(v, (int, float)) and not math.isnan(v) and v > 0


def seed_of(name):
    m = re.search(r"_s(1[23])[_.]", name)
    return int(m.group(1)) if m else 11


def capped_full_refs(f, rel):
    """The capped-study runs also build one reference over all vectors; return it as a pool member."""
    d = json.load(open(f))
    m = re.search(r"(bigann|deep|msmarco)(10m|100m)", os.path.basename(f))
    ds, n_total = m.group(1) + m.group(2), (100_000_000 if m.group(2) == "100m" else 10_000_000)
    h = d.get("hnsw") if isinstance(d.get("hnsw"), dict) else {}
    family = f"hnswlib M{h.get('M', 16)} efc{h.get('ef_construction', 100)}"
    if isinstance(d.get("operators"), dict):       # lifecycle_del.py: shuffled order
        refs, order = [(v.get("size"), v["ev"].get("cost")) for v in d.get("fresh", {}).values()], "shuffled"
    else:                                          # lifecycle.py / lifecycle_ext.py: dataset order
        full = (d.get("final_live_set") or {}).get("fresh_full") or {}
        refs, order = [((full.get("build") or {}).get("size"), (full.get("ev") or {}).get("cost"))], "dataset"
    for size, cost in refs:
        if size == n_total and cost:
            yield dict(ds=ds, sched="capped", R=0, seed=0, op=None, family=family, order=order, round=None,
                       size=size, cost=None, ref=cost, file=rel, final=True)


def scan(results_dir):
    """Yield one record per (operator, checkpoint) that has a reference."""
    files = sorted(glob.glob(os.path.join(results_dir, "cluster", "**", "*.json"), recursive=True))
    for f in files:
        b = os.path.basename(f)
        rel = os.path.relpath(f, results_dir)
        if any(x in rel for x in ("/diag", "msmarco10m_diag", "/ci_", "partial_", "job_")):
            continue
        if "/e8/" in rel:  # capped study: only its full-size reference joins the pools (no operator rows)
            yield from capped_full_refs(f, rel)
            continue
        m = re.search(r"(bigann|deep|msmarco)(10m|100m)_(sequential|tiered)_R(\d+)", b)
        if not m:
            continue
        ds, scale, sched, R = m.group(1) + m.group(2), m.group(2), m.group(3), int(m.group(4))
        seed = seed_of(b)
        try:
            d = json.load(open(f))
        except ValueError:
            continue
        n_total = 100_000_000 if scale == "100m" else 10_000_000
        h = d.get("hnsw") if isinstance(d.get("hnsw"), dict) else {}
        params = f"M{h.get('M', 16)} efc{h.get('ef_construction', 100)}"
        if isinstance(d.get("operators"), dict):  # lifecycle_del.py format (JoinPath)
            w = re.search(r"_b(\d+)", b)
            width = w.group(1) if w else "48"
            fresh = {int(k.split("_r")[1]): v["ev"]["cost"] for k, v in d["fresh"].items() if k.startswith("hnsw_r")}
            for op, o in d["operators"].items():
                for r in o["rounds"]:
                    if r["round"] in fresh:
                        yield dict(ds=ds, sched=sched, R=R, seed=seed, op=f"{op}_b{width}", family=f"hnswlib {params}",
                                   order="shuffled", round=r["round"], size=r.get("live"),
                                   cost=r["ev"]["cost"], ref=fresh[r["round"]], file=rel, final=r.get("live") == n_total)
            continue
        op = d.get("operator") or re.search(r"_(closure|insert|hnsw_insert|hnsw_separate|hm_merge|hm_es)\.json", b).group(1)
        if b.startswith(("pc_", "pc64_")):
            op += "_partitioned"
        flat = op.startswith(FLAT_OPS)
        family = "flat" if flat else (f"hnswlib {params}" if op.startswith(("hnsw_", "hm_")) else op)
        for r in d.get("rounds", []):
            c = r.get("cost_medoid") if flat else r.get("cost")
            fc = r.get("fresh_cost_medoid") if flat else r.get("fresh_cost")
            if not c or not fc:
                continue
            yield dict(ds=ds, sched=sched, R=R, seed=seed, op=op, family=family,
                       order="flat" if flat else ("dataset" if family.startswith("hnswlib") else "own"),
                       round=r["round"], size=r.get("size"), cost=c, ref=fc, file=rel,
                       final=r.get("size") == n_total)


def live_set(rec):
    if rec["final"]:
        return (rec["ds"], "all vectors")
    return (rec["ds"], f"{rec['sched']} R{rec['R']} order s{rec['seed']} merge {rec['round']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("out_json")
    ap.add_argument("--msmarco-refs", default=None,
                    help="directory with ref_shuffled_msmarco100m_r{2,5}.json (default: RESULTS_DIR/cluster/msmarco100m)")
    a = ap.parse_args()
    recs = list(scan(a.results_dir))

    # reference pools: (live set, family, order) -> {(file-independent) build key: build}
    pools = {}
    for r in recs:
        key = (live_set(r), r["family"], r["order"])
        bkey = tuple(round(r["ref"].get(t, float("nan")), 3) for t in T)  # one build per distinct reference
        pools.setdefault(key, {}).setdefault(bkey, {"source": r["file"], "cost": {t: r["ref"].get(t) for t in T},
                                                     "build_seed": r["seed"] if r["family"] == "flat" else None})

    msm_dir = a.msmarco_refs or os.path.join(a.results_dir, "cluster", "msmarco100m")
    msm_ref = {}
    for rnd in (2, 5):
        p = os.path.join(msm_dir, f"ref_shuffled_msmarco100m_r{rnd}.json")
        if os.path.exists(p):
            ref = json.load(open(p))
            msm_ref[rnd] = [{"source": os.path.basename(p) + f" build {b['rep']}", "cost": b["cost"], "build_seed": None}
                            for b in ref["builds"]]

    def summarize(builds):
        """Mean over builds; flat builds are first averaged per build seed, because the flat builder
        repeats itself to about 0.1% for one seed (repeats of one seed are not independent builds)."""
        out = {}
        for t in T:
            v = [b for b in builds if ok(b["cost"].get(t))]
            if not v:
                continue
            groups = {}
            for i, b in enumerate(v):
                groups.setdefault(("seed", b["build_seed"]) if b.get("build_seed") is not None else ("build", i), []).append(b["cost"][t])
            c = [b["cost"][t] for b in v]
            out[t] = {"mean": st.mean(st.mean(g) for g in groups.values()), "min": min(c), "max": max(c),
                      "n": len(c), "n_independent": len(groups)}
        return out

    pool_out = {}
    for (ls, fam, order), builds in sorted(pools.items(), key=lambda kv: str(kv[0])):
        name = f"{ls[0]} | {ls[1]} | {fam} | {order}"
        pool_out[name] = {"builds": list(builds.values()), "summary": summarize(builds.values())}
    for rnd, builds in msm_ref.items():
        name = f"msmarco100m | {'all vectors' if rnd == 5 else 'sequential R5 order s11 merge 2'} | hnswlib M16 efc100 | shuffled"
        pool_out[name] = {"builds": builds, "summary": summarize(builds)}

    rows = []
    for r in recs:
        if r["op"] is None:  # reference-only record
            continue
        ls = live_set(r)
        order = r["order"]
        if r["ds"] == "msmarco100m" and r["family"] == "hnswlib M16 efc100" and r["round"] in msm_ref:
            order = "shuffled"
        name = f"{ls[0]} | {ls[1]} | {r['family']} | {order}"
        summ = pool_out[name]["summary"]
        row = {"file": r["file"], "operator": r["op"], "dataset": r["ds"], "schedule": r["sched"], "R": r["R"],
               "order_seed": r["seed"], "round": r["round"], "reference_pool": name}
        for t in T:
            if not ok(r["cost"].get(t)) or t not in summ or not ok(r["ref"].get(t)):
                continue
            c, s = r["cost"][t], summ[t]
            h_own, h_mean = c / r["ref"][t], c / s["mean"]
            row[t] = {"H_own": h_own, "H_mean": h_mean, "H_lo": c / s["max"], "H_hi": c / s["min"],
                      "n_builds": s["n"], "n_independent": s["n_independent"], "rel_change": h_mean / h_own - 1}
        rows.append(row)

    def largest_move(pred, t):
        v = [(abs(x[t]["rel_change"]), x["file"], x["operator"], x["round"]) for x in rows if t in x and pred(x)]
        return max(v) if v else None

    same_order = lambda x: not (x["dataset"] == "msmarco100m" and x["reference_pool"].endswith("| shuffled")
                                and not x["operator"].startswith("lucene"))
    summary = {t: {
        "largest_rel_move_all_same_order": largest_move(same_order, t),
        "largest_rel_move_bigann_deep": largest_move(lambda x: same_order(x) and x["dataset"] in ("bigann100m", "deep100m"), t),
        "largest_rel_move_msmarco": largest_move(lambda x: same_order(x) and x["dataset"] == "msmarco100m", t),
    } for t in T}
    # D_R per run: mean of (H - 1) over the checkpoints that have a reference, own and re-based
    dr = {}
    for x in rows:
        for t in T:
            if t in x:
                g = dr.setdefault((x["file"], x["operator"], t), {"own": [], "mean": [], "lo": [], "hi": []})
                for k, h in (("own", "H_own"), ("mean", "H_mean"), ("lo", "H_lo"), ("hi", "H_hi")):
                    g[k].append(x[t][h] - 1)
    dr_out = [{"file": f, "operator": op, "recall": t, "checkpoints": len(g["own"]),
               **{f"D_R_{k}": st.mean(v) for k, v in g.items()}} for (f, op, t), g in sorted(dr.items())]

    out = {"description": __doc__.strip().splitlines()[0], "recalls": list(T),
           "reference_pools": pool_out, "operators": rows, "D_R": dr_out, "summary": summary}
    json.dump(out, open(a.out_json, "w"), indent=1)

    print(f"{sum(r['op'] is not None for r in recs)} operator checkpoints, {len(pool_out)} reference pools")
    for t in T:
        print(f"recall {t}: largest relative move (same-order pools):")
        for k, v in summary[t].items():
            print(f"  {k}: " + (f"{v[0]:.1%} ({v[1]} {v[2]} merge {v[3]})" if v else "none"))


if __name__ == "__main__":
    main()
