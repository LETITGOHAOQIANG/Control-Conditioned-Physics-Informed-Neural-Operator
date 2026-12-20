"""
Step 6a - well-control optimisation with the PINO beyond the training horizon (one GPU).

    python -m src.optimization.run_opt --working_dir t1 --algo pso [--name opt1] [--run F800_w01]
           [--case N] [--wct_max 0.9] [--objective oil|npv] [--seeds 0 1 2] [--device cuda]

Problem: config/optimization.yaml (copied to runs/<wd>/config/ on the first call; the command-line
options override it). Every seed starts from its own random population (plus the hold controls if
seed_with_baseline). PSO and GA of one <name> must use the same problem (checked via problem.json).

Written to runs/<wd>/optimization/<name>/:
    problem.json                  case, settings, p_avg(T), baselines evaluated with the PINO
    <algo>/run_opt.log, summary.json (best of every seed, wall time, PINO evaluations)
    <algo>/seed_<k>/history.csv   convergence (best feasible objective vs evaluations)
    <algo>/seed_<k>/best.npz      x, controls of the horizon, PINO field series
Then: python -m src.optimization.make_cases --working_dir t1 --name opt1
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time

import numpy as np

from src.optimization import algorithms
from src.optimization.problem import Problem
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def overrides_from(a):
    return {"run": a.run, "case": a.case, "constraints.wct_max": a.wct_max, "objective": a.objective}


def problem_info(pb):
    info = {"case": pb.case, "run": pb.cfg["run"], "T": pb.T, "H": pb.H, "dt": pb.dt, "n_periods": pb.nper,
            "D": pb.D, "objective": pb.cfg["objective"], "constraints": pb.cfg["constraints"],
            "bounds": pb.cfg["bounds"], "p_ref": pb.p_ref(), "injectors": pb.injectors, "producers": pb.producers}
    base = {}
    for nm, (u, o) in pb.baselines().items():
        r = pb.rollout(u[None], o[None])
        obj, viol, wct, pc = pb.metrics(r)
        base[nm] = {"obj": float(obj[0]), "viol": float(viol[0]), "wct_max": float(wct[0, pb.T:].max()),
                    "pavg_min": float(r["pavg"][0, pb.T:].min())}
    info["baselines_pino"] = base
    return info


def main():
    p = argparse.ArgumentParser(description="Well-control optimisation with the PINO")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--algo", required=True, choices=["pso", "ga"])
    p.add_argument("--name", default="opt1")
    p.add_argument("--run", default=None, help="override the PINO run")
    p.add_argument("--case", type=int, default=None, help="override the case (dataset number)")
    p.add_argument("--wct_max", type=float, default=None)
    p.add_argument("--objective", default=None, choices=["oil", "npv"])
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", default=None, choices=["cpu", "cuda"])
    a = p.parse_args()

    pb = Problem(a.working_dir, a.config_dir, overrides_from(a), a.device)
    root = pb.gcfg.working_dir / "optimization" / a.name
    out = root / a.algo
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "run_opt.log")
    log_section(logger, f"Well-control optimisation {a.name}: {a.algo.upper()} with {pb.cfg['run']}")
    logger.info(pb.describe())

    info = problem_info(pb)
    pj = root / "problem.json"
    if pj.exists():
        old = json.load(open(pj))
        for k in ("case", "run", "H", "n_periods", "objective", "constraints", "bounds"):
            if old[k] != info[k]:
                raise SystemExit(f"{pj}: {k} = {old[k]} differs from this run ({info[k]}) -> use another --name")
    json.dump(info, open(pj, "w"), indent=1)
    for nm, b in info["baselines_pino"].items():
        logger.info(f"baseline {nm:<7s} (PINO): objective {b['obj']:.4g}, violation {b['viol']:.3g}, "
                    f"max field WCT {b['wct_max']:.3f}, min p_avg {b['pavg_min']:.1f} bar")

    cfg = pb.cfg
    seeds = a.seeds if a.seeds is not None else list(cfg["seeds"])
    x0 = None
    if cfg.get("seed_with_baseline", True) and pb.baselines():         # hold / greedy as initial points
        x0 = np.stack([pb.encode(u) for u, _ in pb.baselines().values()])
    summary = {"algo": a.algo, "seeds": {}}
    for sd in seeds:
        rng = np.random.default_rng(1000 + sd)
        n0, t0 = pb.n_eval, time.time()
        logger.info(f"seed {sd}:")
        if a.algo == "pso":
            c = cfg["pso"]
            x, f, v, hist = algorithms.pso(pb.evaluate, pb.D, rng, c["n_particles"], c["iters"], tuple(c["w"]),
                                           c["c1"], c["c2"], c["vmax"], x0, logger.info)
        else:
            c = cfg["ga"]
            x, f, v, hist = algorithms.ga(pb.evaluate, pb.D, rng, c["pop"], c["gens"], c["pc"], c["eta_c"],
                                          c["eta_m"], c["pm"], x0, logger.info)
        wall, ne = time.time() - t0, pb.n_eval - n0
        sdir = out / f"seed_{sd}"
        sdir.mkdir(exist_ok=True)
        with open(sdir / "history.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(hist[0]))
            w.writeheader(); w.writerows(hist)
        U, O = pb.decode(x[None])
        r = pb.rollout(U, O)
        obj, viol, wct, _ = pb.metrics(r)
        np.savez_compressed(sdir / "best.npz", x=x, u=U[0], open=O[0], obj=obj[0], viol=viol[0], wct=wct[0], **r)
        summary["seeds"][str(sd)] = {"obj": float(f), "viol": float(v), "n_eval": int(ne), "wall_s": wall,
                                     "max_wct": float(wct[0, pb.T:].max()), "min_pavg": float(r["pavg"][0, pb.T:].min())}
        logger.info(f"seed {sd}: best {f:.4g} (violation {v:.3g}), max field WCT {wct[0, pb.T:].max():.3f}, "
                    f"min p_avg {r['pavg'][0, pb.T:].min():.1f} bar; {ne} PINO evaluations in {wall:.1f} s")
    S = summary["seeds"]
    best = max(S, key=lambda k: (S[k]["viol"] <= 0, -S[k]["viol"], S[k]["obj"]))
    summary["best_seed"] = int(best)
    objs = np.array([S[k]["obj"] for k in S])
    summary["obj_mean"], summary["obj_std"] = float(objs.mean()), float(objs.std())
    summary["time_per_eval_s"] = pb.t_eval / max(pb.n_eval, 1)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    hb = info["baselines_pino"].get("hold")
    gain = f", {100 * (S[best]['obj'] / hb['obj'] - 1):+.1f} % vs hold" if hb else ""
    if S[best]["viol"] > 0:
        gain += " (INFEASIBLE)"
    logger.info(f"{a.algo.upper()}: best seed {best}, objective {S[best]['obj']:.4g}{gain}; "
                f"over seeds {summary['obj_mean']:.4g} +- {summary['obj_std']:.3g}; "
                f"{1e3 * summary['time_per_eval_s']:.1f} ms per PINO evaluation")
    logger.info(f"next: python -m src.optimization.make_cases --working_dir {a.working_dir} --name {a.name}")


if __name__ == "__main__":
    main()
