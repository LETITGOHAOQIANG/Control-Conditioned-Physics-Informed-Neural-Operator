"""
Step 6b - tNavigator cases of the optimised and baseline controls (+ PINO figures).

    python -m src.optimization.make_cases --working_dir t1 --name opt1 [--device cuda]

Strategies: the baselines of optimization.yaml (hold, greedy) and the best seed of every algorithm
run in runs/<wd>/optimization/<name>/ (pso, ga). Every case = the test case with its own controls on
steps 1..T and the strategy on T+1..T+H.

Written to runs/<wd>/optimization/<name>/:
    cases/OPT_<strategy>/OPT_<strategy>.DATA (+ INCLUDE), case_list.txt
    pino.npz                     PINO wells, P, Sw and field series of every strategy
    figures/convergence, controls_inj, controls_prod, field_pino, sw_pino   (.png + .pdf)
Then: sbatch --array=1-<n> --export=ALL,WD=t1,SIM_DIR=runs/t1/optimization/opt1/cases,
      LIST=runs/t1/optimization/opt1/case_list.txt,NTASKS=<n> scripts/run_dataset.slurm
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from src.optimization import plots
from src.optimization.problem import Problem
from src.simulation.eclipse import write_case
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def problem_from_json(working_dir, name, config_dir="config", device=None, load_net=True):
    from pathlib import Path
    pj = Path("runs") / working_dir / "optimization" / name / "problem.json"
    info = json.load(open(pj))
    ov = {"run": info["run"], "case": info["case"], "objective": info["objective"],
          "constraints": info["constraints"], "bounds": info["bounds"], "horizon_steps": info["H"],
          "n_periods": info["n_periods"]}
    return Problem(working_dir, config_dir, ov, device, load_net), info


def strategies(pb, root):
    S = {nm: uo for nm, uo in pb.baselines().items()}
    for algo in ("pso", "ga"):
        f = root / algo / "summary.json"
        if f.exists():
            sd = json.load(open(f))["best_seed"]
            z = np.load(root / algo / f"seed_{sd}" / "best.npz")
            S[algo] = (z["u"], z["open"])
    return S


def main():
    p = argparse.ArgumentParser(description="tNavigator cases of the optimised controls")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--name", default="opt1")
    p.add_argument("--device", default=None, choices=["cpu", "cuda"])
    a = p.parse_args()

    pb, info = problem_from_json(a.working_dir, a.name, a.config_dir, a.device)
    root = pb.gcfg.working_dir / "optimization" / a.name
    fd = root / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "make_cases.log")
    log_section(logger, f"tNavigator cases of {a.name}")
    logger.info(pb.describe())

    S = strategies(pb, root)
    names = list(S)
    U = np.stack([S[n][0] for n in names]); O = np.stack([S[n][1] for n in names])
    r = pb.rollout(U, O, fields=True)
    obj, viol, wct, _ = pb.metrics(r)
    np.savez_compressed(root / "pino.npz", names=np.array(names), u=U, open=O, obj=obj, viol=viol, wct=wct, **r)
    unit = "M$" if pb.cfg["objective"] == "npv" else "10^3 m3"
    for k, n in enumerate(names):
        logger.info(f"{n:<7s} PINO: objective {obj[k]:.4g} {unit}, violation {viol[k]:.3g}, max field WCT "
                    f"{wct[k, pb.T:].max():.3f}, min p_avg {r['pavg'][k, pb.T:].min():.1f} bar")

    cases = []
    for k, n in enumerate(names):
        nm = f"OPT_{n}"
        write_case(root / "cases" / nm, pb.s2, pb.gcfg, pb.poro, controls=pb.full_controls(U[k], O[k]), data_name=nm)
        cases.append(nm)
    (root / "case_list.txt").write_text("\n".join(cases) + "\n")

    t = pb.dt * np.arange(1, pb.T2 + 1)
    ylab = "NPV (M$)" if pb.cfg["objective"] == "npv" else "Cumulative oil (10$^3$ m$^3$)"
    base = {n: float(obj[k]) for k, n in enumerate(names) if n in ("hold", "greedy")}
    plots.convergence(root, [x for x in ("pso", "ga") if x in names], ylab, base, fd / "convergence")
    hist_u = np.where(np.concatenate([pb.hist["inj_open"], pb.hist["prod_open"]], 0),
                      np.concatenate([pb.hist["inj_rate"], pb.hist["prod_bhp"]], 0), np.nan)
    plots.controls({n: np.where(S[n][1], S[n][0], np.nan) for n in names}, hist_u, t, pb.T,
                   pb.injectors, pb.producers, fd / "controls")
    c = pb.cfg["constraints"]
    dpm = None if c.get("p_avg_drop_max_bar") is None else float(c["p_avg_drop_max_bar"])
    res = {n: {q: r[q][k] for q in ("qo", "qw", "qi", "pavg")} for k, n in enumerate(names)}
    plots.field_curves(res, t, pb.T, pb.dt, float(c["wct_max"]), dpm, fd / "field_pino")
    plots.sw_maps({"PINO": {n: r["S"][k, -1] for k, n in enumerate(names)}}, names, pb.T2, fd / "sw_pino")
    logger.info(f"written {root}")
    n = len(cases)
    logger.info(f"next: sbatch --array=1-{n} --export=ALL,WD={a.working_dir},SIM_DIR={root / 'cases'},"
                f"LIST={root / 'case_list.txt'},NTASKS={n} scripts/run_dataset.slurm")


if __name__ == "__main__":
    main()
