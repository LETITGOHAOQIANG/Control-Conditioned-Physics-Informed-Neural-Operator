"""
Step 6c - tNavigator check of the optimised controls: PINO vs tNavigator for every strategy.

    python -m src.optimization.validate --working_dir t1 --name opt1

Needs the cases of src.optimization.make_cases, simulated with scripts/run_dataset.slurm.
The constraints are evaluated on tNavigator with the same limits as in the optimisation
(p_avg(T) from tNavigator, pore-volume weighted).

Written to runs/<wd>/optimization/<name>/:
    validate.log, summary.csv, summary.json     objective, violations, gain vs hold (PINO and tNavigator)
    tnav.npz                                    tNavigator field series, wells, Sw at the last step
    figures/field_compare, sw_compare, wells_WOPR_<strategy> (.png + .pdf)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.geology.plots import _save  # noqa: E402
from src.optimization import plots  # noqa: E402
from src.optimization.make_cases import problem_from_json  # noqa: E402
from src.optimization.problem import KEYS, field_metrics  # noqa: E402
from src.simulation.read_case import load_case  # noqa: E402
from src.utils.logging_utils import log_section, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="tNavigator check of the optimised controls")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--name", default="opt1")
    a = p.parse_args()

    pb, info = problem_from_json(a.working_dir, a.name, a.config_dir, load_net=False)
    root = pb.gcfg.working_dir / "optimization" / a.name
    fd = root / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "validate.log")
    log_section(logger, f"tNavigator check of {a.name}")
    z = dict(np.load(root / "pino.npz"))
    names = [str(n) for n in z["names"]]

    tn, ok = {}, []
    for n in names:
        d = root / "cases" / f"OPT_{n}"
        if not (d / "DONE").exists():
            logger.warning(f"{n}: not simulated (no DONE) - skipped")
            continue
        r = load_case(d, pb.gcfg, pb.s2)
        W = np.stack([r[k] for k in KEYS])                                   # (5, n_wells, T2)
        tn[n] = {"qo": W[0][pb.pi].sum(0), "qw": W[1][pb.pi].sum(0), "qi": W[4][pb.ii].sum(0),
                 "pavg": (r["PRESSURE"] * pb.poro).sum((-2, -1)) / pb.poro.sum(), "W": W, "S_last": r["SWAT"][-1]}
        ok.append(n)
    if not ok:
        raise SystemExit("no simulated case")
    np.savez_compressed(root / "tnav.npz", names=np.array(ok),
                        **{f"{n}_{q}": tn[n][q] for n in ok for q in ("qo", "qw", "qi", "pavg", "W", "S_last")})

    unit = "M$" if pb.cfg["objective"] == "npv" else "10^3 m3"
    rows = []
    for n in ok:
        k = names.index(n)
        t = tn[n]
        of, vf, wf, pf = field_metrics(t["qo"], t["qw"], t["qi"], t["pavg"], pb.T, pb.dt, pb.cfg, pb.p_ref())
        row = {"strategy": n, f"obj PINO ({unit})": float(z["obj"][k]), f"obj tNav ({unit})": float(of),
               "obj rel err (%)": 100 * float(z["obj"][k] - of) / float(of),
               "max WCT PINO": float(z["wct"][k, pb.T:].max()), "max WCT tNav": float(wf[pb.T:].max()),
               "min p_avg PINO (bar)": float(z["pavg"][k, pb.T:].min()), "min p_avg tNav (bar)": float(t["pavg"][pb.T:].min()),
               "feasible PINO": bool(z["viol"][k] <= 0), "feasible tNav": bool(vf <= 0),
               "viol tNav": float(vf)}
        rows.append(row)
    if "hold" in ok:
        h = next(r for r in rows if r["strategy"] == "hold")
        for r in rows:
            r["gain vs hold PINO (%)"] = 100 * (r[f"obj PINO ({unit})"] / h[f"obj PINO ({unit})"] - 1)
            r["gain vs hold tNav (%)"] = 100 * (r[f"obj tNav ({unit})"] / h[f"obj tNav ({unit})"] - 1)
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump({"rows": rows, "case": pb.case, "p_ref": pb.p_ref(), "constraints": pb.cfg["constraints"]},
              open(root / "summary.json", "w"), indent=1)
    for r in rows:
        g = f", gain vs hold PINO {r['gain vs hold PINO (%)']:+.1f} % / tNav {r['gain vs hold tNav (%)']:+.1f} %" \
            if "gain vs hold PINO (%)" in r else ""
        logger.info(f"{r['strategy']:<7s} objective PINO {r[f'obj PINO ({unit})']:.4g} / tNav {r[f'obj tNav ({unit})']:.4g} "
                    f"({r['obj rel err (%)']:+.1f} %){g}; max WCT {r['max WCT PINO']:.3f} / {r['max WCT tNav']:.3f}; "
                    f"min p_avg {r['min p_avg PINO (bar)']:.1f} / {r['min p_avg tNav (bar)']:.1f} bar; "
                    f"feasible PINO {r['feasible PINO']} / tNav {r['feasible tNav']}")

    tt = pb.dt * np.arange(1, pb.T2 + 1)
    c = pb.cfg["constraints"]
    dpm = None if c.get("p_avg_drop_max_bar") is None else float(c["p_avg_drop_max_bar"])
    res = {n: {q: z[q][names.index(n)] for q in ("qo", "qw", "qi", "pavg")} for n in ok}
    plots.field_curves(res, tt, pb.T, pb.dt, float(c["wct_max"]), dpm, fd / "field_compare",
                       tnav={n: tn[n] for n in ok})
    sw = {"tNavigator": {n: tn[n]["S_last"] for n in ok}, "PINO": {n: z["S"][names.index(n), -1] for n in ok}}
    plots.sw_maps(sw, ok, pb.T2, fd / "sw_compare")

    # oil rate of every producer, tNavigator vs PINO, for each strategy
    for n in ok:
        k = names.index(n)
        fig, axs = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
        for m, w in enumerate(pb.producers):
            j = pb.names.index(w)
            ax = axs.flat[m]
            ax.plot(tt, tn[n]["W"][0, j], "k-", lw=2, label="tNavigator")
            ax.plot(tt, z["W"][k, 0, j], "--", color=plots._c(n), lw=1.7, label="PINO")
            ax.axvspan(tt[pb.T - 1], tt[-1] + 45, color="0.93", zorder=0)
            ax.axvline(tt[pb.T - 1], color="k", ls=":", lw=1)
            ax.set_title(w); ax.grid(alpha=0.3); ax.set_xlim(0, tt[-1] + 45)
            if m % 3 == 0:
                ax.set_ylabel("WOPR (m$^3$/d)")
            if m >= 6:
                ax.set_xlabel("Time (days)")
        axs.flat[0].legend(fontsize=8)
        fig.suptitle(f"{plots._l(n)}: oil rate per producer")
        fig.tight_layout()
        _save(fig, fd / f"wells_WOPR_{n}")
    logger.info(f"written {root}")


if __name__ == "__main__":
    main()
