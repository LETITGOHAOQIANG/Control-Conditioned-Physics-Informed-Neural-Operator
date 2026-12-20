"""Figures of the well-control optimisation (png + pdf via src.geology.plots._save)."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.geology.plots import _save  # noqa: E402

COLORS = {"hold": "0.45", "greedy": "tab:orange", "pso": "tab:blue", "ga": "tab:red"}
LABELS = {"hold": "Hold (status quo)", "greedy": "Max drawdown", "pso": "PSO optimum", "ga": "GA optimum"}


def _c(nm):
    return COLORS.get(nm, "tab:green")


def _l(nm):
    return LABELS.get(nm, nm)


def _horizon(ax, t, T):
    ax.axvspan(t[T - 1], t[-1] + 45, color="0.93", zorder=0)
    ax.axvline(t[T - 1], color="k", ls=":", lw=1)


def convergence(root, algos, ylabel, base, path):
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for algo in algos:
        H = []
        for d in sorted((root / algo).glob("seed_*")):
            rows = list(csv.DictReader(open(d / "history.csv")))
            ne = np.array([float(r["n_eval"]) for r in rows])
            y = np.array([float(r["best_obj"]) if r["best_feasible"] == "True" else np.nan for r in rows])
            H.append(y)
        if not H:
            continue
        H = np.array(H)
        c = _c(algo)
        for y in H:
            ax.plot(ne, y, "-", color=c, lw=0.8, alpha=0.35)
        ax.plot(ne, np.nanmedian(H, 0), "-", color=c, lw=2.2, label=f"{algo.upper()} (median of {len(H)} seeds)")
    for nm, v in base.items():
        ax.axhline(v, color=_c(nm), ls="--", lw=1.3, label=f"{_l(nm)}")
    ax.set_xlabel("PINO evaluations"); ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Convergence (best feasible solution)")
    fig.tight_layout()
    _save(fig, path)


def controls(strats, hist_u, t, T, injectors, producers, path):
    """strats: {name: u (n_w, H)}; hist_u (n_w, T)."""
    ni = len(injectors)
    for grp, wells, off, ylab, nc in (("inj", injectors, 0, "Water rate (m$^3$/d)", 4),
                                      ("prod", producers, ni, "BHP (bar)", 3)):
        nr = int(np.ceil(len(wells) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.7 * nr), squeeze=False, sharex=True)
        for k, w in enumerate(wells):
            ax = axs.flat[k]
            ax.step(t[:T], hist_u[off + k], where="pre", color="k", lw=1.6, label="History")
            for nm, u in strats.items():
                y = np.concatenate([hist_u[off + k, -1:], u[off + k]])
                ax.step(t[T - 1:], y, where="pre", color=_c(nm), lw=1.6, ls="--" if nm in ("hold", "greedy") else "-",
                        label=_l(nm))
            _horizon(ax, t, T)
            ax.set_title(w); ax.set_xlim(0, t[-1] + 45); ax.grid(alpha=0.3)
            if k % nc == 0:
                ax.set_ylabel(ylab)
            if k >= len(wells) - nc:
                ax.set_xlabel("Time (days)")
        for ax in axs.flat[len(wells):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7)
        fig.tight_layout()
        _save(fig, path.parent / f"{path.name}_{grp}")


def field_curves(res, t, T, dt, wct_max, dp_max, path, tnav=None):
    """res / tnav: {name: dict(qo, qw, qi, pavg) (T2,)}. Solid = tNavigator, dashed = PINO (if tnav given).
    Pressure panel: change of the mean pressure from step T (the constraint: >= -dp_max)."""
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    th = np.concatenate([[t[T - 1]], t[T:]])
    for src, R, ls in (("tNavigator", tnav, "-"), ("PINO", res, "--" if tnav else "-")):
        if R is None:
            continue
        for nm, r in R.items():
            c = _c(nm)
            lab = f"{_l(nm)} ({src})" if tnav else _l(nm)
            wct = r["qw"] / (r["qo"] + r["qw"] + 1e-9)
            cum = np.concatenate([[0.0], np.cumsum(r["qo"][T:] * dt) / 1e3])
            axs[0, 0].plot(t, r["qo"], ls, color=c, lw=1.7)
            axs[0, 1].plot(th, cum, ls, color=c, lw=1.7, label=lab)
            axs[1, 0].plot(t, wct, ls, color=c, lw=1.7)
            axs[1, 1].plot(th, r["pavg"][T - 1:] - r["pavg"][T - 1], ls, color=c, lw=1.7)
    axs[1, 0].axhline(wct_max, color="k", lw=1.2, ls="-.", label=f"limit {wct_max}")
    axs[1, 0].legend(fontsize=8, loc="upper left")
    if dp_max is not None:
        axs[1, 1].axhline(-dp_max, color="k", lw=1.2, ls="-.", label=f"limit -{dp_max:g} bar")
        axs[1, 1].legend(fontsize=8)
    for ax, yl, full in zip(axs.flat, ("Field oil rate (m$^3$/d)", "Cumulative oil after step T (10$^3$ m$^3$)",
                                       "Field water cut (-)", "Mean pressure change from step T (bar)"),
                            (True, False, True, False)):
        _horizon(ax, t, T)
        ax.set_xlim(0 if full else t[T - 1] - 45, t[-1] + 45)
        ax.set_xlabel("Time (days)"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    axs[0, 1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, path)


def sw_maps(rows, names, step, path, vmin=0.2, vmax=0.8):
    """rows: {row label: {name: Sw (nx, ny)}}."""
    nr, nc = len(rows), len(names)
    fig, axs = plt.subplots(nr, nc, figsize=(2.9 * nc + 0.6, 2.8 * nr), squeeze=False)
    for i, (rl, R) in enumerate(rows.items()):
        for j, nm in enumerate(names):
            ax = axs[i, j]
            im = ax.imshow(R[nm].T, origin="lower", cmap="jet", vmin=vmin, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(_l(nm), fontsize=10)
            if j == 0:
                ax.set_ylabel(rl, fontsize=10)
        fig.colorbar(im, ax=list(axs[i]), fraction=0.02, pad=0.01, label="Sw")
    fig.suptitle(f"Water saturation at step {step}")
    _save(fig, path)
