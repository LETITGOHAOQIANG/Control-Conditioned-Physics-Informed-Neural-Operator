"""
Derivative-free optimisers on [0, 1]^D, maximisation with constraints by Deb's feasibility rules:
    a feasible point beats an infeasible one; two feasible points: larger objective;
    two infeasible points: smaller total violation.
evaluate(X (n, D)) -> (f (n,), v (n,)), v = 0 when feasible. All candidates of an iteration are
evaluated in one call (one batched PINO rollout).
"""

from __future__ import annotations

import time

import numpy as np


def better(f1, v1, f2, v2):
    return (v1 < v2) | ((v1 == v2) & (f1 > f2))


def ranking(f, v):
    """Indices from best to worst (Deb)."""
    return np.lexsort((-f, v))


def _record(hist, it, n_eval, f, v, bf, bv, t0):
    feas = v <= 0
    hist.append({"iter": it, "n_eval": n_eval, "best_obj": float(bf), "best_viol": float(bv),
                 "best_feasible": bool(bv <= 0), "pop_feasible_frac": float(feas.mean()),
                 "pop_mean_obj_feasible": float(f[feas].mean()) if feas.any() else float("nan"),
                 "time_s": time.time() - t0})


def pso(evaluate, D, rng, n_particles=40, iters=60, w=(0.9, 0.4), c1=1.5, c2=1.5, vmax=0.2, x0=None, log=None):
    """Global-best PSO, linearly decreasing inertia, velocity clamp, absorbing bounds."""
    t0 = time.time()
    n = int(n_particles)
    X = rng.random((n, D))
    if x0 is not None:
        X[:len(x0)] = x0
    V = rng.uniform(-vmax, vmax, (n, D))
    f, v = evaluate(X)
    P, pf, pv = X.copy(), f.copy(), v.copy()
    g = ranking(pf, pv)[0]
    hist = []
    _record(hist, 0, n, f, v, pf[g], pv[g], t0)
    for it in range(1, int(iters) + 1):
        wi = w[0] + (w[1] - w[0]) * (it - 1) / max(int(iters) - 1, 1)
        r1, r2 = rng.random((2, n, D))
        V = np.clip(wi * V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X), -vmax, vmax)
        X = X + V
        out = (X < 0) | (X > 1)
        X = np.clip(X, 0, 1)
        V[out] = 0.0
        f, v = evaluate(X)
        imp = better(f, v, pf, pv)
        P[imp], pf[imp], pv[imp] = X[imp], f[imp], v[imp]
        g = ranking(pf, pv)[0]
        _record(hist, it, n * (it + 1), f, v, pf[g], pv[g], t0)
        if log is not None and (it % 10 == 0 or it == iters):
            log(f"  PSO it {it:3d}: best {pf[g]:.4g} (viol {pv[g]:.3g}), feasible {np.mean(v <= 0):.2f}")
    return P[g], pf[g], pv[g], hist


def _sbx(a, b, eta, rng):
    u = rng.random(a.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
    c2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)
    return np.clip(c1, 0, 1), np.clip(c2, 0, 1)


def _poly_mutation(X, eta, pm, rng):
    m = rng.random(X.shape) < pm
    u = rng.random(X.shape)
    d = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    return np.clip(np.where(m, X + d, X), 0, 1)


def ga(evaluate, D, rng, pop=40, gens=60, pc=0.9, eta_c=15.0, eta_m=20.0, pm=None, x0=None, log=None):
    """Real-coded GA: binary tournament (Deb), SBX crossover, polynomial mutation, (mu + lambda) survival."""
    t0 = time.time()
    n = int(pop) + int(pop) % 2
    pm = 1.0 / D if pm is None else float(pm)
    X = rng.random((n, D))
    if x0 is not None:
        X[:len(x0)] = x0
    f, v = evaluate(X)
    hist = []
    b = ranking(f, v)[0]
    _record(hist, 0, n, f, v, f[b], v[b], t0)
    for g in range(1, int(gens) + 1):
        i, j = rng.integers(0, n, (2, n))
        win = np.where(better(f[i], v[i], f[j], v[j]), i, j)
        pa, pb = X[win[0::2]], X[win[1::2]]
        cross = rng.random(len(pa)) < pc
        ca, cb = _sbx(pa, pb, eta_c, rng)
        ca = np.where(cross[:, None], ca, pa)
        cb = np.where(cross[:, None], cb, pb)
        C = _poly_mutation(np.vstack([ca, cb]), eta_m, pm, rng)
        fc, vc = evaluate(C)
        XA, fA, vA = np.vstack([X, C]), np.concatenate([f, fc]), np.concatenate([v, vc])
        keep = ranking(fA, vA)[:n]
        X, f, v = XA[keep], fA[keep], vA[keep]
        _record(hist, g, n * (g + 1), fc, vc, f[0], v[0], t0)
        if log is not None and (g % 10 == 0 or g == gens):
            log(f"  GA gen {g:3d}: best {f[0]:.4g} (viol {v[0]:.3g}), offspring feasible {np.mean(vc <= 0):.2f}")
    return X[0], f[0], v[0], hist
