"""
Well-control optimisation problem on one test case, evaluated with the trained PINO.

The case keeps its own controls on steps 1..T (history); the optimiser sets the controls of
steps T+1 .. T+H (H = horizon_steps), piecewise constant over n_periods:
    x in [0, 1]^(n_periods * (n_inj + n_prod))   ->  injector rates (m3/d), producer BHPs (bar)
The PINO is rolled out freely from the initial state over T + H steps (no t / T input).
"""

from __future__ import annotations

import logging
import time as _time

import numpy as np
import torch
import yaml

from src.geology.config import GeologyConfig, run_config
from src.geology.sgs2d import perm_from_poro
from src.pino.config import PinoConfig
from src.pino.data import PinoData
from src.pino.train import forward, load_model
from src.simulation.eclipse import SimulationConfig
from src.simulation.make_extension import extended_config

logger = logging.getLogger(__name__)
KEYS = ("WOPR", "WWPR", "WWCT", "WBHP", "WWIR")


def load_opt_config(working_dir, config_dir="config", overrides=None):
    d = yaml.safe_load(open(run_config(working_dir, "optimization.yaml", config_dir), encoding="utf-8"))
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        sec, _, key = k.partition(".")
        if key:
            d[sec][key] = v
        else:
            d[sec] = v
    return d


def field_metrics(qo, qw, qi, pavg, T, dt, cfg, p_ref):
    """Objective and constraint violation from field series (..., T + H) (numpy or torch).

    qo, qw, qi: field oil / water production and water injection rates (m3/d); pavg: mean pressure (bar);
    p_ref: scale of the pressure violation (bar).
    Returns obj (...), viol (...) (0 = feasible), wct (..., T + H), pieces (dict of (...)).
    """
    xp = torch if torch.is_tensor(qo) else np
    c = cfg["constraints"]
    sl = slice(T, None)
    wct = qw / (qo + qw + 1e-9)
    if cfg["objective"] == "npv":
        e = cfg["economics"]
        H = qo.shape[-1] - T
        yrs = dt * np.arange(1, H + 1) / 365.0                        # years after step T
        disc = (1.0 + float(e["discount"])) ** (-yrs)
        disc = torch.as_tensor(disc, dtype=qo.dtype, device=qo.device) if xp is torch else disc
        cash = (float(e["oil_price"]) * qo[..., sl] - float(e["water_cost"]) * qw[..., sl]
                - float(e["inj_cost"]) * qi[..., sl]) * dt
        obj = (cash * disc).sum(-1) / 1e6                             # M$
    else:
        obj = (qo[..., sl] * dt).sum(-1) / 1e3                        # 10^3 m3
    v_wct = (wct[..., sl] - float(c["wct_max"])).clip(min=0).amax(-1) if xp is torch else \
        np.clip(wct[..., sl] - float(c["wct_max"]), 0, None).max(-1)
    viol = v_wct / float(c["wct_max"])
    pieces = {"wct": v_wct}
    if c.get("p_avg_drop_max_bar") is not None:
        # pressure drop over the horizon, relative to the evaluator's own p_avg at step T
        # (PINO vs PINO, tNavigator vs tNavigator: a bias of the PINO at step T does not shift the limit)
        pmin = pavg[..., T - 1:T] - float(c["p_avg_drop_max_bar"])
        v_p = (pmin - pavg[..., sl]).clip(min=0).amax(-1) if xp is torch else \
            np.clip(pmin - pavg[..., sl], 0, None).max(-1)
        viol = viol + v_p / float(p_ref)
        pieces["p_avg"] = v_p
    return obj, viol, wct, pieces


class Problem:
    def __init__(self, working_dir, config_dir="config", overrides=None, device=None, load_net=True):
        self.wd = working_dir
        self.cfg = cfg = load_opt_config(working_dir, config_dir, overrides)
        run = f"runs/{working_dir}"
        self.gcfg = GeologyConfig(run_config(working_dir, "geology.yaml", config_dir), run)
        self.scfg = SimulationConfig(run_config(working_dir, "simulation.yaml", config_dir))
        self.T = int(self.scfg.schedule.n_steps)
        self.H = int(cfg["horizon_steps"])
        self.T2 = self.T + self.H
        self.dt = float(self.scfg.schedule.dt_days)
        self.s2 = extended_config(self.scfg, self.T2)
        self.nper = int(cfg["n_periods"])
        assert self.H % self.nper == 0, "horizon_steps must be a multiple of n_periods"
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

        root = self.gcfg.working_dir / "dataset"
        inp = np.load(root / "inputs.npz")
        wl = np.load(root / "data" / "wells.npz")
        self.injectors = [str(w) for w in inp["injectors"]]
        self.producers = [str(w) for w in inp["producers"]]
        self.ni, self.np_ = len(self.injectors), len(self.producers)
        self.names = [str(w) for w in wl["wells"]]
        self.pi = [self.names.index(w) for w in self.producers]
        self.ii = [self.names.index(w) for w in self.injectors]
        self.case = self._select_case(inp, wl)
        n = self.case
        self.poro = np.asarray(inp["poro"][n], np.float32)
        self.permx = perm_from_poro(self.poro, self.gcfg).astype(np.float32)
        self.hist = {k: np.asarray(inp[k][n]) for k in ("inj_rate", "prod_bhp", "inj_open", "prod_open")}
        self.tnav_hist = {k: np.asarray(wl[k][n]) for k in KEYS}
        self.D = self.nper * (self.ni + self.np_)
        b = cfg["bounds"]
        self.lo = np.array([b["inj_rate_m3d"][0]] * self.ni + [b["prod_bhp_bar"][0]] * self.np_, np.float32)
        self.hi = np.array([b["inj_rate_m3d"][1]] * self.ni + [b["prod_bhp_bar"][1]] * self.np_, np.float32)
        self.n_eval = 0
        self.t_eval = 0.0
        if load_net:
            self._load_net(config_dir)

    # ── setup ────────────────────────────────────────────────────────────────
    def _select_case(self, inp, wl):
        if self.cfg.get("case") is not None:
            n = int(self.cfg["case"])
            logger.info(f"case {n} (given)")
            return n
        test = np.asarray(inp["test"])
        test = test[np.asarray(wl["ok"])[test]]
        qo = wl["WOPR"][test][:, self.pi, self.T - 1].sum(1)
        qw = wl["WWPR"][test][:, self.pi, self.T - 1].sum(1)
        wct = qw / (qo + qw + 1e-9)
        k = int(np.argmin(np.abs(wct - float(self.cfg["select_wct"]))))
        logger.info(f"case {test[k]} (test case with field water cut {wct[k]:.3f} at step {self.T}, "
                    f"closest to {self.cfg['select_wct']}; test cases: {wct.min():.2f}..{wct.max():.2f})")
        return int(test[k])

    def _load_net(self, config_dir):
        run = f"runs/{self.wd}"
        pc = PinoConfig(run_config(self.wd, "pino.yaml", config_dir), run, self.cfg["run"],
                        defaults_path=f"{config_dir}/pino.yaml", make_out=False)
        self.data = PinoData(pc.data_root, self.gcfg, self.scfg, pc.out / "stats.json")
        self.net, self.head, _ = load_model(pc.out / "best.pt", self.data, self.gcfg, self.scfg, self.dev)
        if getattr(self.net, "time_input", False):
            logger.warning(f"{self.cfg['run']} was trained with the t / T input: t / T > 1 beyond step {self.T}")
        X = self.data.input_tensor(self.poro, self.permx, self.hist["inj_rate"], self.hist["prod_bhp"],
                                   self.hist["inj_open"], self.hist["prod_open"])
        self.X = torch.from_numpy(np.asarray(X, np.float32)).to(self.dev)[None]
        self.K = torch.from_numpy(self.permx).to(self.dev)[None]
        self.phi = torch.from_numpy(self.poro).to(self.dev)

    # ── controls ─────────────────────────────────────────────────────────────
    def decode(self, x):
        """x (B, D) in [0, 1] -> controls of the horizon (B, n_w, H) [inj rates; prod BHPs], open flags."""
        x = np.clip(np.atleast_2d(x), 0, 1).reshape(-1, self.nper, self.ni + self.np_)
        u = self.lo + x * (self.hi - self.lo)                          # (B, nper, n_w)
        cap = self.cfg["constraints"].get("inj_total_max_m3d")
        if cap is not None:                                           # projection onto sum(q) <= cap
            q = u[..., :self.ni]
            lo = self.lo[:self.ni]
            s = q.sum(-1, keepdims=True)
            f = np.clip((float(cap) - lo.sum()) / np.maximum(s - lo.sum(), 1e-9), None, 1.0)
            u[..., :self.ni] = np.where(s > cap, lo + (q - lo) * f, q)
        u = np.repeat(u.transpose(0, 2, 1), self.H // self.nper, axis=2)   # (B, n_w, H)
        return u.astype(np.float32), np.ones_like(u, dtype=bool)

    def encode(self, u):
        """Controls of the horizon (n_w, H) -> x (D,) (period means, clipped to the bounds)."""
        u = np.asarray(u, np.float32).reshape(self.ni + self.np_, self.nper, -1).mean(-1).T   # (nper, n_w)
        return np.clip((u - self.lo) / (self.hi - self.lo), 0, 1).reshape(-1)

    def baselines(self):
        """{name: (u (n_w, H), open (n_w, H))}."""
        out = {}
        b = self.cfg["baselines"]
        if b.get("hold", True):
            u = np.concatenate([self.hist["inj_rate"][:, -1:], self.hist["prod_bhp"][:, -1:]], 0)
            o = np.concatenate([self.hist["inj_open"][:, -1:], self.hist["prod_open"][:, -1:]], 0)
            out["hold"] = (np.repeat(u, self.H, 1).astype(np.float32), np.repeat(o, self.H, 1).astype(bool))
        if b.get("greedy", True):
            cap = self.cfg["constraints"].get("inj_total_max_m3d")
            q = min(float(cap) / self.ni, float(self.hi[0])) if cap is not None else float(self.hi[0])
            u = np.array([q] * self.ni + [float(self.lo[-1])] * self.np_, np.float32)[:, None]
            out["greedy"] = (np.repeat(u, self.H, 1), np.ones((self.ni + self.np_, self.H), bool))
        return out

    def full_controls(self, u, o):
        """Horizon controls (n_w, H) -> case controls dict (T + H steps) for write_case."""
        ni = self.ni
        c = {"inj_rate": np.concatenate([self.hist["inj_rate"], np.where(o[:ni], u[:ni], 0.0)], 1),
             "prod_bhp": np.concatenate([self.hist["prod_bhp"], u[ni:]], 1),
             "inj_open": np.concatenate([self.hist["inj_open"], o[:ni]], 1),
             "prod_open": np.concatenate([self.hist["prod_open"], o[ni:]], 1), "base": False}
        c["inj_rate"] = c["inj_rate"].astype(self.hist["inj_rate"].dtype)
        c["prod_bhp"] = c["prod_bhp"].astype(self.hist["prod_bhp"].dtype)
        return c

    # ── evaluation ───────────────────────────────────────────────────────────
    @torch.no_grad()
    def rollout(self, U, O, fields=False):
        """U, O (B, n_w, H) -> dict of field series (B, T + H) [+ wells (B, 5, n_wells, T + H), P, S]."""
        B = U.shape[0]
        hc = np.concatenate([np.where(self.hist["inj_open"], self.hist["inj_rate"], 0.0), self.hist["prod_bhp"]], 0)
        ho = np.concatenate([self.hist["inj_open"], self.hist["prod_open"]], 0)
        U = U.copy()
        U[:, :self.ni] = np.where(O[:, :self.ni], U[:, :self.ni], 0.0)        # shut injector -> rate 0
        ctrl = np.concatenate([np.repeat(hc[None], B, 0), U], 2).astype(np.float32)
        opn = np.concatenate([np.repeat(ho[None], B, 0), O], 2).astype(np.float32)
        out = {k: [] for k in ("qo", "qw", "qi", "pavg")}
        if fields:
            out.update(W=[], P=[], S=[])
        bs = int(self.cfg.get("eval_batch", 40))
        t0 = _time.time()
        for s in range(0, B, bs):
            c = torch.from_numpy(ctrl[s:s + bs]).to(self.dev)
            o = torch.from_numpy(opn[s:s + bs]).to(self.dev)
            b = c.shape[0]
            _, _, W, P, S = forward(self.net, self.head, self.data, self.X.expand(b, -1, -1, -1),
                                    self.K.expand(b, -1, -1), c, o)
            out["qo"].append(W[:, 0][:, self.pi].sum(1))
            out["qw"].append(W[:, 1][:, self.pi].sum(1))
            out["qi"].append(W[:, 4][:, self.ii].sum(1))
            out["pavg"].append((P * self.phi).sum((-2, -1)) / self.phi.sum())
            if fields:
                out["W"].append(W); out["P"].append(P); out["S"].append(S)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        self.t_eval += _time.time() - t0
        self.n_eval += B
        return {k: torch.cat(v).float().cpu().numpy() for k, v in out.items()}

    def p_ref(self):
        """tNavigator pore-volume weighted mean pressure at step T (current state of the case)."""
        if not hasattr(self, "_p_ref"):
            P = np.load(self.gcfg.working_dir / "dataset" / "data" / "pressure.npy", mmap_mode="r")
            self._p_ref = float((P[self.case, self.T - 1] * self.poro).sum() / self.poro.sum())
        return self._p_ref

    def metrics(self, r):
        return field_metrics(r["qo"], r["qw"], r["qi"], r["pavg"], self.T, self.dt, self.cfg, self.p_ref())

    def evaluate(self, x):
        """x (B, D) -> objective (B,), violation (B,)."""
        U, O = self.decode(x)
        obj, viol, _, _ = self.metrics(self.rollout(U, O))
        return obj.astype(np.float64), viol.astype(np.float64)

    def describe(self):
        c = self.cfg["constraints"]
        unit = "M$" if self.cfg["objective"] == "npv" else "10^3 m3"
        return (f"case {self.case}, steps {self.T + 1}..{self.T2} ({self.T * self.dt:.0f}..{self.T2 * self.dt:.0f} d), "
                f"{self.D} variables ({self.nper} periods x {self.ni} injector rates + {self.np_} producer BHPs), "
                f"objective {self.cfg['objective']} [{unit}], field WCT <= {c['wct_max']}, "
                f"total injection <= {c.get('inj_total_max_m3d')} m3/d, "
                f"mean pressure drop after step T <= {c.get('p_avg_drop_max_bar')} bar (tNavigator p_avg(T) = {self.p_ref():.1f} bar)")
