# Control-Conditioned-Physics-Informed-Neural-Operator[README.md](https://github.com/user-attachments/files/36600800/README.md)
# Conditional_PINO — 2D oil-water test of the "pre-train x anchor" workflow

80 x 80 x 1 grid, 9 producers (BHP) + 4 injectors (water rate), 20 x 90 d.
Porosity by SGS conditioned on the 13 well cells; k = K_ref exp(b (phi - phi_ref)).

```
Conditional_PINO/
├── config/        geology.yaml, simulation.yaml, ldm.yaml, dataset.yaml, pino.yaml   (copied to runs/<wd>/config/ on first use)
├── src/
│   ├── geology/     SGS, true model, hard data, figures
│   ├── simulation/  Eclipse / tNavigator writers and readers
│   ├── ldm/         2D VAE + latent diffusion with hard-data loss
│   ├── pino/        conditional U-FNO + Peaceman well head + physics residuals (FV / PDE / water balance)
│   └── utils/       logging
├── scripts/       shell / SLURM wrappers
└── runs/<wd>/     everything a working_dir produces
```

Run every command from this directory.

| step | command | output |
|---|---|---|
| 0a. truth + hard data | `python -m src.geology.make_truth --working_dir t1` | `runs/t1/geology/` |
| 0b. truth case | `python -m src.simulation.make_base_case --working_dir t1` | `runs/t1/simulation/base/` |
| 0c. simulate truth | `sbatch --export=ALL,WD=t1 scripts/run_base_case.slurm` | tNavigator results in `base/`, log in `runs/logs/` |
| 0d. read + plot truth | `python -m src.simulation.read_case --working_dir t1 --case base` | `base/results.npz`, `base/figures/` |
| 1a. prior SGS set | `sbatch scripts/make_prior.slurm` (or `python -m src.geology.make_prior --working_dir t1 --n 3000`) | `runs/t1/geology/prior/` |
| 1b. 2D VAE (hard-data reconstruction term) | `sbatch scripts/train_vae.slurm` | `runs/t1/ldm/vae/` |
| 1b'. nugget statistics of the VAE | `python -m src.ldm.nugget --working_dir t1` | `ldm/vae/nugget.json`, `figures/residual_autocorrelation` |
| 1c. latent diffusion U-Net + hard-data loss | `sbatch scripts/train_unet.slurm` | `runs/t1/ldm/unet/` |
| 1d. sample + check the LDM (+ nugget) | `sbatch scripts/sample.slurm` | `runs/t1/ldm/samples/` |
| 2a. dataset cases (LDM geology + random controls) | `python -m src.simulation.make_dataset --working_dir t1` | `runs/t1/dataset/cases/`, `inputs.npz` |
| 2b. simulate the dataset | `sbatch --export=ALL,WD=t1 scripts/run_dataset.slurm` | `CASE_xxxx/` results + DONE |
| 2c. collect | `python -m src.simulation.collect_dataset --working_dir t1` | `runs/t1/dataset/data/` |
| 3u. unlabelled inputs (LDM + random controls, no simulation) | `python -m src.pino.make_unlabelled --working_dir t1` | `runs/t1/unlabelled/` |
| 3p. residual floor of the tNavigator data | `python -m src.pino.physics_check --working_dir t1` | `runs/t1/pino/physics_check/` |
| (3u + 3p in one job) | `sbatch scripts/make_unlabelled.slurm` | |
| 3a. train (200 labelled + 8000 unlabelled, FV residual) | `python -m src.pino.train --working_dir t1 --run_name L200_fv` | `runs/t1/pino/L200_fv/` |
| 3a'. baseline: same 200 labelled, data only | `python -m src.pino.train --working_dir t1 --run_name L200_data --physics off` | `runs/t1/pino/L200_data/` |
| 3b. evaluate vs tNavigator | `python -m src.pino.evaluate --working_dir t1 --run_name L200_fv` | `runs/t1/pino/L200_fv/eval/` |

Physics options (`config/pino.yaml`, `physics.type` or `--physics`): `fv_residual` (two-point-flux finite volume,
as the simulator), `fd_pde` (continuous equations of the PINO paper, central differences), `water_balance`, `off`.
Runs with the same `data.labelled_seed` use the same labelled cases (`labelled_cases.txt`).
| 4. conditional diffusion inversion | (later) | |

`bash scripts/step0_truth.sh t1` runs 0a and 0b.

### Time-stepping conditional operator (model.type: step)

`src/pino/step_model.py`: one 2D U-FNO advances (P, Sw) by one report step from the previous state,
the static fields and the controls of that step (well maps + ln-cone maps); the forecast is the rollout
from the initial state. Trained with scheduled sampling (teacher forcing decaying to free rollout),
gradient checkpointing per step; physics residual on the rolled-out sequence.

    sbatch scripts/pino_run.slurm T200_w0 --model step --n_labelled 200 --physics off
    python -m src.pino.compare_runs --working_dir t1 --name step1 --runs S200_w0 T200_w0 ...

## Step 4 - history matching: guided diffusion (DPS) with the LDM prior + Conditional PINO

No new network is trained: every DDIM step of the LDM is pushed along -grad ||r||, r = whitened
residual of the PINO wells of the decoded estimate x0_hat (+ hard data), with a trust region
(src/inversion/dps.py). Observations = tNavigator response of the true model (simulation/base) over
the first history_steps report steps + noise; sigma_tot includes the PINO test error (config/inversion.yaml).

| step | command | output |
|---|---|---|
| 4a. DPS posterior | `python -m src.inversion.run_dps --working_dir t1 --name dps_z1` | `runs/t1/inversion/dps_z1/` |
| 4b. tNavigator cases of the posterior | `python -m src.inversion.validate --working_dir t1 --name dps_z1 --stage write` | `.../dps_z1/tnav/cases/` |
| 4b. run them | `sbatch --array=1-25 --export=ALL,WD=t1,SIM_DIR=runs/t1/inversion/dps_z1/tnav/cases,LIST=runs/t1/inversion/dps_z1/tnav/case_list.txt,NTASKS=25 scripts/run_dataset.slurm` | |
| 4b. compare | `python -m src.inversion.validate --working_dir t1 --name dps_z1 --stage collect` | `.../dps_z1/tnav/` |

### Step 4 - method C: RML ensemble in the LDM noise space (+ ES-MDA baseline)

DPS (4a) leaves the prior manifold on real data. Method C keeps every member on it: each member is a DDIM
starting noise u_j (deterministic DDIM, 20 steps -> VAE decoder -> PINO), optimised by Adam on
1/2 ||(d(u) - d_obs - sigma_tot eps_j) / sigma_tot||^2 + lam/2 ||u - u0_j||^2 + hard-data term.
ES-MDA uses the same u space, forward model, observations and noise (only the update differs).

| step | command | output |
|---|---|---|
| RML ensemble | `python -m src.inversion.run_rml --working_dir t1 --name rml1` | `runs/t1/inversion/rml1/` |
| ES-MDA baseline | `python -m src.inversion.run_esmda --working_dir t1 --name esmda1` | `runs/t1/inversion/esmda1/` |
| compare | `python -m src.inversion.compare --working_dir t1 --runs esmda1 rml1 dps_z03` | `runs/t1/inversion/compare.log/.csv` |
| sbatch | `sbatch scripts/run_inv.slurm rml rml1` / `sbatch scripts/run_inv.slurm esmda esmda1` | `runs/logs/inv_*` |

Settings: `config/inversion.yaml`, sections `rml:` and `esmda:`; tNavigator check of a posterior with `src.inversion.validate` as for DPS.

### Step 5 - prediction beyond the training horizon (T = 20 -> 25)

Operators trained with `step.time_input: false` (no t / T channel, autonomous step) can be rolled out over any
number of report steps.

| step | command | output |
|---|---|---|
| blind cases, 20 + 5 steps | `python -m src.simulation.make_extension --working_dir t1 --name ext25 --n 20 --extra_steps 5` | `runs/t1/extrapolation/ext25/cases` |
| tNavigator | `sbatch --array=1-20 --export=ALL,WD=t1,SIM_DIR=runs/t1/extrapolation/ext25/cases,LIST=runs/t1/extrapolation/ext25/case_list.txt,NTASKS=20 scripts/run_dataset.slurm` | `cases/EXT_xxxx` |
| PINO vs tNavigator | `python -m src.pino.extrapolate --working_dir t1 --name ext25 --runs F800_w0 F800_w01` | `ext25/eval_<runs>/` (per-step RMSE, wells, fields) |

Physics loss beyond the horizon (no new simulations): `--set unlabelled.extra_steps=5` rolls the unlabelled cases
out over 25 steps with new random controls for the last 5; `--init_from RUN` starts from a trained run (fine-tuning).

### Step 6 - well-control optimisation beyond the training horizon (steps 21-30)

One test case (its own controls on steps 1..20); the optimiser sets injector rates and producer BHPs on
steps 21..30 (2 periods x 13 wells = 26 variables, training ranges) to maximise the cumulative oil, with
field water cut <= 0.90, total injection <= 1200 m3/d and a mean pressure drop <= 10 bar
(`config/optimization.yaml`). PSO and GA, 3 seeds each, ~2440 PINO evaluations per seed; the optimum and
the baselines (hold, max drawdown) are checked with tNavigator.

| step | command | output |
|---|---|---|
| PSO (GPU) | `python -m src.optimization.run_opt --working_dir t1 --algo pso --name opt1` | `runs/t1/optimization/opt1/pso/` |
| GA (GPU) | `python -m src.optimization.run_opt --working_dir t1 --algo ga --name opt1` | `opt1/ga/` |
| tNavigator cases + PINO figures | `python -m src.optimization.make_cases --working_dir t1 --name opt1` | `opt1/cases`, `opt1/figures/` |
| tNavigator | `sbatch --array=1-4 --export=ALL,WD=t1,SIM_DIR=runs/t1/optimization/opt1/cases,LIST=runs/t1/optimization/opt1/case_list.txt,NTASKS=4 scripts/run_dataset.slurm` | `cases/OPT_xxx` |
| PINO vs tNavigator | `python -m src.optimization.validate --working_dir t1 --name opt1` | `opt1/summary.csv`, `opt1/figures/` |

Or `sbatch scripts/run_opt.slurm pso opt1` / `sbatch scripts/run_opt.slurm ga opt1`. Other limits: `--wct_max 0.95 --name opt_w95`.
