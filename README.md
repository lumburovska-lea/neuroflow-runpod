# NeuroFlow-Lite on Runpod
### Recovering progression beyond the identity shortcut — a conditional Schrödinger bridge for longitudinal brain MRI, reproduced on public data

**Team:** Leonida Lumburovska — lealumburovska@gmail.com — University of Zurich (UZH) & ZHAW Centre for Artificial Intelligence

**Source paper:** L. Lumburovska, P. Moreira, J. Bogojeska. *Recovering Progression Beyond the Identity Shortcut: A Schrödinger Bridge Framework for Longitudinal Brain-MRI.* DGM4MICCAI 2026.

---

## The research problem

Given a baseline brain MRI, a patient's clinical covariates and a horizon Δt, predict
the follow-up scan. Consecutive scans of the same person are nearly identical, so
conditional generators silently learn to **copy the baseline** — and SSIM / PSNR / FID
rate that copy as excellent. The paper (i) frames the task as stochastic transport with
an **Image-to-Image Schrödinger Bridge (I²SB)** conditioned on covariates and Δt,
(ii) adds **anti-identity losses**, and (iii) proposes a **collapse-aware evaluation
protocol**: an explicit *identity floor* and a *Δt-response test*.

The paper was trained on ADNI, which is **not public** — so neither the data nor the
ADNI-trained weights can be shared. This project rebuilds the method end-to-end on
**public data**, running entirely on **Runpod**.

## What this project does

| Paper | NeuroFlow-Lite (this repo) |
|---|---|
| ADNI longitudinal T1w (private) | **OASIS-1** public T1w (skull-stripped, atlas-registered, FSL tissue maps; age, sex, MMSE, CDR incl. very-mild→moderate AD) |
| Step 3: synthetic AD atrophy pretraining (diffeomorphic warps: hippocampal shrinkage, ventricular expansion, cortical thinning, global atrophy, scaled by Δt and stage) | Same simulator, batched on GPU, generating **infinite** pairs on-the-fly; the covariate→rate model is the *known ground truth* (`nflite/synth.py`) |
| Step 2: conditional I²SB, `z_t ~ N((1-t)z0 + t z1, σ²t(1-t))`, target `z1 − z0`, x0 concatenated, CFG null token, Heun sampler | Identical objective and sampler (`nflite/bridge.py`) on the 2 mm image grid; 3D UNet with FiLM (AdaLN-style) conditioning + attention bottleneck instead of a 12-block DiT on MAISI latents (`nflite/model.py`) |
| Step 4: anti-identity losses (biomarker consistency, identity hinge, Δ-map) | Differentiable ROI-volume consistency + identity hinge, ramped in for the final 25% of training. The Δ-map head is subsumed: our velocity target *is* the Δ-map |
| FastSurfer ROI volumes | Differentiable soft tissue classifier calibrated per subject on FSL-FAST labels, applied identically to baseline, truth and prediction (`nflite/biomarkers.py`) |
| Evaluation: identity floor (ROI MAE, win rate, change-correlation, SSIM) + Δt-response (direction, monotonicity ρ, 2×Δt scaling) | Same protocol on held-out OASIS subjects, plus a CDR counterfactual (`scripts/run_all.py`) |

Because ground truth comes from a known simulator, we can verify exactly what the paper
could only estimate: does the model read Δt and CDR, and does it beat copying?

## How Runpod is used

`rp.py` is a small Runpod **REST v2** client. `python rp.py launch` provisions an
**H100 80GB pod** (`runpod/pytorch` image) whose start command:

1. clones this repo,
2. streams OASIS-1 discs straight from the source into the pod (data is never committed),
3. preprocesses ~120 subjects in parallel,
4. trains the conditional bridge for a fixed GPU budget (10 min, bf16, EMA) with on-GPU synthetic pair generation,
5. runs the full identity-floor / Δt-response / counterfactual evaluation,
6. serves live logs and results through Runpod's HTTP proxy
   (`https://<podId>-8000.proxy.runpod.net/log.txt`).

`python rp.py fetch <podId>` pulls `metrics.json`, `report.md` and the figures into
`results/`; `python rp.py stop <podId>` terminates the pod. A full run costs roughly
**$1–2** of credits.

## Results

See [`results/report.md`](results/report.md) (auto-generated on the pod) and figures:

![progression](results/progression.png)
![dt response](results/dt_response.png)

RESULTS_PLACEHOLDER

## Build & run

```bash
git clone https://github.com/lumburovska-lea/neuroflow-runpod && cd neuroflow-runpod
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
echo "RUNPOD_API_KEY=..." > .env          # never commit this (it is gitignored)
python rp.py launch --minutes 10          # prints pod id + live log URL
python rp.py fetch <podId>                # results/ : metrics.json, report.md, figures
python rp.py stop <podId>
```

Local/CPU smoke test (needs a few preprocessed OASIS subjects in `<data>/bank`):

```bash
python scripts/run_all.py --data <data> --out out --minutes 0.5 --base 8 --steps 2
```

## Repository layout

```
nflite/data.py         OASIS-1 download (streamed) + 2 mm preprocessing + CDR-stratified subject split
nflite/synth.py        GPU synthetic atrophy simulator (stationary velocity field, scaling & squaring)
nflite/model.py        conditional 3D UNet velocity field, covariate encoder, CFG null token
nflite/bridge.py       I²SB loss, anti-identity terms, Heun sampler with guidance
nflite/biomarkers.py   differentiable ROI volumes (hippocampus, ventricles, whole brain)
scripts/run_all.py     end-to-end pipeline: data → train → evaluate → report/figures
rp.py                  Runpod REST v2 launcher / fetcher
```

## Honest scope & limitations

* Pairs are **synthetic** (as in the paper's Step 3 pretraining); OASIS-1 is cross-sectional, so
  there is no real-pair fine-tuning stage here. Results measure whether the bridge learns
  covariate- and Δt-conditional progression and beats the identity floor, not clinical accuracy.
* Image space at 2 mm instead of MAISI latents; UNet instead of DiT; ROI volumes from a soft
  tissue model in fixed atlas ROIs instead of FastSurfer (hippocampus is proxied by tissue in a
  6 mm core around the hippocampal centroid).
* Short GPU budget (10 minutes) — a hackathon-scale reproduction.

## Prior work disclosure

Built during NeurIPS 2026 (Dec 9). All code in this repository was written for the hackathon.
It re-implements ideas from my pre-existing private research code base *NeuroFlow*
(ADNI-based, not public); the synthetic atrophy simulator in `nflite/synth.py` is adapted from
NeuroFlow's `atrophy_warp.py` (rewritten for batched GPU sampling, subject-specific ventricle
centres, and an explicit forward/inverse warp convention). No ADNI data or ADNI-trained weights
are used or distributed.

## Data & licence

OASIS-1: Marcus et al., *Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI
Data in Young, Middle Aged, Nondemented, and Demented Older Adults*, J. Cogn. Neurosci. 2007.
Data is downloaded at run time under the OASIS data-use terms and is not redistributed.
Code: MIT licence (see `LICENSE`).
