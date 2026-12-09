# NeuroFlow-Lite: predicting Alzheimer's brain atrophy on Runpod

**Team:** Leonida Lumburovska — lealumburovska@gmail.com — University of Zurich (UZH) & ZHAW Centre for AI
**Paper:** *Recovering Progression Beyond the Identity Shortcut: A Schrödinger Bridge Framework for Longitudinal Brain-MRI* (Lumburovska, Moreira, Bogojeska — DGM4MICCAI 2026)

## In one paragraph

Given a brain MRI, a patient's clinical data (age, sex, MMSE, dementia stage CDR) and a time
horizon Δt, the model generates the brain **Δt months later**. The trap the paper identifies:
follow-up scans look almost identical to the baseline, so models learn to just **copy the input**,
and standard image metrics (SSIM) still score them as excellent. The paper's fix is a conditional
**Schrödinger bridge** plus an evaluation that checks directly whether a model beats copying.
The paper used ADNI (private data), so this project **re-runs the method end to end on public data (OASIS-1) on a Runpod GPU**.

## Results (32 unseen subjects, 128 scan pairs)

| Brain region | Error if we just copy the scan | Model error | Model beats copying | Correlation with true change |
|---|---|---|---|---|
| Hippocampus | 32 mm³ | **12 mm³** | 85% | 0.91 |
| Ventricles | 1956 mm³ | **642 mm³** | 82% | 0.91 |
| Whole brain | 16103 mm³ | **3063 mm³** | 86% | 0.97 |

- **SSIM can't tell copying from real prediction** (0.978 vs 0.993); the paper's region-volume test can.
- **The model responds to time:** predicted atrophy grows steadily with Δt and has the right direction in 95–100% of cases.
- **The model responds to diagnosis:** for the same brain at 36 months, predicted hippocampal loss is −0.1% (CDR 0), −6.5% (CDR 0.5) and −16.2% (CDR 1).

![Predicted follow-ups for one held-out Alzheimer's patient](results/progression.png)
*One held-out patient (CDR 1). Top: predicted scans at +12…60 months. Below: predicted change (blue = tissue loss, red = gain). Ventricles enlarge and the brain shrinks over time.*

![Predicted vs true change over time](results/dt_response.png)
*Predicted (solid) vs true (dashed) volume change for 8 held-out patients, as Δt grows. Copying the scan would be a flat line at 0.*

Full numbers: [`results/report.md`](results/report.md) · run log: [`results/log.txt`](results/log.txt)

## How Runpod is used

`python rp.py launch` calls the **Runpod REST API** to start an **H100 GPU pod**. The pod then runs everything with no manual steps:

1. downloads 108 public OASIS-1 brain scans and preprocesses them (~2 min)
2. trains the model for 10 min, generating training pairs on the GPU as it goes
3. runs the paper's evaluation and saves the tables and figures above
4. shows live progress at `https://<podId>-8000.proxy.runpod.net/log.txt`

`python rp.py fetch <podId>` downloads the results and `python rp.py stop <podId>` shuts the pod down. One full run takes ~16 minutes and costs ~$1.

## Run it

You need only Python 3 and a Runpod API key. The launcher uses just the standard library, so there is nothing to install on your laptop.

```bash
git clone https://github.com/lumburovska-lea/neuroflow-runpod && cd neuroflow-runpod
echo "RUNPOD_API_KEY=..." > .env      # gitignored, never committed
python3 rp.py launch                  # prints pod id + live log URL (~16 min to DONE)
python3 rp.py fetch <podId>           # results land in results/
python3 rp.py stop <podId>
```

**Change the experiment with one flag:**

```bash
python3 rp.py launch --discs 1 2 3 4 5 6 7 8 9 10 11 12   # all 416 OASIS subjects instead of 108
python3 rp.py launch --minutes 30                          # bigger training budget
python3 rp.py launch --gpu "NVIDIA GeForce RTX 4090"       # cheaper GPU; falls back automatically if sold out
```

Numbers vary slightly between runs because training is time-budgeted.

## What's in the code

| File | Paper step |
|---|---|
| `nflite/synth.py` | Step 3: synthetic Alzheimer's atrophy (hippocampus shrinks, ventricles grow, brain shrinks) at a speed set by CDR, MMSE, age and Δt |
| `nflite/bridge.py` | Step 2: conditional Schrödinger-bridge training and sampling. Step 4: anti-copying losses |
| `nflite/model.py` | The network (3D UNet conditioned on clinical data and Δt) |
| `nflite/biomarkers.py` | Measures hippocampus, ventricle and whole-brain volume, applied the same way to real and predicted scans |
| `scripts/run_all.py` | The full pipeline that runs on the pod: data, training, evaluation, figures |
| `rp.py` | Runpod launcher |

## Differences from the paper

- **Synthetic follow-ups.** OASIS-1 has one scan per person, so follow-ups are simulated, as in the paper's pretraining step. These results show the method learns time- and diagnosis-dependent progression and beats copying. They are not a clinical accuracy claim.
- **Smaller setup.** It works on 2 mm images instead of a VAE latent space, uses a UNet instead of a DiT, and trains for 10 minutes.
- **CDR 2 is under-predicted.** OASIS has almost no CDR 2 patients.

## Disclosure, data and licence

Built at NeurIPS 2026. All code here is new. It re-implements my earlier private research code (*NeuroFlow*, ADNI-based); `nflite/synth.py` is adapted from it. No ADNI data or weights are used.
OASIS-1 (Marcus et al., 2007) is downloaded at run time and not redistributed. Code licence: MIT.
