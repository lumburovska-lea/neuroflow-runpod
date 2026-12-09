"""End-to-end NeuroFlow-Lite pipeline, run on a Runpod GPU pod.

  1. download public OASIS-1 discs, preprocess to a 2 mm subject bank
  2. train the conditional latent-free I2SB on synthetic atrophy pairs
     (bridge objective, then anti-identity fine-tune)
  3. evaluate with the paper's collapse-aware protocol:
       identity floor (ROI MAE / win rate / change-corr / SSIM)
       Delta-t response test (direction, monotonicity, 2x scaling)
       covariate counterfactual (CDR sweep)
  4. write metrics.json, report.md and figures to --out
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nflite.biomarkers import ROI_NAMES, TissueModel, roi_masks, roi_volumes  # noqa: E402
from nflite.bridge import bridge_loss, sample  # noqa: E402
from nflite.data import download_disc, load_bank, preprocess_subject, split_subjects  # noqa: E402
from nflite.model import BridgeUNet, encode_covariates  # noqa: E402
from nflite.synth import AtrophySimulator, disease_rate, ventricle_centres  # noqa: E402

LOG = None


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(msg + "\n")


# ----------------------------------------------------------------- data
def prepare(args):
    raw, bank = Path(args.data) / "raw", Path(args.data) / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    if not any(bank.glob("OAS1_*.npz")):
        with ProcessPoolExecutor(len(args.discs)) as ex:
            list(ex.map(download_disc, args.discs, [raw] * len(args.discs)))
        dirs = sorted(raw.glob("disc*/OAS1_*_MR1"))
        log(f"downloaded {len(dirs)} subjects; preprocessing")
        with ProcessPoolExecutor(8) as ex:
            ids = list(ex.map(preprocess_subject, dirs, [bank] * len(dirs)))
        log(f"bank: {sum(i is not None for i in ids)} subjects")
    return load_bank(bank)


class Cohort:
    """Subjects stacked on the GPU with everything the simulator needs."""

    def __init__(self, subjects, device):
        self.ids = [s["id"] for s in subjects]
        self.img = torch.tensor(np.stack([s["img"] for s in subjects]))[:, None].to(device)
        self.seg = torch.tensor(np.stack([s["seg"] for s in subjects])).long().to(device)
        c = [s["cov"] for s in subjects]
        f = lambda k: torch.tensor([float(x[k]) for x in c], device=device)
        self.age, self.sex, self.cdr, self.mmse = f("age"), f("sex"), f("cdr"), f("mmse")
        self.rate = torch.tensor([disease_rate(x["cdr"], x["mmse"], x["age"]) for x in c],
                                 device=device)
        self.vc = torch.tensor([ventricle_centres(s["seg"]) for s in subjects], device=device)

    def __len__(self):
        return len(self.ids)

    def cov(self, idx, dt, cdr=None):
        return encode_covariates(self.age[idx], self.sex[idx],
                                 self.cdr[idx] if cdr is None else cdr,
                                 self.mmse[idx], dt)


# ---------------------------------------------------------------- train
def train(args, cohort, sim, device):
    model = BridgeUNet(base=args.base).to(device)
    ema = BridgeUNet(base=args.base).to(device)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    masks = roi_masks(device=device)
    log(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
        f"train subjects {len(cohort)}, budget {args.minutes} min")
    t_start, step = time.time(), 0
    budget = args.minutes * 60
    while time.time() - t_start < budget:
        frac = (time.time() - t_start) / budget
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(len(cohort), (args.batch,), device=device)
        dt = torch.rand(args.batch, device=device) * 54 + 6
        x0 = cohort.img[idx]
        x1 = sim.sample(x0, cohort.rate[idx], dt, vent_centres=cohort.vc[idx])
        anti = None
        if frac > args.anti_start:   # Step 4: anti-identity fine-tune (ramped)
            ramp = min(1.0, (frac - args.anti_start) / 0.1)
            tissue = TissueModel(x0[:, 0], cohort.seg[idx])
            e_norm = 0.8 * (x1 - x0).flatten(1).norm(dim=1)
            anti = (tissue, masks, e_norm, args.anti_weight * ramp)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, logs = bridge_loss(model, x0, x1, cohort.cov(idx, dt),
                                     sigma_max=args.sigma_max, anti_identity=anti)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if step % 100 == 0:
            log(f"step {step} frac {frac:.2f} lr {lr:.2e} " +
                " ".join(f"{k}={v:.4f}" for k, v in logs.items()))
        step += 1
    log(f"training done: {step} steps")
    torch.save({"model": ema.state_dict(), "base": args.base, "steps": step},
               Path(args.out) / "bridge_ema.pt")
    return ema.eval()


# ----------------------------------------------------------------- eval
def ssim3d(a, b, mask):
    k = 7
    mu_a, mu_b = F.avg_pool3d(a, k, 1, k // 2), F.avg_pool3d(b, k, 1, k // 2)
    va = F.avg_pool3d(a * a, k, 1, k // 2) - mu_a ** 2
    vb = F.avg_pool3d(b * b, k, 1, k // 2) - mu_b ** 2
    cab = F.avg_pool3d(a * b, k, 1, k // 2) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return ((s * mask).flatten(1).sum(1) / mask.flatten(1).sum(1))


@torch.no_grad()
def predict(model, cohort, idx, dt, steps, cdr=None, chunk=4):
    outs = []
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cohort.img.is_cuda):
            outs.append(sample(model, cohort.img[j], cohort.cov(j, dt[i:i + chunk],
                               None if cdr is None else cdr[i:i + chunk]), steps=steps).float())
    return torch.cat(outs)


def evaluate(args, model, test, sim, device):
    masks = roi_masks(device=device)
    gen = torch.Generator(device=device).manual_seed(1234)
    res = {}

    # ---- (a) identity floor on held-out pairs
    dts = [12.0, 24.0, 36.0, 48.0]
    idx = torch.arange(len(test), device=device).repeat_interleave(len(dts))
    dt = torch.tensor(dts * len(test), device=device)
    rows = {k: {"gt": [], "id": [], "pred": [], "base": []} for k in ROI_NAMES}
    ssim = {"identity": [], "bridge": []}
    for i in range(0, len(idx), 4):
        j, d = idx[i:i + 4], dt[i:i + 4]
        x0 = test.img[j]
        x1 = sim.sample(x0, test.rate[j], d, generator=gen, vent_centres=test.vc[j])
        xp = predict(model, test, j, d, args.steps)
        tm = TissueModel(x0[:, 0], test.seg[j])
        vg, vi, vp = roi_volumes(x1, tm, masks), roi_volumes(x0, tm, masks), roi_volumes(xp, tm, masks)
        for k in ROI_NAMES:
            rows[k]["gt"] += vg[k].tolist(); rows[k]["id"] += vi[k].tolist()
            rows[k]["pred"] += vp[k].tolist()
        brain = (test.seg[j] > 0).float()[:, None]
        ssim["identity"] += ssim3d(x0, x1, brain).tolist()
        ssim["bridge"] += ssim3d(xp.clamp(0, 1), x1, brain).tolist()
    floor = {}
    for k in ROI_NAMES:
        g, i0, p = (np.array(rows[k][n]) for n in ("gt", "id", "pred"))
        floor[k] = {
            "identity_mae": float(np.abs(i0 - g).mean()),
            "bridge_mae": float(np.abs(p - g).mean()),
            "win_rate": float((np.abs(p - g) < np.abs(i0 - g)).mean()),
            "change_corr": float(np.corrcoef(p - i0, g - i0)[0, 1]),
            "true_change_pct": float(((g - i0) / i0).mean() * 100),
            "pred_change_pct": float(((p - i0) / i0).mean() * 100),
        }
    res["identity_floor"] = {"n_pairs": len(idx), "rois": floor,
                             "ssim": {k: float(np.mean(v)) for k, v in ssim.items()}}
    log("identity floor:", json.dumps(res["identity_floor"], indent=1))

    # ---- (b) Delta-t response on up to 8 baselines with known CDR
    known = [i for i in range(len(test)) if not math.isnan(test.cdr[i].item())]
    known = sorted(known, key=lambda i: -test.cdr[i].item())[:8] or list(range(min(8, len(test))))
    grid = [6.0, 12.0, 24.0, 36.0, 48.0, 60.0]
    resp = {k: {"pred": [], "gt": []} for k in ROI_NAMES}
    for s in known:
        j = torch.full((len(grid),), s, device=device)
        d = torch.tensor(grid, device=device)
        x0 = test.img[j]
        xp = predict(model, test, j, d, args.steps)
        xg = sim.sample(x0, test.rate[j], d, deterministic=True, vent_centres=test.vc[j])
        tm = TissueModel(x0[:, 0], test.seg[j])
        v0, vp, vg = roi_volumes(x0, tm, masks), roi_volumes(xp, tm, masks), roi_volumes(xg, tm, masks)
        for k in ROI_NAMES:
            resp[k]["pred"].append(((vp[k] - v0[k]) / v0[k] * 100).tolist())
            resp[k]["gt"].append(((vg[k] - v0[k]) / v0[k] * 100).tolist())
    from scipy.stats import spearmanr
    response = {}
    for k in ROI_NAMES:
        P, G = np.array(resp[k]["pred"]), np.array(resp[k]["gt"])
        sig = np.abs(G) > 0.25   # only score direction where the true change is non-trivial
        rho = [spearmanr(grid, p).correlation * np.sign(g[-1]) for p, g in zip(P, G)]
        i24, i48 = grid.index(24.0), grid.index(48.0)
        response[k] = {
            "direction_acc": float((np.sign(P) == np.sign(G))[sig].mean()) if sig.any() else None,
            "monotonicity_rho": float(np.nanmean(rho)),
            "scaling_2x_pred": float(np.median(P[:, i48] / np.where(np.abs(P[:, i24]) > 1e-6, P[:, i24], np.nan))),
            "scaling_2x_true": float(np.median(G[:, i48] / np.where(np.abs(G[:, i24]) > 1e-6, G[:, i24], np.nan))),
            "curves_pred": P.tolist(), "curves_true": G.tolist(),
        }
    res["dt_response"] = {"grid_months": grid, "subjects": [test.ids[i] for i in known],
                          "cdr": [test.cdr[i].item() for i in known], "rois": response}
    log("dt response:", json.dumps({k: {m: v for m, v in r.items() if not m.startswith("curves")}
                                    for k, r in response.items()}, indent=1))

    # ---- (c) counterfactual CDR sweep on one baseline, 36 months
    s = known[0]
    cdrs = [0.0, 0.5, 1.0, 2.0]
    j = torch.full((4,), s, device=device)
    d = torch.full((4,), 36.0, device=device)
    xp = predict(model, test, j, d, args.steps, cdr=torch.tensor(cdrs, device=device))
    tm = TissueModel(test.img[j][:, 0], test.seg[j])
    v0, vp = roi_volumes(test.img[j], tm, masks), roi_volumes(xp, tm, masks)
    res["cdr_counterfactual"] = {"subject": test.ids[s], "dt_months": 36, "cdr": cdrs,
                                 "pred_change_pct": {k: ((vp[k] - v0[k]) / v0[k] * 100).tolist()
                                                     for k in ROI_NAMES}}
    log("cdr counterfactual:", json.dumps(res["cdr_counterfactual"]))
    figures(args, model, test, sim, known[0], res, device)
    return res


def figures(args, model, test, sim, s, res, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.out)
    grid = [12.0, 24.0, 36.0, 48.0, 60.0]
    j = torch.full((len(grid),), s, device=device)
    d = torch.tensor(grid, device=device)
    xp = predict(model, test, j, d, args.steps).clamp(0, 1).cpu().numpy()[:, 0]
    xg = sim.sample(test.img[j], test.rate[j], d, deterministic=True,
                    vent_centres=test.vc[j]).cpu().numpy()[:, 0]
    x0 = test.img[s, 0].cpu().numpy()
    fig, ax = plt.subplots(4, len(grid) + 1, figsize=(3 * (len(grid) + 1), 11))
    sl_c, sl_a = np.s_[:, 50, 14:80], np.s_[:, 20:100, 50]
    for r, (sl, name) in enumerate([(sl_c, "coronal"), (sl_a, "axial")]):
        ax[2 * r, 0].imshow(x0[sl].T, cmap="gray", origin="lower")
        ax[2 * r, 0].set_title(f"baseline ({name})")
        ax[2 * r + 1, 0].axis("off")
        for c, t in enumerate(grid):
            ax[2 * r, c + 1].imshow(xp[c][sl].T, cmap="gray", origin="lower")
            ax[2 * r, c + 1].set_title(f"bridge +{int(t)} mo")
            ax[2 * r + 1, c + 1].imshow((xp[c] - x0)[sl].T, cmap="bwr", vmin=-.25, vmax=.25, origin="lower")
            ax[2 * r + 1, c + 1].set_title(f"pred change +{int(t)} mo")
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    cdr = test.cdr[s].item()
    fig.suptitle(f"{test.ids[s]} (age {test.age[s].item():.0f}, CDR {cdr}, MMSE {test.mmse[s].item():.0f}): "
                 "predicted follow-ups from one baseline", fontsize=13)
    plt.tight_layout()
    plt.savefig(out / "progression.png", dpi=90)
    plt.close()

    r = res["dt_response"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, k in zip(ax, ROI_NAMES):
        for p, g in zip(r["rois"][k]["curves_pred"], r["rois"][k]["curves_true"]):
            line, = a.plot(r["grid_months"], p, "-o", ms=3)
            a.plot(r["grid_months"], g, "--", color=line.get_color(), alpha=.5)
        a.axhline(0, color="k", lw=.8, label="identity floor (0 change)")
        a.set_title(f"{k}: predicted (solid) vs true (dashed)")
        a.set_xlabel("Δt (months)"); a.set_ylabel("volume change (%)")
    ax[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "dt_response.png", dpi=90)
    plt.close()


def write_report(args, res, out):
    f = res["identity_floor"]
    L = ["# NeuroFlow-Lite results (generated on Runpod)\n",
         f"Held-out pairs: {f['n_pairs']} (test subjects x Δt ∈ {{12,24,36,48}} months)\n",
         "| ROI | Identity MAE (mm³) | Bridge MAE (mm³) | Win rate | Change-corr | True Δ% | Pred Δ% |",
         "|---|---|---|---|---|---|---|"]
    for k, v in f["rois"].items():
        L.append(f"| {k} | {v['identity_mae']:.0f} | {v['bridge_mae']:.0f} | {v['win_rate']:.2f} | "
                 f"{v['change_corr']:.2f} | {v['true_change_pct']:+.1f} | {v['pred_change_pct']:+.1f} |")
    L.append(f"| whole-volume SSIM | {f['ssim']['identity']:.4f} | {f['ssim']['bridge']:.4f} | | | | |\n")
    L += ["## Δt response\n", "| ROI | Direction acc. | Monotonicity ρ | 2×Δt scaling (pred / true) |",
          "|---|---|---|---|"]
    for k, v in res["dt_response"]["rois"].items():
        da = "n/a" if v["direction_acc"] is None else f"{100 * v['direction_acc']:.0f}%"
        L.append(f"| {k} | {da} | {v['monotonicity_rho']:.2f} | "
                 f"{v['scaling_2x_pred']:.2f}× / {v['scaling_2x_true']:.2f}× |")
    c = res["cdr_counterfactual"]
    L += ["\n## CDR counterfactual (same baseline, Δt = 36 months)\n",
          "| CDR | " + " | ".join(ROI_NAMES) + " |", "|---|---|---|---|"]
    for i, cd in enumerate(c["cdr"]):
        L.append(f"| {cd} | " + " | ".join(f"{c['pred_change_pct'][k][i]:+.1f}%" for k in ROI_NAMES) + " |")
    (out / "report.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--out", default="/workspace/out")
    ap.add_argument("--discs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--sigma-max", type=float, default=0.5)
    ap.add_argument("--anti-start", type=float, default=0.75)
    ap.add_argument("--anti-weight", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--max-subjects", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    global LOG
    LOG = out / "log.txt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", device, torch.cuda.get_device_name() if device.type == "cuda" else "")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    subjects = prepare(args)
    if args.max_subjects:
        subjects = subjects[:args.max_subjects]
    tr, va, te = split_subjects(subjects)
    if not te:
        te = tr[-1:]
    te = te + va  # small cohort: report on all held-out subjects
    log(f"split: train {len(tr)} / held-out {len(te)} subjects (subject-level, CDR-stratified)")
    sim = AtrophySimulator(device=device)
    model = train(args, Cohort(tr, device), sim, device)
    res = evaluate(args, model, Cohort(te, device), sim, device)
    res["config"] = vars(args)
    res["split"] = {"train": [s["id"] for s in tr], "heldout": [s["id"] for s in te]}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    write_report(args, res, out)
    log("DONE")


if __name__ == "__main__":
    main()
