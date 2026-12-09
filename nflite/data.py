"""OASIS-1 download + preprocessing into a compact subject bank.

OASIS-1 (Marcus et al., 2007) is a public cross-sectional MRI dataset of
416 subjects aged 18-96, including ~100 with very mild to moderate
Alzheimer's disease (CDR 0.5-2). We use the *processed* images shipped with
the dataset: bias-field corrected, skull-stripped, Talairach (T88) atlas
registered T1w volumes at 1 mm (176x208x176), plus the FSL-FAST tissue
segmentation (0=bg, 1=CSF, 2=GM, 3=WM).

Data is downloaded on the Runpod pod straight into the network volume and is
never committed or redistributed (OASIS data-use terms).

Each subject is reduced to a 2 mm grid (88x104x88, zero padded to
GRID = 96x112x96 so a 3-level UNet divides evenly) and stored in one .npz:
    img  float16 [D,H,W]  intensity in [0,1]
    seg  uint8   [D,H,W]  FAST labels
    cov  dict    age, sex, cdr, mmse (NaN if unknown)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

OASIS_URL = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc{}.tar.gz"
GRID = (96, 112, 96)
VOXEL_MM3 = 8.0  # 2 mm isotropic


def download_disc(disc: int, out_dir: Path) -> None:
    """Stream one OASIS disc and extract only the files we need."""
    out_dir.mkdir(parents=True, exist_ok=True)
    patterns = ["*t88_masked_gfc.img", "*t88_masked_gfc.hdr",
                "*masked_gfc_fseg.img", "*masked_gfc_fseg.hdr", "*_MR1.txt"]
    cmd = (
        f"curl -sL --retry 3 {OASIS_URL.format(disc)} | "
        f"tar xz -C {out_dir} --wildcards " + " ".join(f"'{p}'" for p in patterns)
    )
    subprocess.run(["bash", "-c", cmd], check=True)


def parse_subject_txt(path: Path) -> dict:
    txt = path.read_text(errors="ignore")

    def grab(key):
        m = re.search(rf"^{key}:\s*(\S+)", txt, flags=re.M)
        return m.group(1) if m else None

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    sex = grab("M/F")
    return {
        "age": num(grab("AGE")),
        "sex": {"Male": 0, "Female": 1}.get(sex, -1),
        "cdr": num(grab("CDR")),
        "mmse": num(grab("MMSE")),
    }


def _load_analyze(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj).squeeze()


def to_grid(vol: np.ndarray, is_label: bool) -> np.ndarray:
    """176x208x176 @1mm -> 88x104x88 @2mm -> zero-pad to GRID."""
    if is_label:
        small = vol[::2, ::2, ::2]
    else:
        v = vol.astype(np.float32)
        small = v.reshape(88, 2, 104, 2, 88, 2).mean(axis=(1, 3, 5))
    out = np.zeros(GRID, dtype=small.dtype)
    pd, ph, pw = [(g - s) // 2 for g, s in zip(GRID, small.shape)]
    out[pd:pd + small.shape[0], ph:ph + small.shape[1], pw:pw + small.shape[2]] = small
    return out


def preprocess_subject(subj_dir: Path, out_dir: Path) -> str | None:
    sid = subj_dir.name
    img_p = next(subj_dir.glob("PROCESSED/MPRAGE/T88_111/*t88_masked_gfc.img"), None)
    seg_p = next(subj_dir.glob("FSL_SEG/*fseg.img"), None)
    txt_p = subj_dir / f"{sid}.txt"
    if img_p is None or seg_p is None or not txt_p.exists():
        return None
    img = to_grid(_load_analyze(img_p), is_label=False)
    seg = to_grid(_load_analyze(seg_p), is_label=True).astype(np.uint8)
    brain = seg > 0
    hi = np.percentile(img[brain], 99.5)
    img = np.clip(img / hi, 0, 1).astype(np.float16)
    cov = parse_subject_txt(txt_p)
    np.savez_compressed(out_dir / f"{sid}.npz", img=img, seg=seg,
                        cov=json.dumps(cov))
    return sid


def load_bank(bank_dir: str | Path) -> list[dict]:
    """Load every preprocessed subject: [{id, img, seg, cov}]."""
    subjects = []
    for p in sorted(Path(bank_dir).glob("OAS1_*.npz")):
        z = np.load(p)
        subjects.append({
            "id": p.stem,
            "img": z["img"].astype(np.float32),
            "seg": z["seg"],
            "cov": json.loads(str(z["cov"])),
        })
    return subjects


def split_subjects(subjects: list[dict], val_frac: float = 0.15,
                   test_frac: float = 0.15, seed: int = 0):
    """Subject-level split, stratified by CDR so held-out sets contain AD."""
    rng = np.random.default_rng(seed)
    buckets: dict[str, list] = {}
    for s in subjects:
        c = s["cov"]["cdr"]
        key = "unk" if np.isnan(c) else ("cn" if c == 0 else "ad")
        buckets.setdefault(key, []).append(s)
    train, val, test = [], [], []
    for group in buckets.values():
        idx = rng.permutation(len(group))
        n_te = max(1, round(test_frac * len(group))) if len(group) > 2 else 0
        n_va = max(1, round(val_frac * len(group))) if len(group) > 3 else 0
        test += [group[i] for i in idx[:n_te]]
        val += [group[i] for i in idx[n_te:n_te + n_va]]
        train += [group[i] for i in idx[n_te + n_va:]]
    return train, val, test
