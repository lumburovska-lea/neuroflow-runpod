"""Tiny Runpod REST v2 client: launch the training/eval pod and fetch results.

    python rp.py launch [--gpu "NVIDIA H100 80GB HBM3"] [--minutes 10] [--discs 1 2 3]
    python rp.py status POD_ID
    python rp.py fetch POD_ID          # downloads metrics/figures into results/
    python rp.py stop POD_ID           # terminate the pod

Reads RUNPOD_API_KEY from the environment or from .env (never committed).
Pure standard library: no pip install needed to launch.

--discs  how much data: each OASIS-1 disc adds ~40 subjects (1..12 = all 416)
--gpu    preferred GPU; if it is sold out, the next GPU in FALLBACK_GPUS is tried
--minutes  GPU training budget
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
REPO = "https://github.com/lumburovska-lea/neuroflow-runpod"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
FALLBACK_GPUS = ["NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA A100-SXM4-80GB",
                 "NVIDIA A100 80GB PCIe", "NVIDIA L40S", "NVIDIA RTX A6000",
                 "NVIDIA GeForce RTX 4090"]


class ApiError(Exception):
    pass


def key():
    k = os.environ.get("RUNPOD_API_KEY")
    if not k and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("RUNPOD_API_KEY="):
                k = line.split("=", 1)[1].strip()
    if not k:
        sys.exit("set RUNPOD_API_KEY (env or .env)")
    return k


def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key()}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            txt = r.read().decode()
            return json.loads(txt) if txt else {}
    except urllib.error.HTTPError as e:
        raise ApiError(f"{method} {path} -> {e.code}: {e.read().decode()}") from None


def launch(a):
    start = (
        "cd /workspace && rm -rf code && git clone --depth 1 {repo} code && "
        "pip install -q nibabel scipy matplotlib && mkdir -p out && "
        "(cd out && nohup python -m http.server 8000 > /dev/null 2>&1 &) && "
        "python -u code/scripts/run_all.py --minutes {m} --discs {d} > out/stdout.txt 2>&1; "
        "sleep infinity"
    ).format(repo=REPO, m=a.minutes, d=" ".join(map(str, a.discs)))
    gpus = [a.gpu] + [g for g in FALLBACK_GPUS if g != a.gpu]
    pid = None
    for gpu in gpus:
        body = {"name": "neuroflow-lite", "image": IMAGE, "cloud": a.cloud,
                "gpu": {"id": gpu, "count": 1}, "disk": 50,
                "ports": ["8000/http", "22/tcp"],
                "args": f"bash -c '{start}'"}
        try:
            pid = call("POST", "/pods", body).get("id")
            break
        except ApiError as e:
            print(f"{gpu}: not available ({str(e)[:120]}), trying next")
    if not pid:
        sys.exit("no GPU available right now; retry in a few minutes")
    print(f"pod {pid} created ({gpu})")
    print(f"live log:  https://{pid}-8000.proxy.runpod.net/log.txt")
    print(f"when DONE: python rp.py fetch {pid} && python rp.py stop {pid}")
    for _ in range(60):
        st = call("GET", f"/pods/{pid}").get("status")
        print("status:", st, flush=True)
        if st in ("RUNNING", "ERROR", "TERMINATED", "EXITED"):
            break
        time.sleep(10)


def status(a):
    print(json.dumps(call("GET", f"/pods/{a.pod}"), indent=1)[:2000])


def fetch(a):
    out = Path("results")
    out.mkdir(exist_ok=True)
    for f in ["log.txt", "metrics.json", "report.md", "progression.png", "dt_response.png"]:
        url = f"https://{a.pod}-8000.proxy.runpod.net/{f}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            (out / f).write_bytes(urllib.request.urlopen(req).read())
            print("got", f)
        except Exception as e:  # noqa: BLE001
            print("missing", f, e)


def stop(a):
    call("DELETE", f"/pods/{a.pod}")
    print("terminated", a.pod)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("launch")
    p.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    p.add_argument("--cloud", default="SECURE")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--discs", type=int, nargs="+", default=[1, 2, 3])
    for name in ("status", "fetch", "stop"):
        sp.add_parser(name).add_argument("pod")
    a = ap.parse_args()
    try:
        {"launch": launch, "status": status, "fetch": fetch, "stop": stop}[a.cmd](a)
    except ApiError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
