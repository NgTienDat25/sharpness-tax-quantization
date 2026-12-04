"""60-second diagnostic across acc_a (bnhmcnh), acc_b (tnm1nh309), acc_c (luellthevawreak)
to find which account(s) / docker image start immediately on NvidiaTeslaT4 right now."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import kaggle_ops as k
from kaggle.api.kaggle_api_extended import KaggleApi

TESTS = [
    ("acc_a", "bnhmcnh", "icml27-sharpness-tax-diag-a", "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"),
    ("acc_b", "tnm1nh309", "icml27-sharpness-tax-diag-b", "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"),
    ("acc_c", "luellthevawreak", "icml27-sharpness-tax-diag-c", "gcr.io/kaggle-private-byod/python@sha256:57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c"),
]

code = 'import subprocess\nprint(subprocess.check_output(["nvidia-smi", "-L"]).decode())\n'

pushed = []
for acc, owner, slug, img in TESTS:
    d = THIS_DIR / f"tmp_{slug}"
    k.write_kernel_notebook_package(d, owner, slug, slug, [("code", code)], docker_image=img)
    try:
        resp = k.push_notebook_kernel(acc, d, min_hours=3.1)
        print(f"PUSHED {acc} ({owner}/{slug}) ver={resp['version_number']}", flush=True)
        pushed.append((acc, f"{owner}/{slug}"))
    except Exception as exc:
        print(f"PUSH_ERR {acc} ({owner}/{slug}): {exc}", flush=True)

for step in range(1, 7):
    time.sleep(15)
    row = []
    for acc, ref in pushed:
        st = k.kernel_status(acc, ref)["status"]
        row.append(f"{acc}={st}")
    print(f"t={step*15:3d}s | " + " | ".join(row), flush=True)

# Clean up all 3 diagnostic slugs immediately
for acc, ref in pushed:
    _, tok = k._read_token(acc)
    os.environ["KAGGLE_API_TOKEN"] = tok
    try:
        api = KaggleApi()
        api.authenticate()
        api.kernels_delete(ref, no_confirm=True)
        print(f"DELETED {ref}", flush=True)
    except Exception as exc:
        print(f"DEL_ERR {ref}: {exc}", flush=True)
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
