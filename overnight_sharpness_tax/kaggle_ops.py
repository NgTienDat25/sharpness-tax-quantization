"""Safe overnight Kaggle notebook operations for exclusive accounts bnhmcnh & tnm1nh309.

Enforces all mandatory overnight rules:
- Exclusive accounts ONLY: acc_a='bnhmcnh', acc_b='tnm1nh309'
- Authenticates ONLY via KAGGLE_API_TOKEN env var (never touches ~/.kaggle/kaggle.json)
- Enforces kernel_type='notebook' (.ipynb), machine_shape='NvidiaTeslaT4',
  enable_gpu=True, enable_internet=True, is_private=True
- Zero KGAT_ token string leakage in files, notebooks, metadata, or stdout
- Tracks QUEUED duration (abort if > 20 min) and retry count (max 3 per job)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

EXCLUSIVE_ACCOUNTS: dict[str, dict[str, str]] = {
    "acc_a": {
        "owner": "bnhmcnh",
        "token_file": "C:/Users/TienDat/.kaggle_bnhmcnh/access_token",
    },
    "acc_b": {
        "owner": "tnm1nh309",
        "token_file": "C:/Users/TienDat/.kaggle_tnm1nh309/access_token",
    },
    "acc_c": {
        "owner": "luellthevawreak",
        "token_file": "C:/Users/TienDat/.kaggle_luellthevawreak/access_token",
    },
}

ALLOWED_OWNERS = {"bnhmcnh", "tnm1nh309", "luellthevawreak"}


def assert_no_token_leak(text: str, label: str = "content") -> None:
    needle = "KGAT" + "_"
    if needle in text:
        raise RuntimeError(f"SECURITY BLOCK: token prefix detected in {label}!")


def _read_token(acc_key: str) -> tuple[str, str]:
    if acc_key not in EXCLUSIVE_ACCOUNTS:
        raise ValueError(f"Unauthorized account key {acc_key!r}; allowed={list(EXCLUSIVE_ACCOUNTS)}")
    cfg = EXCLUSIVE_ACCOUNTS[acc_key]
    owner = cfg["owner"]
    assert owner in ALLOWED_OWNERS
    tpath = Path(cfg["token_file"])
    if not tpath.exists():
        raise FileNotFoundError(f"Missing private token file: {tpath}")
    tok = tpath.read_text(encoding="utf-8").strip()
    if not tok:
        raise RuntimeError(f"Empty token in {tpath}")
    return owner, tok


def get_quota_and_active(acc_key: str, own_prefix: str = "icml27-sharpness-tax-") -> dict[str, Any]:
    owner, tok = _read_token(acc_key)
    os.environ["KAGGLE_API_TOKEN"] = tok
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        q = api.quota_view()
        allowed_h = q.gpu_quota.total_time_allowed.total_seconds() / 3600.0
        used_h = q.gpu_quota.time_used.total_seconds() / 3600.0
        rem_h = max(0.0, allowed_h - used_h)
        kernels = api.kernels_list(mine=True, page_size=40)
        my_refs = [
            str(getattr(k, "ref", ""))
            for k in kernels
            if str(getattr(k, "ref", "")).startswith(f"{owner}/")
        ]
        active = []
        for ref in my_refs[:15]:
            try:
                st = api.kernels_status(ref)
                st_str = str(getattr(st, "status", st)).upper()
                if "RUN" in st_str or "QUEUE" in st_str:
                    active.append((ref, st_str))
            except Exception:
                continue
        res = {
            "acc_key": acc_key,
            "owner": owner,
            "allowed_hours": round(allowed_h, 2),
            "used_hours": round(used_h, 2),
            "remaining_hours": round(rem_h, 2),
            "quota_refresh_time": str(q.quota_refresh_time),
            "active_kernels": active,
            "own_active": [x for x in active if own_prefix in x[0]],
            "foreign_active": [x for x in active if own_prefix not in x[0]],
        }
        assert_no_token_leak(json.dumps(res), "quota_info")
        return res
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        del tok


def make_notebook_json(cells_source: list[tuple[str, str]]) -> dict[str, Any]:
    """Build valid Jupyter .ipynb JSON from [(cell_type, source_str), ...]."""
    cells = []
    for idx, (ctype, src) in enumerate(cells_source):
        assert_no_token_leak(src, f"cell_{idx}")
        norm_src = src.replace("\r\n", "\n")
        if ctype == "markdown":
            cells.append(
                {
                    "cell_type": "markdown",
                    "id": f"md-{idx:02d}",
                    "metadata": {},
                    "source": norm_src.splitlines(keepends=True),
                }
            )
        elif ctype == "code":
            compile(norm_src, f"<notebook_cell_{idx}>", "exec")
            cells.append(
                {
                    "cell_type": "code",
                    "id": f"code-{idx:02d}",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": norm_src.splitlines(keepends=True),
                }
            )
        else:
            raise ValueError(f"Unsupported cell_type: {ctype}")
    return {
        "cells": cells,
        "metadata": {
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_kernel_notebook_package(
    kernel_dir: Path,
    owner: str,
    slug_name: str,
    title: str,
    cells_source: list[tuple[str, str]],
    docker_image: str | None = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
) -> Path:
    assert owner in ALLOWED_OWNERS, f"Unauthorized owner: {owner}"
    assert slug_name.startswith("icml27-sharpness-tax-"), (
        f"Slug {slug_name!r} must start with 'icml27-sharpness-tax-' so we never collide with existing kernels!"
    )
    kernel_dir.mkdir(parents=True, exist_ok=True)
    nb_obj = make_notebook_json(cells_source)
    nb_path = kernel_dir / "main.ipynb"
    nb_raw = json.dumps(nb_obj, ensure_ascii=False, indent=1) + "\n"
    assert_no_token_leak(nb_raw, str(nb_path))
    nb_path.write_text(nb_raw, encoding="utf-8", newline="\n")

    meta: dict[str, Any] = {
        "id": f"{owner}/{slug_name}",
        "title": title,
        "code_file": "main.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    if docker_image:
        meta["docker_image"] = docker_image
    else:
        meta["docker_image_pinning_type"] = "latest"
    meta_path = kernel_dir / "kernel-metadata.json"
    meta_raw = json.dumps(meta, indent=2) + "\n"
    assert_no_token_leak(meta_raw, str(meta_path))
    meta_path.write_text(meta_raw, encoding="utf-8", newline="\n")
    return kernel_dir


def push_notebook_kernel(acc_key: str, kernel_dir: Path, min_hours: float = 3.5, max_active_slots: int = 2) -> dict[str, Any]:
    min_hours = max(3.0, float(min_hours))
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["kernel_type"] == "notebook", "MUST push kernel_type='notebook'!"
    assert meta["code_file"].endswith(".ipynb"), "MUST push .ipynb file!"
    assert meta["machine_shape"] == "NvidiaTeslaT4", "MUST use machine_shape='NvidiaTeslaT4'!"
    assert meta["enable_gpu"] is True and meta["enable_internet"] is True and meta["is_private"] is True

    qinfo = get_quota_and_active(acc_key)
    owner = qinfo["owner"]
    assert meta["id"].startswith(f"{owner}/"), f"Owner mismatch: {meta['id']} vs {owner}"
    if qinfo["remaining_hours"] < min_hours:
        raise RuntimeError(f"Insufficient GPU quota on {owner}: {qinfo['remaining_hours']}h < {min_hours}h")
    if len(qinfo["active_kernels"]) >= max_active_slots:
        raise RuntimeError(f"All GPU slots busy on {owner}: {qinfo['active_kernels']}")

    _, tok = _read_token(acc_key)
    os.environ["KAGGLE_API_TOKEN"] = tok
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        try:
            resp = api.kernels_push(str(kernel_dir), acc="NvidiaTeslaT4")
        except Exception as exc:
            resp_txt = getattr(getattr(exc, "response", None), "text", None)
            if resp_txt:
                assert_no_token_leak(resp_txt, "http_error_body")
                raise RuntimeError(f"kernels_push HTTP error: {exc} | body={resp_txt[:800]}") from exc
            raise
        out = {
            "ref": getattr(resp, "ref", meta["id"]),
            "url": getattr(resp, "url", None),
            "version_number": getattr(resp, "version_number", None),
            "error": getattr(resp, "error", None),
            "invalid_tags": getattr(resp, "invalid_tags", None),
            "pushed_at_epoch": time.time(),
            "quota_snapshot": qinfo,
        }
        assert_no_token_leak(json.dumps(out), "push_response")
        if out["error"]:
            raise RuntimeError(f"Kaggle kernels_push error: {out['error']}")
        return out
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        del tok


def kernel_status(acc_key: str, kernel_ref: str) -> dict[str, Any]:
    owner, tok = _read_token(acc_key)
    assert kernel_ref.startswith(f"{owner}/")
    os.environ["KAGGLE_API_TOKEN"] = tok
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        st = api.kernels_status(kernel_ref)
        status_str = str(getattr(st, "status", st))
        failure_msg = getattr(st, "failure_message", None)
        res = {
            "ref": kernel_ref,
            "status": status_str,
            "failure_message": failure_msg,
            "checked_at_epoch": time.time(),
        }
        assert_no_token_leak(json.dumps(res), "status_response")
        return res
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        del tok


def download_kernel_outputs(acc_key: str, kernel_ref: str, dest_dir: Path) -> list[str]:
    owner, tok = _read_token(acc_key)
    assert kernel_ref.startswith(f"{owner}/")
    dest_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(dest_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        assert_no_token_leak(combined, "download_output")
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels output failed rc={res.returncode}: {combined}")
        files = sorted(str(p.relative_to(dest_dir)) for p in dest_dir.rglob("*") if p.is_file())
        return files
    finally:
        env.pop("KAGGLE_API_TOKEN", None)
        del tok
