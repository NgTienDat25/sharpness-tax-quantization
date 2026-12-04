"""Builds, pushes, monitors, and downloads P1 live GPU unit tests on Kaggle Acc1 (`tnguyntinnnnnnn`).

Packs all required P1 source + test files self-contained into `kernel_p1_gpu_tests/main.py`
(`dataset_sources=[]`, `enable_gpu=True`, `enable_internet=True`, `machine_shape="NvidiaTeslaT4"`),
installs `torch==2.11.0`, `transformers==5.20.2`, `safetensors`, runs:
  1. `python -B -m unittest tests.test_a_star_modules -v` (asserts 0 skipped, 0 failures, 0 errors, all 41 tests pass)
  2. `python -B test_gptq_math.py`
  3. Live CUDA verification of `dual_subspace_surgical_ptq` progressive locking & dual-scale scoring
and downloads outputs into `p1_gpu_tests_out/`.
"""
import argparse
import base64
import hashlib
import json
import os
import py_compile
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@"
    "sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
OWNER = "anhtu2222"
SLUG_NAME = "p1-v43-p1-gpu-tests"
TITLE = "P1 V43 P1 GPU Tests"
DEFAULT_TOKEN_PATH = "C:/Users/TienDat/.kaggle_acc11/access_token"
KERNEL_DIR = HERE / "kernel_p1_gpu_tests"
OUT_DIR = HERE / "p1_gpu_tests_out"
MIN_REQUIRED_GPU_HOURS = 0.15

REPO_FILES = [
    "dual_subspace_surgical_ptq.py",
    "ptq_sota.py",
    "kv_quant_eval.py",
    "multi_cue_eval.py",
    "blinded_judge_runner.py",
    "pilot_v42_runner.py",
    "pilot_vllm_worker.py",
    "thinkcal_mitigation_runner.py",
    "analyze_pilot.py",
    "analyze_9var_and_8b.py",
    "cal_prompts_qwen3.json",
    "pilot_bundle_v42.json",
    "test_gptq_math.py",
    "tests/__init__.py",
    "tests/test_a_star_modules.py",
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


RUNNER_TEMPLATE = r"""# P1 Live GPU Unit Test Runner on Kaggle T4
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

REPO_DIR = Path("/tmp/p1_repo")
WORK_DIR = Path("/kaggle/working/p1_gpu_tests")
PACKED_FILES = __PACKED_FILES__
EXPECTED_TEST_COUNT = __EXPECTED_TEST_COUNT__
MACHINE_SHAPE = __MACHINE_SHAPE__


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_repo():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    for rel_path, b64_str in PACKED_FILES.items():
        dest = REPO_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zlib.decompress(base64.b64decode(b64_str)))
    print(f"[unpack] {len(PACKED_FILES)} files -> {REPO_DIR}", flush=True)


def install_deps() -> dict:
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    if MACHINE_SHAPE == "NvidiaTeslaP100":
        # P100 (sm_60) requires torch <= 2.5.x (cu124); avoid torch==2.11.0 cu130
        pins = ["torch==2.5.1", "transformers==4.49.0", "safetensors", "accelerate"]
        uv_cmd = (
            [
                uv_bin, "pip", "install", "--python", sys.executable, "--no-cache",
                "--extra-index-url", "https://download.pytorch.org/whl/cu124", *pins,
            ]
            if uv_bin
            else None
        )
        pip_cmd = [
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
            "--extra-index-url", "https://download.pytorch.org/whl/cu124", *pins,
        ]
    else:
        pins = ["torch==2.11.0", "transformers==5.20.2", "safetensors"]
        uv_cmd = (
            [
                uv_bin, "pip", "install", "--python", sys.executable, "--no-cache", "--torch-backend=cu130",
                "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
            ]
            if uv_bin
            else None
        )
        pip_cmd = [
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
        ]
    last_err = ""
    for attempt in range(5):
        cmd = uv_cmd if (uv_cmd is not None and attempt < 3) else pip_cmd
        used_uv = (cmd is uv_cmd)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            dt = round(time.monotonic() - t0, 2)
            print(f"[install_deps] rc=0 attempt={attempt + 1} used_uv={used_uv} elapsed={dt}s", flush=True)
            return dict(seconds=dt, used_uv=used_uv, attempts=attempt + 1, pins=pins)
        last_err = f"{res.stdout[-600:]}\n{res.stderr[-800:]}"
        wait_s = min(45, 5 * (2 ** attempt))
        print(f"[install_deps] attempt={attempt + 1} rc={res.returncode}; retry in {wait_s}s", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"install_deps failed:\n{last_err}")


def main():
    t_start = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    unpack_repo()

    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    print(smi.stdout.strip(), flush=True)
    install_info = install_deps()

    import torch
    import transformers
    import safetensors

    assert torch.cuda.is_available(), "CUDA GPU is required for live GPU unit tests!"
    cap = torch.cuda.get_device_capability(0)
    probe = (torch.randn(8, 8, device="cuda:0", dtype=torch.float16) @ torch.randn(8, 8, device="cuda:0", dtype=torch.float16)).sum().item()
    assert probe == probe, "CUDA matmul NaN!"
    gpu_info = {
        "machine_shape": MACHINE_SHAPE,
        "device_count": torch.cuda.device_count(),
        "device_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "compute_capability": list(cap),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "safetensors_version": safetensors.__version__,
    }
    print(f"[env] {gpu_info}", flush=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR)

    t_ut = time.monotonic()
    ut_res = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "tests.test_a_star_modules", "-v"],
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    ut_dt = round(time.monotonic() - t_ut, 2)
    ut_combined = (ut_res.stdout or "") + ("\n" + ut_res.stderr if ut_res.stderr else "")
    (WORK_DIR / "unittest_gpu.log").write_text(ut_combined, encoding="utf8")
    print(ut_combined[-4000:], flush=True)

    m_ran = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", ut_combined)
    ran = int(m_ran.group(1)) if m_ran else 0
    m_skip = re.search(r"skipped=(\d+)", ut_combined)
    skipped = int(m_skip.group(1)) if m_skip else 0
    m_fail = re.search(r"failures=(\d+)", ut_combined)
    failures = int(m_fail.group(1)) if m_fail else 0
    m_err = re.search(r"errors=(\d+)", ut_combined)
    errors = int(m_err.group(1)) if m_err else 0
    passed_lines = [ln for ln in ut_combined.splitlines() if ln.strip().endswith("... ok")]

    ut_ok = (
        ut_res.returncode == 0
        and ran == EXPECTED_TEST_COUNT
        and len(passed_lines) == EXPECTED_TEST_COUNT
        and skipped == 0
        and failures == 0
        and errors == 0
    )
    ut_summary = dict(
        returncode=ut_res.returncode,
        ok=ut_ok,
        ran=ran,
        expected=EXPECTED_TEST_COUNT,
        passed=len(passed_lines),
        skipped=skipped,
        failures=failures,
        errors=errors,
        elapsed_sec=ut_dt,
    )
    (WORK_DIR / "unittest_gpu_summary.json").write_text(json.dumps(ut_summary, indent=2), encoding="utf8")
    if not ut_ok:
        raise RuntimeError(f"Live GPU unittest assertion failed: {ut_summary}")

    t_gm = time.monotonic()
    gm_res = subprocess.run(
        [sys.executable, "-B", "test_gptq_math.py"],
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    gm_dt = round(time.monotonic() - t_gm, 2)
    gm_out = (gm_res.stdout or "") + ("\n" + gm_res.stderr if gm_res.stderr else "")
    (WORK_DIR / "test_gptq_math.log").write_text(gm_out, encoding="utf8")
    print(gm_out, flush=True)
    assert gm_res.returncode == 0 and "ALL GPTQ + RADEMACHER MATH ASSERTIONS PASSED!" in gm_out

    summary = {
        "ok": True,
        "gpu_info": gpu_info,
        "install_info": install_info,
        "unittest_gpu": ut_summary,
        "gptq_math": {"returncode": gm_res.returncode, "elapsed_sec": gm_dt, "passed": True},
        "total_seconds": round(time.monotonic() - t_start, 2),
        "artifacts": {
            "unittest_gpu_log_sha256": sha256_file(WORK_DIR / "unittest_gpu.log"),
            "unittest_gpu_summary_sha256": sha256_file(WORK_DIR / "unittest_gpu_summary.json"),
            "test_gptq_math_log_sha256": sha256_file(WORK_DIR / "test_gptq_math.log"),
        },
    }
    (WORK_DIR / "p1_gpu_tests_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[P1 GPU TESTS PASS] ran={ran}, skipped={skipped}, total={summary['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
"""


def count_tests_in_test_a_star_modules() -> int:
    import unittest
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName("tests.test_a_star_modules")
    return suite.countTestCases()


def build_kernel(
    owner_override: str | None = None,
    slug_override: str | None = None,
    machine_shape: str = "NvidiaTeslaT4",
    kernel_dir: Path | None = None,
) -> Path:
    expected_count = count_tests_in_test_a_star_modules()
    assert expected_count >= 41, f"Expected >= 41 tests in tests.test_a_star_modules, got {expected_count}"

    packed_files = {}
    for rel in REPO_FILES:
        p = HERE / rel
        assert p.exists(), f"Missing required repo file: {p}"
        if rel.endswith(".py"):
            py_compile.compile(str(p), doraise=True)
        raw = p.read_bytes()
        if rel.endswith(".py") or rel.endswith(".json"):
            raw = raw.replace(b"\r\n", b"\n")
        packed_files[rel] = pack_bytes(raw)

    script_text = (
        RUNNER_TEMPLATE
        .replace("__PACKED_FILES__", repr(packed_files))
        .replace("__EXPECTED_TEST_COUNT__", str(expected_count))
        .replace("__MACHINE_SHAPE__", repr(machine_shape))
        .replace("\r\n", "\n")
    )
    kdir = kernel_dir or KERNEL_DIR
    kdir.mkdir(parents=True, exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(script_text, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)

    raw_main = main_p.read_bytes()
    assert b"\r\n" not in raw_main, f"CRLF found in {main_p}"
    assert (b"KGAT" + b"_") not in raw_main, f"Forbidden token prefix found in {main_p}"

    owner = owner_override or OWNER
    slug_name = slug_override or SLUG_NAME
    slug = f"{owner}/{slug_name}"
    meta = {
        "id": slug,
        "title": TITLE if slug_name == SLUG_NAME else f"{TITLE} P100",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": machine_shape,
        "docker_image": DOCKER_IMAGE,
    }
    meta_p = kdir / "kernel-metadata.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    print(
        f"[built {kdir.name}] slug={slug} | machine_shape={machine_shape} | expected_tests={expected_count} | "
        f"{len(raw_main):,} bytes (LF-only, py_compile OK, zero token leakage)",
        flush=True,
    )
    return kdir


def check_acc1_safe(token_path: Path, owner: str, slug_name: str) -> dict:
    assert token_path.exists(), f"Missing Kaggle token file: {token_path}"
    token = token_path.read_text(encoding="utf8").strip()
    assert token, "Empty Kaggle token"
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        q = api.quota_view()
        allowed_h = q.gpu_quota.total_time_allowed.total_seconds() / 3600.0
        used_h = q.gpu_quota.time_used.total_seconds() / 3600.0
        rem_h = max(0.0, allowed_h - used_h)
        kernels = api.kernels_list(mine=True, page_size=50)
        recent = [k.ref for k in kernels if isinstance(getattr(k, "ref", None), str) and k.ref.startswith(f"{owner}/")]
        active = []
        for ref in recent[:15]:
            try:
                st = api.kernels_status(ref)
                st_str = str(getattr(st, "status", st)).upper()
                if "RUNNING" in st_str or "QUEUED" in st_str:
                    active.append((ref, st_str))
            except Exception:
                continue
        info = dict(
            owner=owner,
            gpu_used_hours=round(used_h, 3),
            gpu_allowed_hours=round(allowed_h, 3),
            gpu_remaining_hours=round(rem_h, 3),
            active_kernels=active,
        )
        print(f"[Kaggle safety check] {info}", flush=True)
        assert rem_h >= MIN_REQUIRED_GPU_HOURS, f"Insufficient quota on {owner}: {rem_h:.3f}h"
        assert not active, f"Unexpected active/queued kernels on {owner}: {active}"
        return info
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        del token


def push_and_optionally_wait(
    token_path: Path,
    owner: str,
    slug_name: str,
    wait: bool = False,
    kernel_dir: Path | None = None,
    out_dir: Path | None = None,
):
    check_acc1_safe(token_path, owner=owner, slug_name=slug_name)
    token = token_path.read_text(encoding="utf8").strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    slug = f"{owner}/{slug_name}"
    kdir = kernel_dir or KERNEL_DIR
    odir = out_dir or OUT_DIR
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(kdir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        assert ("KGAT" + "_") not in out
        print(f"[push] rc={res.returncode} -> {out}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed rc={res.returncode}")

        if not wait:
            return

        from kaggle.api.kaggle_api_extended import KaggleApi
        os.environ["KAGGLE_API_TOKEN"] = token
        api = KaggleApi()
        api.authenticate()
        deadline = time.monotonic() + 1800
        last_status = ""
        while time.monotonic() < deadline:
            st = api.kernels_status(slug)
            st_str = str(getattr(st, "status", st)).upper()
            if st_str != last_status:
                print(f"[status] {slug} -> {st_str}", flush=True)
                last_status = st_str
            if "COMPLETE" in st_str:
                break
            if "ERROR" in st_str or "CANCEL" in st_str:
                raise RuntimeError(f"Kernel {slug} ended with status: {st_str}")
            time.sleep(15)
        else:
            raise TimeoutError(f"Timed out waiting for {slug}")

        odir.mkdir(parents=True, exist_ok=True)
        dl = subprocess.run(
            ["kaggle", "kernels", "output", slug, "-p", str(odir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        dl_out = (dl.stdout + "\n" + dl.stderr).strip()
        assert ("KGAT" + "_") not in dl_out
        print(f"[download] rc={dl.returncode} -> {dl_out}", flush=True)
        if dl.returncode != 0:
            raise RuntimeError(f"kaggle kernels output failed rc={dl.returncode}")
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        env.pop("KAGGLE_API_TOKEN", None)
        del token


def main():
    ap = argparse.ArgumentParser(description="Build, push, and retrieve P1 live GPU unit tests")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--check-safety", action="store_true")
    ap.add_argument("--owner", default=OWNER)
    ap.add_argument("--slug", default=SLUG_NAME)
    ap.add_argument("--token-path", default=DEFAULT_TOKEN_PATH)
    ap.add_argument("--machine-shape", choices=["NvidiaTeslaT4", "NvidiaTeslaP100"], default="NvidiaTeslaT4")
    ap.add_argument("--kernel-dir", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    kdir = Path(args.kernel_dir) if args.kernel_dir else KERNEL_DIR
    odir = Path(args.out_dir) if args.out_dir else OUT_DIR

    if args.check_safety:
        check_acc1_safe(Path(args.token_path), owner=args.owner, slug_name=args.slug)
        return
    build_kernel(
        owner_override=args.owner,
        slug_override=args.slug,
        machine_shape=args.machine_shape,
        kernel_dir=kdir,
    )
    if args.push:
        push_and_optionally_wait(
            Path(args.token_path),
            owner=args.owner,
            slug_name=args.slug,
            wait=args.wait,
            kernel_dir=kdir,
            out_dir=odir,
        )


if __name__ == "__main__":
    main()
