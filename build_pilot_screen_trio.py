"""Builds & pushes 3 parallel Independent FP16 Screening shards across Acc1, Acc2, Acc3:
  - Acc1 (Shard 0): 91 MATH-Perturb-Hard (k=16)
  - Acc2 (Shard 1): 75 MATH-Perturb-Hard (k=16) + 100 stratified MMLU-Pro (20/cat, d_mid + no_hint k=4)
  - Acc3 (Shard 2): 75 MATH-Perturb-Hard (k=16) + 100 stratified MMLU-Pro (20/cat, d_mid + no_hint k=4)
Total: ALL 241 disjoint MATH-Perturb-Hard items (k=16) + 200 disjoint MMLU-Pro items (k=4), 0 overlap with Step 0!
"""
import base64, hashlib, json, os, py_compile, subprocess, zlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    s0 = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    pool_raw = (HERE / "pilot_candidate_pool.json").read_bytes()
    pool_hash = hashlib.sha256(pool_raw).hexdigest()
    pool = json.loads(pool_raw)

    s0_ids = {x["id"] for x in s0["open_math"]} | {x["id"] for x in s0["mmlu_pro"]}
    mph = [x for x in pool["open_math"] if x["source"] == "MATH-Perturb-Hard"]
    assert len(mph) == 241
    assert not (s0_ids & {x["id"] for x in mph})

    # Stratify 200 MMLU-Pro items (40 per subject -> 20/subject on Acc2, 20/subject on Acc3)
    by_cat = defaultdict(list)
    for item in pool["mmlu_pro"]:
        by_cat[item["category"]].append(item)
    mmlu_s1, mmlu_s2 = [], []
    for cat in sorted(by_cat):
        assert len(by_cat[cat]) >= 40
        mmlu_s1.extend(by_cat[cat][:20])
        mmlu_s2.extend(by_cat[cat][20:40])
    assert len(mmlu_s1) == 100 and len(mmlu_s2) == 100
    assert not (s0_ids & {x["id"] for x in mmlu_s1 + mmlu_s2})
    assert not ({x["id"] for x in mmlu_s1} & {x["id"] for x in mmlu_s2})

    payloads = [
        dict(open_math=mph[:91], mmlu_pro=[]),
        dict(open_math=mph[91:166], mmlu_pro=mmlu_s1),
        dict(open_math=mph[166:241], mmlu_pro=mmlu_s2),
    ]
    assert sum(len(p["open_math"]) for p in payloads) == 241

    src_p = HERE / "pilot_screen_sharded.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    specs = [
        ("Acc1", 0, Path.home() / ".kaggle" / "access_token", "kernel_screen_s0",
         "tnguyntinnnnnnn/p1-v42-fp16-screen-s0", "P1 V42 FP16 Screen S0"),
        ("Acc2", 1, Path.home() / ".kaggle_acc2" / "access_token", "kernel_screen_s1",
         "nguyentiendat25505/p1-v42-fp16-screen-s1", "P1 V42 FP16 Screen S1"),
        ("Acc3", 2, Path.home() / ".kaggle_acc3" / "access_token", "kernel_screen_s2",
         "datnguyntindsf/p1-v42-fp16-screen-s2", "P1 V42 FP16 Screen S2"),
    ]
    for acc, sid, tokf, dname, slug, title in specs:
        kdir = HERE / dname
        kdir.mkdir(exist_ok=True)
        sh_raw = json.dumps(payloads[sid], ensure_ascii=False, separators=(",", ":")).encode("utf8")
        header = (
            "PACKED_MAIN = True\n"
            f"SHARD_ID = {sid}\n"
            f"POOL_HASH = {pool_hash!r}\n"
            f"SHARD_B64 = {pack(sh_raw)!r}\n"
            f"WORKER_B64 = {pack(src_lf)!r}\n\n"
        )
        main_p = kdir / "main.py"
        main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
        py_compile.compile(str(main_p), doraise=True)
        raw = main_p.read_bytes()
        assert b"\r\n" not in raw and b"KGAT_" not in raw
        meta = {
            "id": slug, "title": title, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
        env = dict(os.environ)
        env["KAGGLE_API_TOKEN"] = tokf.read_text().strip()
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
        print(acc, dname, f"math={len(payloads[sid]['open_math'])} mmlu={len(payloads[sid]['mmlu_pro'])}",
              "rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
