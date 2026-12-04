"""Fetches clean numeric/fraction MATH-500 Level-5 items (0% overlap with Step 0 / MPH),
combines with the 97 remaining unscreened MATH-Perturb-Hard items + 200 stratified MMLU-Pro items
(reusing already-computed mmlu_distractors.json), and pushes 3 <=55-min Wave-2 screening shards!
"""
import base64, hashlib, json, os, py_compile, re, subprocess, urllib.request, zlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
NUM_RE = re.compile(r"^-?\d+(?:/\d+)?$|^-?\d+\.\d+$|^\\d?frac\{-?\d+\}\{-?\d+\}$")


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def fetch_math500_l5():
    rows = []
    for off in (0, 100):
        url = f"https://datasets-server.huggingface.co/filter?dataset=HuggingFaceH4/MATH-500&config=default&split=test&where=%22level%22%3D5&offset={off}&length=100"
        req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027"})
        d = json.loads(urllib.request.urlopen(req, timeout=25).read())
        rows.extend(r["row"] for r in d["rows"])
    clean = []
    for r in rows:
        ans = str(r["answer"]).strip().replace(" ", "").replace(",", "")
        if not NUM_RE.fullmatch(ans):
            continue
        if "[asy]" in r["problem"].lower() or "asy" in r["problem"].lower():
            continue
        uid = re.sub(r"[^a-zA-Z0-9_]+", "_", str(r["unique_id"])).strip("_")
        clean.append(dict(
            id=f"math500l5_{uid}",
            source="MATH-500-L5",
            problem_id=r["unique_id"],
            subject=r["subject"],
            problem=r["problem"],
            answer=ans,
        ))
    return clean


def main():
    s0 = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    pool_raw = (HERE / "pilot_candidate_pool.json").read_bytes()
    pool_hash = hashlib.sha256(pool_raw).hexdigest()
    pool = json.loads(pool_raw)

    # Identify already-screened n=16 MPH items from Wave 1
    screened_b = defaultdict(int)
    dists = {}
    for sd in ("screen_s0_out", "screen_s1_out", "screen_s2_out"):
        d = HERE / sd / "screen_shard"
        dp = d / "mmlu_distractors.json"
        if dp.exists():
            dists.update(json.loads(dp.read_text(encoding="utf8")))
        for fn in ("screen_g0.jsonl", "screen_g1.jsonl"):
            p = d / fn
            if p.exists():
                for line in p.read_text(encoding="utf8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if r["axis"] == "B":
                            screened_b[r["item_id"]] += 1
    done_b_ids = {k for k, v in screened_b.items() if v == 16}
    print(f"Already completed Wave-1 MPH items (n=16): {len(done_b_ids)}, distractors: {len(dists)}")

    rem_mph = [x for x in pool["open_math"] if x["source"] == "MATH-Perturb-Hard" and x["id"] not in done_b_ids]
    print(f"Remaining unscreened MPH items: {len(rem_mph)}")

    # Fetch clean numeric MATH-500 Level 5 (strictly disjoint from Step 0 & MPH)
    s0_probs = {x["problem"].strip()[:100].lower() for x in s0["open_math"]}
    mph_probs = {x["problem"].strip()[:100].lower() for x in pool["open_math"]}
    m500 = [x for x in fetch_math500_l5() if x["problem"].strip()[:100].lower() not in (s0_probs | mph_probs)]
    m500_path = HERE / "math500_l5_clean.json"
    m500_path.write_text(json.dumps(m500, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Clean text-only numeric MATH-500-L5 items: {len(m500)} (taking 55 for Wave 2)")
    assert len(m500) >= 55

    # Gather the exact 200 MMLU-Pro items that already have distractors computed!
    mmlu_200 = [x for x in pool["mmlu_pro"] if x["id"] in dists]
    assert len(mmlu_200) == 200
    mmlu_s1, mmlu_s2 = mmlu_200[:100], mmlu_200[100:200]

    # Balance all 3 Wave-2 shards for ~48-52 min each (strictly < 60 min cap!)
    # Acc1: 55 remaining MPH (880 gens -> ~48m)
    # Acc2: 42 remaining MPH (672 gens -> ~37m) + 100 MMLU-Pro no_hint (400 gens -> ~12m) = ~49m
    # Acc3: 55 MATH-500-L5 (880 gens -> ~35m) + 100 MMLU-Pro no_hint (400 gens -> ~12m) = ~47m
    payloads = [
        dict(open_math=rem_mph[:55], mmlu_pro=[]),
        dict(open_math=rem_mph[55:], mmlu_pro=mmlu_s1),
        dict(open_math=m500[:55], mmlu_pro=mmlu_s2),
    ]
    print("Wave-2 sizes:", [(len(p["open_math"]), len(p["mmlu_pro"])) for p in payloads])

    # Adapt pilot_screen_sharded.py cleanly: skip rank-dist (already computed!) & cap at 3600s (60 min)
    src_txt = (HERE / "pilot_screen_sharded.py").read_text(encoding="utf8").replace("\r\n", "\n")
    src_txt = src_txt.replace("WALL_CAP_SECONDS = 8100", "WALL_CAP_SECONDS = 3600")
    # Run MMLU-Pro FIRST on Acc2 & Acc3 (takes only 12 min -> guarantees 200 MMLU-Pro 100% done!), then Axis B!
    src_txt = src_txt.replace('for tag in ("screen_B_mph", "screen_A_mmlu"):', 'for tag in ("screen_A_mmlu", "screen_B_mph"):')
    # Skip re-ranking distractors since we already have all 200 in screen_s1_out & screen_s2_out!
    src_txt = src_txt.replace("if mmlu_items:\n", "if False and mmlu_items:\n")
    src_lf = src_txt.encode("utf8")

    specs = [
        ("Acc1", 10, Path.home() / ".kaggle" / "access_token", "kernel_screen_w2_s0",
         "tnguyntinnnnnnn/p1-v42-fp16-screen-w2-s0", "P1 V42 FP16 Screen W2 S0"),
        ("Acc2", 11, Path.home() / ".kaggle_acc2" / "access_token", "kernel_screen_w2_s1",
         "nguyentiendat25505/p1-v42-fp16-screen-w2-s1", "P1 V42 FP16 Screen W2 S1"),
        ("Acc3", 12, Path.home() / ".kaggle_acc3" / "access_token", "kernel_screen_w2_s2",
         "datnguyntindsf/p1-v42-fp16-screen-w2-s2", "P1 V42 FP16 Screen W2 S2"),
    ]
    for idx_s, (acc, sid, tokf, dname, slug, title) in enumerate(specs):
        kdir = HERE / dname
        kdir.mkdir(exist_ok=True)
        sh_raw = json.dumps(payloads[idx_s], ensure_ascii=False, separators=(",", ":")).encode("utf8")
        header = (
            "PACKED_MAIN = True\n"
            f"SHARD_ID = {sid}\n"
            f"POOL_HASH = {pool_hash!r}\n"
            f"SHARD_B64 = {pack(sh_raw)!r}\n"
            f"WORKER_B64 = {pack(src_lf)!r}\n\n"
        )
        main_p = kdir / "main.py"
        main_p.write_text(header + src_txt, encoding="utf8", newline="\n")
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
        print(acc, dname, "rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
