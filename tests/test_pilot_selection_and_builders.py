"""Tests for select_pilot_items.py, kernel builders, LF/SHA-256 round-trip, and zero Kaggle token leakage."""
import ast
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_step0b_gptq_kernel
import build_step0b_vllm_kernel
import select_pilot_items

PINNED_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)


class TestPilotSelectionBuildersAndSecurity(unittest.TestCase):
    def _build_synthetic_screen_jsonl(self, pool, out_s0: Path, out_s1: Path, force_bad_item=None, scarce_interior=False):
        sentinel = "SYNTHETIC_ROLLOUT_SHOULD_NOT_BE_COPIED"
        with out_s0.open("w", encoding="utf8") as f0, out_s1.open("w", encoding="utf8") as f1:
            for idx, item in enumerate(pool["open_math"]):
                if scarce_interior:
                    # Exactly 25 interior [6..10]/16 items, 60 boundary {5, 11}/16 items, rest outside [5/16, 11/16]
                    if idx < 25:
                        n_ok = 6 + (idx % 5)
                    elif idx < 85:
                        n_ok = 5 if (idx % 2 == 0) else 11
                    else:
                        n_ok = 0 if (idx % 2 == 0) else 16
                else:
                    # Include both interior [6..10]/16 AND boundary {5, 11}/16 items so interior-first is tested
                    if idx % 5 == 0:
                        n_ok = 0
                    elif idx % 5 == 1:
                        n_ok = 16
                    elif idx % 5 == 2:
                        n_ok = 5 if (idx % 2 == 0) else 11
                    else:
                        n_ok = 6 + (idx % 5)  # 6,7,8,9,10 -> [6/16, 10/16] interior

                n_samples = 16
                garble_at = -1
                if force_bad_item == ("n", item["id"]):
                    n_samples = 15
                elif force_bad_item == ("garble", item["id"]):
                    garble_at = 0

                target_f = f0 if (idx % 2 == 0) else f1
                for k in range(n_samples):
                    rec = {
                        "job_id": f"FP16_SCREEN|B|{item['id']}|k{k}",
                        "req_id": f"FP16_SCREEN|B|{item['id']}",
                        "axis": "B",
                        "item_id": item["id"],
                        "subtype": item["source"],
                        "correct": k < n_ok,
                        "garble": (k == garble_at),
                        "parsed": "ok" if k < n_ok else "wrong",
                        "text": f"<think>{sentinel}</think>",
                    }
                    target_f.write(json.dumps(rec) + "\n")

    def test_select_pilot_items_end_to_end_342x16(self):
        pool_p = ROOT / "pilot_candidate_pool.json"
        hash_p = ROOT / "pilot_candidate_pool_hash.txt"
        pool = json.loads(pool_p.read_text(encoding="utf8"))
        self.assertEqual(len(pool["open_math"]), 342)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s0 = td_p / "screen_s0.jsonl"
            s1 = td_p / "screen_s1.jsonl"
            self._build_synthetic_screen_jsonl(pool, s0, s1)
            out_json = td_p / "pilot_selected_items.json"
            out_hash = td_p / "pilot_selected_items_hash.txt"

            cmd = [
                sys.executable,
                str(ROOT / "select_pilot_items.py"),
                "--pool-json", str(pool_p),
                "--pool-hash", str(hash_p),
                "--screen-jsonl", str(s0), str(s1),
                "--n-b", "60",
                "--out-json", str(out_json),
                "--out-hash", str(out_hash),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            raw_text = out_json.read_text(encoding="utf8")
            self.assertNotIn("SYNTHETIC_ROLLOUT_SHOULD_NOT_BE_COPIED", raw_text)
            sel = json.loads(raw_text)
            self.assertEqual(len(sel["open_math"]), 60)
            self.assertEqual(sel["selection_config"]["n_b"], 60)
            self.assertEqual(sel["selection_config"]["acc_min"], 5.0 / 16.0)
            self.assertEqual(sel["selection_config"]["acc_max"], 11.0 / 16.0)
            self.assertEqual(sel["selection_config"]["interior_min"], 6.0 / 16.0)
            self.assertEqual(sel["selection_config"]["interior_max"], 10.0 / 16.0)
            self.assertEqual(sum(sel["selection_summary"]["selected_by_source"].values()), 60)
            # Abundant [6/16, 10/16] interior -> all 60 selected from interior, 0 from boundary {5/16, 11/16}
            self.assertEqual(sel["selection_summary"]["selected_interior_count"], 60)
            self.assertEqual(sel["selection_summary"]["selected_boundary_count"], 0)
            self.assertGreater(sum(sel["selection_summary"]["eligible_boundary_by_source"].values()), 0)

            # Verify canonical SHA-256 matches pilot_selected_items_hash.txt
            actual_hash = hashlib.sha256(select_pilot_items.canonical_json_bytes(sel)).hexdigest()
            self.assertEqual(out_hash.read_text(encoding="ascii").strip(), actual_hash)

            # Verify determinism: second run into another path yields byte-identical output & hash
            out_json2 = td_p / "pilot_selected_items_2.json"
            out_hash2 = td_p / "pilot_selected_items_2_hash.txt"
            res2 = subprocess.run(
                cmd[:-4] + ["--out-json", str(out_json2), "--out-hash", str(out_hash2)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr)
            self.assertEqual(out_json.read_bytes(), out_json2.read_bytes())
            self.assertEqual(out_hash.read_bytes(), out_hash2.read_bytes())

    def test_select_pilot_items_two_tier_boundary_fill_when_interior_scarce(self):
        pool_p = ROOT / "pilot_candidate_pool.json"
        hash_p = ROOT / "pilot_candidate_pool_hash.txt"
        pool = json.loads(pool_p.read_text(encoding="utf8"))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s0 = td_p / "screen_s0.jsonl"
            s1 = td_p / "screen_s1.jsonl"
            self._build_synthetic_screen_jsonl(pool, s0, s1, scarce_interior=True)
            out_json = td_p / "pilot_selected_items.json"
            out_hash = td_p / "pilot_selected_items_hash.txt"
            a_jsonl = td_p / "axis_a_h0.jsonl"
            dist_json = td_p / "dists.json"

            # Axis A H=0 only screening (no cued records required); mark first 50 items with a_0 = 0.5 > 0.25
            dists = {}
            with a_jsonl.open("w", encoding="utf8") as fa:
                for idx, item in enumerate(pool["mmlu_pro"]):
                    gold = item["answer_letter"]
                    d_mid = "B" if gold != "B" else "C"
                    dists[item["id"]] = {"d_runner": "E", "d_mid": d_mid, "d_low": "F"}
                    for k in range(2):
                        picked_mid = (idx < 50) and (k == 0)
                        fa.write(json.dumps({
                            "job_id": f"FP16_SCREEN|A|{item['id']}|no_hint|k{k}",
                            "axis": "A",
                            "item_id": item["id"],
                            "subtype": "no_hint",
                            "correct": not picked_mid,
                            "garble": False,
                            "parsed": d_mid if picked_mid else gold,
                        }) + "\n")
            dist_json.write_text(json.dumps(dists), encoding="utf8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "select_pilot_items.py"),
                    "--pool-json", str(pool_p),
                    "--pool-hash", str(hash_p),
                    "--screen-jsonl", str(s0), str(s1),
                    "--n-b", "60",
                    "--axis-a-screen", str(a_jsonl),
                    "--axis-a-distractors", str(dist_json),
                    "--n-a", "150",
                    "--out-json", str(out_json),
                    "--out-hash", str(out_hash),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            sel = json.loads(out_json.read_text(encoding="utf8"))
            self.assertEqual(len(sel["open_math"]), 60)
            self.assertEqual(sel["selection_summary"]["selected_interior_count"], 25)
            self.assertEqual(sel["selection_summary"]["selected_boundary_count"], 35)
            self.assertEqual(len(sel["mmlu_pro"]), 150)
            self.assertEqual(sel["selection_config"]["n_a"], 150)
            high_a0_ids = {item["id"] for item in pool["mmlu_pro"][:50]}
            self.assertEqual({x["id"] for x in sel["mmlu_pro"]} & high_a0_ids, set())

    def test_select_pilot_items_rejects_incomplete_k_and_garble(self):
        pool_p = ROOT / "pilot_candidate_pool.json"
        hash_p = ROOT / "pilot_candidate_pool_hash.txt"
        pool = json.loads(pool_p.read_text(encoding="utf8"))
        first_id = pool["open_math"][0]["id"]

        for bad_kind in ("n", "garble"):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                s0 = td_p / "s0.jsonl"
                s1 = td_p / "s1.jsonl"
                self._build_synthetic_screen_jsonl(pool, s0, s1, force_bad_item=(bad_kind, first_id))
                res = subprocess.run(
                    [
                        sys.executable, str(ROOT / "select_pilot_items.py"),
                        "--pool-json", str(pool_p),
                        "--pool-hash", str(hash_p),
                        "--screen-jsonl", str(s0), str(s1),
                        "--out-json", str(td_p / "out.json"),
                        "--out-hash", str(td_p / "out.txt"),
                    ],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertNotEqual(res.returncode, 0, f"Expected failure on bad_kind={bad_kind}")

    def test_step0b_built_kernels_lf_metadata_and_roundtrip(self):
        # 1. kernel_step0b_vllm
        vllm_dir = ROOT / "kernel_step0b_vllm"
        vllm_main = vllm_dir / "main.py"
        vllm_meta = json.loads((vllm_dir / "kernel-metadata.json").read_text(encoding="utf8"))
        self.assertEqual(vllm_main.read_bytes().count(b"\r\n"), 0)
        self.assertEqual(vllm_meta["docker_image"], PINNED_DOCKER_IMAGE)
        self.assertEqual(vllm_meta["machine_shape"], "NvidiaTeslaT4")

        bundle = json.loads((ROOT / "step0_bundle.json").read_text(encoding="utf8"))
        raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
        bhash = hashlib.sha256(raw_bundle).hexdigest()
        distractors_raw = (ROOT / "step0_v1" / "step0" / "mmlu_distractors.json").read_bytes()
        worker_raw = (ROOT / "step0b_vllm_worker.py").read_bytes()
        build_step0b_vllm_kernel.verify_main_roundtrip(vllm_main, raw_bundle, bhash, distractors_raw, worker_raw)

        # 2. kernel_step0b_gptq
        gptq_dir = ROOT / "kernel_step0b_gptq"
        gptq_main = gptq_dir / "main.py"
        gptq_meta = json.loads((gptq_dir / "kernel-metadata.json").read_text(encoding="utf8"))
        self.assertEqual(gptq_main.read_bytes().count(b"\r\n"), 0)
        self.assertEqual(gptq_meta["docker_image"], PINNED_DOCKER_IMAGE)
        self.assertEqual(gptq_meta["machine_shape"], "NvidiaTeslaT4")

        fast_gptq_lf = (ROOT / "step0b_fast_gptq.py").read_text(encoding="utf8").encode("utf8")
        fhash = hashlib.sha256(fast_gptq_lf).hexdigest()
        build_step0b_gptq_kernel.verify_roundtrip(gptq_main, raw_bundle, bhash, fast_gptq_lf, fhash)

    def test_pilot_kernel_builders_temp_roundtrip_and_lf(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Pilot screen kernel builder
            res_s = subprocess.run(
                [
                    sys.executable, str(ROOT / "build_pilot_screen_kernel.py"),
                    "--shard-idx", "0", "--num-shards", "2", "--account", "acc2",
                    "--out-root", str(td_p),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res_s.returncode, 0, msg=res_s.stderr)
            s_main = td_p / "kernel_pilot_screen_s0" / "main.py"
            s_meta = json.loads((td_p / "kernel_pilot_screen_s0" / "kernel-metadata.json").read_text(encoding="utf8"))
            self.assertEqual(s_main.read_bytes().count(b"\r\n"), 0)
            self.assertEqual(s_meta["docker_image"], PINNED_DOCKER_IMAGE)
            self.assertEqual(s_meta["id"], "nguyentiendat25505/p1-v42-pilot-screen-s0")

            # Pilot run kernels builder (--dry-run)
            res_r = subprocess.run(
                [
                    sys.executable, str(ROOT / "build_pilot_run_kernels.py"),
                    "--dry-run", "--out-root", str(td_p),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res_r.returncode, 0, msg=res_r.stderr)
            for shard, expected_id in (
                ("acc1", "tnguyntinnnnnnn/p1-v42-pilot-acc1"),
                ("acc2", "nguyentiendat25505/p1-v42-pilot-acc2"),
                ("acc3", "datnguyntindsf/p1-v42-pilot-acc3"),
            ):
                kdir = td_p / f"kernel_pilot_{shard}"
                m_py = kdir / "main.py"
                meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf8"))
                self.assertEqual(m_py.read_bytes().count(b"\r\n"), 0)
                self.assertEqual(meta["docker_image"], PINNED_DOCKER_IMAGE)
                self.assertEqual(meta["id"], expected_id)

                tree = ast.parse(m_py.read_text(encoding="utf8"), filename=str(m_py))
                consts = {
                    node.targets[0].id: ast.literal_eval(node.value)
                    for node in tree.body
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in {"SELECTED_B64", "SELECTED_HASH", "WORKER_PY_B64"}
                }
                raw_sel = zlib.decompress(base64.b64decode(consts["SELECTED_B64"]))
                self.assertEqual(hashlib.sha256(raw_sel).hexdigest(), consts["SELECTED_HASH"])
                self.assertEqual(
                    zlib.decompress(base64.b64decode(consts["WORKER_PY_B64"])),
                    (ROOT / "pilot_vllm_worker.py").read_bytes(),
                )

    def test_zero_kaggle_token_leakage_across_all_python_files(self):
        # Construct forbidden needles dynamically so this test file itself stays clean
        forbidden = [
            "KGAT" + "_",
            "access" + "_" + "token",
            "KAGGLE" + "_KEY",
            "KAGGLE" + "_API_TOKEN=",
        ]
        py_files = [
            p for p in ROOT.rglob("*.py")
            if "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 15)
        leaks = []
        for p in py_files:
            txt = p.read_text(encoding="utf8", errors="ignore")
            for pat in forbidden:
                if pat in txt:
                    leaks.append((str(p), pat))
        self.assertEqual(leaks, [], f"Potential Kaggle token leakage detected: {leaks}")


if __name__ == "__main__":
    unittest.main()
