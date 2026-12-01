"""Sequential, resumable orchestration for the Lowpoly City Stage 5 export.

Heavy CUDA steps are deliberately executed one at a time on the 6 GB RTX 3050.
The timing checkpoint is updated after each successful step so an interrupted run
can safely resume without overwriting completed artifacts.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TIMING_PATH = ROOT / "stage5_pipeline_timing.json"

STEPS = [
    ("step1_tsdf_dca", "mod_s5_01_tsdf_mc_and_dca.py", [], ROOT / "intermediate" / "raw_dca_scene_mesh.npz"),
    ("step2_modular_qem", "mod_s5_02_modular_split_cap_qem.py", ["--device", "cuda"], ROOT / "intermediate" / "modular_objects_mesh.npz"),
    ("step3_atlas_glb_obj", "mod_s5_03_atlas_glb_and_obj.py", [], ROOT / "stage5_mesh_manifest.json"),
    ("step4_webgl_viewer", "mod_s5_04_build_s5_viewer.py", [], ROOT / "lowpoly_city_stage5_modular_viewer.html"),
    ("step5_audit_qa_report", "mod_s5_05_audit_qa_and_report.py", [], ROOT / "STAGE5_MODULAR_MESH_REPORT.md"),
]


def load_state() -> dict:
    if TIMING_PATH.is_file():
        try:
            data = json.loads(TIMING_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"pipeline": "stage5_mesh_export", "status": "running", "steps": []}


def save_state(state: dict) -> None:
    state["updated_at_epoch_s"] = round(time.time(), 3)
    state["total_elapsed_s"] = round(sum(float(x.get("elapsed_s", 0.0)) for x in state["steps"]), 3)
    tmp = TIMING_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(TIMING_PATH)


def completed_names(state: dict) -> set[str]:
    return {str(x.get("name")) for x in state.get("steps", []) if x.get("status") == "completed"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Lowpoly City Stage 5 sequentially with resumable checkpoints")
    ap.add_argument("--resume", action="store_true", help="Skip a step only when its checkpoint and required output exist")
    ap.add_argument("--from-step", choices=[s[0] for s in STEPS], default=None)
    args = ap.parse_args()

    state = load_state()
    state["status"] = "running"
    state.setdefault("steps", [])
    done = completed_names(state)
    begin = args.from_step is None

    for name, script, script_args, required_output in STEPS:
        if name == args.from_step:
            begin = True
        if not begin:
            continue
        if args.resume and name in done and required_output.is_file():
            print(f"[RESUME] {name}: checkpoint + output found; skipping.", flush=True)
            continue

        print(f"[START] {name} ({script})", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(ROOT / script), *script_args], cwd=str(ROOT))
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            state["status"] = "failed"
            state["failed_step"] = name
            state["steps"].append({"name": name, "script": script, "status": "failed", "elapsed_s": elapsed, "returncode": proc.returncode})
            save_state(state)
            print(f"[FAILED] {name}: exit={proc.returncode}", flush=True)
            return proc.returncode
        if not required_output.is_file():
            state["status"] = "failed"
            state["failed_step"] = name
            state["steps"].append({"name": name, "script": script, "status": "missing_required_output", "elapsed_s": elapsed, "required_output": str(required_output)})
            save_state(state)
            raise FileNotFoundError(f"{name} exited successfully but did not produce {required_output}")
        state["steps"] = [x for x in state["steps"] if x.get("name") != name]
        state["steps"].append({"name": name, "script": script, "status": "completed", "elapsed_s": elapsed, "required_output": str(required_output)})
        save_state(state)
        print(f"[DONE] {name} in {elapsed:.2f}s", flush=True)

    state["status"] = "completed"
    state.pop("failed_step", None)
    save_state(state)
    print(f"[COMPLETE] Stage 5 finished in {state['total_elapsed_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
