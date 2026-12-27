"""Replay the frozen pipeline in a new local workspace with no feature cache."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/audit.json").read_text(encoding="utf-8"))
STEPS = [
    ("pip_check", ["-m", "pip", "check"]),
    ("environment", ["-m", "pip", "freeze"]),
    ("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
    ("audit_source", ["scripts/audit_data.py", "source"]),
    ("audit_target", ["scripts/audit_data.py", "target"]),
    ("source_baselines", ["scripts/train_qevasion.py"]),
    ("source_cases", ["scripts/analyze_qevasion.py"]),
    ("source_segmentation", ["scripts/segment_qevasion.py"]),
    ("target_transfer", ["scripts/transfer_wildguard.py"]),
    ("target_efficiency", ["scripts/efficiency_wildguard.py"]),
    ("freeze", ["scripts/evaluate_final.py", "--freeze-only"]),
    ("official_test", ["scripts/evaluate_final.py"]),
]


def compare_manifests(work):
    from hashlib import file_digest

    for domain, names in (("source", ["train", "validation", "test"]),
                          ("target", ["train", "validation", "test", "train_10", "train_30", "train_100"])):
        for name in names:
            rel = Path(f"results/eda/{domain}/ids_{name}.csv")
            with (ROOT / rel).open("rb") as old, (work / rel).open("rb") as new:
                if file_digest(old, "sha256").digest() != file_digest(new, "sha256").digest():
                    raise ValueError(f"Regenerated audit IDs differ: {rel}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=datetime.now().strftime("stage8-%Y%m%d-%H%M%S"))
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted replay")
    args = parser.parse_args()
    if not args.name or not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.name):
        parser.error("name must contain ASCII letters, numbers, hyphens or underscores")
    work = ROOT / "results/reproduction" / args.name
    logs = work / "logs"
    status_path = work / "replay_status.json"
    if args.resume:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status["workspace"] != args.name or status["python"] != sys.version:
            raise ValueError("Replay workspace or Python version differs from the status record")
    else:
        work.mkdir(parents=True)
        logs.mkdir()
        for folder in ("scripts", "tests", "configs"):
            shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
        for domain in ("source", "target"):
            spec = PLAN[domain]
            for name in (spec["train"], spec["test"], "acquisition.json"):
                relative = Path("data") / domain / spec["revision"] / name
                dest = work / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, dest)
        snapshot = Path(".cache/verified") / PLAN["tokenizer_revision"]
        shutil.copytree(ROOT / snapshot, work / snapshot)
        status = {"workspace": args.name, "python": sys.version, "input_snapshots_reused": True,
                  "feature_cache_at_start": [], "started_utc": datetime.now(timezone.utc).isoformat(),
                  "steps": []}
    env = os.environ | {"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                        "PYTHONIOENCODING": "utf-8", "MPLCONFIGDIR": str(work / ".cache/matplotlib")}
    env.pop("HF_TOKEN", None)
    def save():
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    save()
    cache_process = None
    cache_started = None
    completed = {step["name"] for step in status["steps"] if step["state"] == "done"}
    attempts = {step["name"]: step for step in status["steps"]}
    for name, args in STEPS:
        if name in completed:
            continue
        if name == "target_transfer" and cache_process is not None:
            cache_code = cache_process.wait()
            cache_step.update(state="done" if cache_code == 0 else "failed", exit_code=cache_code,
                              seconds=perf_counter() - cache_started)
            save()
            if cache_code:
                raise SystemExit(cache_code)
        start = perf_counter()
        previous = attempts.get(name)
        log_path = logs / f"{name}.log"
        if previous:
            if previous["state"] == "running":
                previous["state"] = "interrupted"
            log_path = logs / f"{name}_retry_{len(status['steps'])}.log"
        step = {"name": name, "command": ["python", *args],
                "log": log_path.relative_to(work).as_posix(), "state": "running"}
        status["steps"].append(step)
        save()
        print("Running", name, flush=True)
        with log_path.open("wb") as log:
            result = subprocess.run([sys.executable, *args], cwd=work, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
        step.update(state="done" if result.returncode == 0 else "failed",
                    exit_code=result.returncode, seconds=perf_counter() - start)
        save()
        if result.returncode:
            raise SystemExit(result.returncode)
        if name == "audit_target":
            status["fixed_id_manifests_identical"] = compare_manifests(work)
            command = ["scripts/cache_wildguard.py"]
            cache_started = perf_counter()
            cache_step = {"name": "target_cold_cache", "command": ["python", *command],
                          "log": "logs/target_cold_cache.log", "state": "running"}
            status["steps"].append(cache_step)
            with (logs / "target_cold_cache.log").open("wb") as log:
                cache_process = subprocess.Popen([sys.executable, *command], cwd=work, env=env,
                                                 stdout=log, stderr=subprocess.STDOUT)
            save()
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print("Finished", work, flush=True)


if __name__ == "__main__":
    main()
