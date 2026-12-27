"""Fetch only the configured official Parquet files using the Hub client."""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("datasets", choices=["source", "target"], nargs="+")
args = parser.parse_args()
tasks = json.loads((ROOT / "configs/tasks.json").read_text(encoding="utf-8"))
config = json.loads((ROOT / "configs/audit.json").read_text(encoding="utf-8"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
failed = False
for domain in args.datasets:
    spec = config[domain]
    folder = ROOT / "data" / domain / spec["revision"]
    acquired = {}
    for split in ("train", "test"):
        try:
            path = hf_hub_download(tasks[domain]["repo"], spec[split], repo_type="dataset",
                                   revision=spec["revision"], local_dir=folder,
                                   token=False if domain == "source" else True,
                                   etag_timeout=30)
            rows = pq.read_metadata(path).num_rows
        except (OSError, ValueError, HfHubHTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            print(domain, split, type(exc).__name__, status, flush=True)
            failed = True
            break
        acquired[split] = {"file": spec[split], "rows": rows}
        print(domain, split, rows, flush=True)
    if len(acquired) == 2:
        manifest = folder / "acquisition.json"
        if not manifest.exists():
            acquired["acquired_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
            manifest.write_text(json.dumps(acquired, indent=2), encoding="utf-8")
raise SystemExit(int(failed))
