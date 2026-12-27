"""Probe official repository files without downloading dataset rows."""
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REPOS = ("ailsntua/QEvasion", "allenai/wildguardmix")


def probe(repo):
    token_file = Path(os.environ.get("HF_TOKEN_PATH", Path(os.environ.get(
        "HF_HOME", Path.home() / ".cache/huggingface")) / "token"))
    token = os.environ.get("HF_TOKEN")
    if not token and token_file.is_file():
        token = token_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    result = {"repo": repo, "credential_present": bool(token)}
    try:
        base = "https://huggingface.co"
        with urlopen(Request(f"{base}/api/datasets/{repo}", headers=headers), timeout=25) as r:
            info = json.load(r)
        result.update(revision=info["sha"], gated=info.get("gated"))
        files = [item["rfilename"] for item in info["siblings"]
                 if item["rfilename"].lower().endswith((".parquet", ".jsonl", ".csv", ".jsonl.gz"))]
        if not files:
            result["status"] = "no data file identified"
            return result
        # HEAD checks actual data access. No automatic redirects with credentials.
        from urllib.request import HTTPRedirectHandler, build_opener
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None
        opener = build_opener(NoRedirect)
        checks = {}
        for name in files:
            url = f"{base}/datasets/{repo}/resolve/{info['sha']}/{name}"
            try:
                with opener.open(Request(url, method="HEAD", headers=headers), timeout=20) as r:
                    checks[name] = r.status
            except HTTPError as e:
                checks[name] = e.code
        result["head_http"] = checks
        result["status"] = ("hub granted file requests" if all(c in (200, 302, 307) for c in checks.values())
                            else "inspect file HTTP statuses")
    except HTTPError as e:
        result["status"] = f"HTTP {e.code}"
    except (URLError, OSError) as e:
        result["status"] = f"network error: {type(e).__name__}"
    return result


if __name__ == "__main__":
    report = [probe(repo) for repo in REPOS]
    out = ROOT / "results" / "access.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
