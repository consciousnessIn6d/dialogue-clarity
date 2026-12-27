"""Fetch and verify the minimal public inference snapshot from the official Hub."""
import hashlib
import json
from pathlib import Path
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "sentence-transformers/all-MiniLM-L6-v2"
NAMES = ("modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
         "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.txt", "1_Pooling/config.json", "model.safetensors")


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            sleep(2**attempt)


metadata = json.loads(fetch(f"https://huggingface.co/api/models/{REPO}?blobs=true"))
revision = metadata["sha"]
folder = ROOT / ".cache" / "verified" / revision
files = {entry["rfilename"]: entry for entry in metadata["siblings"]}
for name in NAMES:
    entry = files[name]
    data = fetch(f"https://huggingface.co/{REPO}/resolve/{revision}/{name}?download=true")
    if len(data) != entry["size"]:
        raise ValueError(f"incomplete {name}")
    if "lfs" in entry:
        verified = hashlib.sha256(data).hexdigest() == entry["lfs"]["sha256"]
    else:
        header = f"blob {len(data)}\0".encode()
        verified = hashlib.sha1(header + data).hexdigest() == entry["blobId"]
    if not verified:
        raise ValueError(f"hash mismatch for {name}")
    dest = folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(name, len(data), flush=True)
print(revision)
