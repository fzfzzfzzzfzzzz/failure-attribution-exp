"""Pinned, resumable downloads; shared cache for Windows data tools and WSL Kev."""
import hashlib
import json
import pathlib
import os

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
from huggingface_hub import snapshot_download, HfApi

manifest = []
for repo, revision in [("jaredpalmer/kev-4b", "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"),
                        ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b")]:
    path = pathlib.Path(snapshot_download(repo, revision=revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        allow_patterns=["*.json", "*.safetensors", "*.pt", "*.txt", "README.md", "LICENSE"], max_workers=3))
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    files = []
    remote_files = {x.rfilename:x for x in info.siblings}
    for p in sorted(path.iterdir()):
        if p.name not in remote_files:
            continue  # local resumable transport sidecars are not model artifacts
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(8*1024*1024), b""):
                h.update(b)
        remote = remote_files[p.name]
        actual = h.hexdigest()
        if remote.lfs and remote.lfs.sha256 != actual:
            raise ValueError(f"checksum mismatch: {p}")
        files.append(dict(file=p.name, bytes=p.stat().st_size, sha256=actual))
    manifest.append(dict(repo=repo, revision=revision, path=str(path.relative_to(ROOT)), files=files))
    (ROOT / "models/manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(repo, revision, "verified", sum(x["bytes"] for x in files), flush=True)
