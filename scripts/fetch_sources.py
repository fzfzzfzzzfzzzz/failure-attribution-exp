"""Fetch pinned public sources without installing into the user's Python."""
import hashlib
import json
import pathlib
import tarfile
import urllib.request
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fa-exp/0.1"}), timeout=90) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def main():
    manifests = []
    for repo, dest in [("jaredpalmer/kev", "kev"), ("mingyin1/Agents_Failure_Attribution", "who_when"), ("ag2ai/whowhen_pro", "whowhen_pro")]:
        info = json.loads(get(f"https://api.github.com/repos/{repo}/commits/HEAD"))
        sha = info["sha"]
        target = ROOT / "vendor" / dest
        archive = ROOT / "data" / "raw" / f"{dest}-{sha}.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            archive.write_bytes(get(f"https://codeload.github.com/{repo}/tar.gz/{sha}"))
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                rel = pathlib.PurePosixPath(member.name).parts[1:]
                if not rel:
                    continue
                path = target.joinpath(*rel).resolve()
                if not path.is_relative_to(target.resolve()) or member.issym() or member.islnk():
                    raise ValueError("unsafe archive")
                if member.isfile():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data = tf.extractfile(member).read()
                    if path.exists() and path.read_bytes() != data:
                        raise FileExistsError(path)
                    path.write_bytes(data)
        m = dict(repo=repo, revision=sha, archive_bytes=archive.stat().st_size,
                 sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        manifests.append(m)
        print(json.dumps(m), flush=True)
    hf = json.loads(get("https://huggingface.co/api/datasets/Leoxx/whowhen_pro"))
    sha = hf["sha"]
    files = json.loads(get(f"https://huggingface.co/api/datasets/Leoxx/whowhen_pro/tree/{sha}/data"))
    print("Pro data sizes", [(x["path"], x["size"]) for x in files], flush=True)
    for name in ["README.md", "taxonomy.yaml", "data/text.jsonl"]:
        path = ROOT / "data" / "raw" / "whowhen_pro" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(get(f"https://huggingface.co/datasets/Leoxx/whowhen_pro/resolve/{sha}/{name}"))
        manifests.append(dict(repo="Leoxx/whowhen_pro", revision=sha, file=name,
                              bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(json.dumps(manifests[-1]), flush=True)
    out = ROOT / "data" / "raw" / "sources.json"
    out.write_text(json.dumps(manifests, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
