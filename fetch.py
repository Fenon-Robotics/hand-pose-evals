"""Small deterministic research subsets. Fetch only public files."""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from remotezip import RemoteZip


def get(path, url):
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    for i in range(6):
        try:
            r = requests.get(url, timeout=50)
            r.raise_for_status()
            if path.suffix in {".json", ".jsonl"}:
                if path.suffix == ".json":
                    r.json()
                else:
                    json.loads(r.text.splitlines()[0])
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return
        except Exception:
            if i == 5:
                raise
            time.sleep(
                max(
                    2**i, int(r.headers.get("Retry-After", 0)) if "r" in locals() else 0
                )
            )


def fetch(dataset):
    hf = "https://huggingface.co/datasets/"
    if dataset == "ehle":
        root = Path("data/ehle")
        url = hf + "ropedia-ai/EHLE/resolve/main/"
        meta = root / "metadata/clips.jsonl"
        get(meta, url + "metadata/clips.jsonl")
        jobs = [
            "clips/" + json.loads(x)["clip_id"] + "/labels.json"
            for x in meta.read_text().splitlines()
        ]
        get(Path("data/vidihand2.zip"), url + "baselines/vidihand2.zip")
    elif dataset == "hot":
        root = Path("data/hot")
        url = hf + "WANG-XIXI/EgoHandBench/resolve/main/datasets/hot3d/"
        split = Path("data/hot_split.json")
        get(split, url + "manifests/split.json")
        pools = json.loads(split.read_text())
        people = {x[:5] for x in pools["test"]}
        train = [x for x in pools["train"] if x[:5] not in people]
        ids = [
            next(x for x in train if x.startswith(p))
            for p in sorted({x[:5] for x in train})[:10]
        ]
        ids += [
            next(x for x in pools["test"] if x.startswith(p)) for p in sorted(people)
        ]
        jobs = [
            f"{d}/{x}.{ext}"
            for x in ids
            for d, ext in [
                ("cameras_json", "json"),
                ("mano", "npz"),
                ("mp4/rgb_480p", "mp4"),
            ]
        ]
    else:
        root = Path("data/ego_train")
        root.mkdir(exist_ok=True, parents=True)
        with RemoteZip(
            "https://ml-site.cdn-apple.com/datasets/egodex/part1.zip", timeout=60
        ) as z:
            files = sorted(
                [
                    x
                    for x in z.namelist()
                    if x.endswith(".mp4") and not x.split("/")[-1].startswith(".")
                ]
            )
            samples = random.Random(513).sample(files, 20)
            for f in samples:
                print(f, flush=True)
                for ext in (".hdf5", ".mp4"):
                    target = root / ("__".join(f.split("/")[-2:])[:-4] + ext)
                    if not target.exists():
                        target.write_bytes(z.read(f[:-4] + ext))
        return
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda x: get(root / x, url + x), jobs)):
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1])
