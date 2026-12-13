"""Build a fixed, resumable FineWeb-Edu stream of GPT-2 IDs for the scale study.

Only preparation needs requests, tiktoken and PyArrow. No authentication or
remote dataset code. Pinned Parquet file hashes come from the Hub LFS index.
"""
import hashlib
import json
import random
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = "HuggingFaceFW/fineweb-edu"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SOURCE = dict(repo=REPO, revision=REV, config="sample-100BT", tokenizer="gpt2",
              vocab_size=50257, eot=50256, encoding="<u2", pack_version=1,
              split="sha256(utf8 text)[:8] big-endian mod 1000 == 0 for validation",
              file_order_seed=42)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(temp, path):
    """Retry a closed file's atomic rename if Windows briefly locks it."""
    for attempt in range(7):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 6:
                raise
            time.sleep(0.05 * 2**attempt)


def save_json(path, data):
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    publish(temp, path)


def index():
    import requests
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}"
    response = requests.get(url, params={"blobs": "true"}, timeout=60)
    response.raise_for_status()
    meta = response.json()
    if meta["sha"] != REV:
        raise ValueError("Wrong dataset revision")
    parts = [dict(path=r["rfilename"], size=r["size"], sha256=r["lfs"]["sha256"])
             for r in meta["siblings"]
             if re.fullmatch(r"sample/100BT/\d+_\d+\.parquet", r["rfilename"])]
    if len(parts) != 140:
        raise ValueError("Incomplete FineWeb-Edu 100BT index")
    parts.sort(key=lambda r: r["path"])
    random.Random(SOURCE["file_order_seed"]).shuffle(parts)
    return parts


def download(part, path):
    import requests
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{part['path']}"
    for attempt in range(4):
        try:
            print("Downloading", part["path"], "attempt", attempt+1, flush=True)
            with requests.get(url, stream=True, timeout=(20, 150)) as response, path.open("wb") as f:
                response.raise_for_status()
                for chunk in response.iter_content(2**20):
                    f.write(chunk)
            if path.stat().st_size != part["size"] or file_hash(path) != part["sha256"]:
                raise ValueError(f"Parquet checksum failed for {part['path']}")
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * 2**attempt)


def texts(part, root):
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / "source.parquet"
        download(part, p)
        with pq.ParquetFile(p) as parquet:
            for batch in parquet.iter_batches(batch_size=1024, columns=["text"]):
                yield batch.column(0).to_pylist()


def split(text):
    key = hashlib.sha256(text.encode("utf8")).digest()
    return "val" if int.from_bytes(key[:8], "big") % 1000 == 0 else "train"


def pack(batches, handles, counts, limits, encoder):
    """The two streams never share buffers. Exactly one lookahead ID per split."""
    for batch in batches:
        rows = [(split(t), t) for t in batch if t]
        rows = [(k, t) for k, t in rows if counts[k] < limits[k]]
        if not rows:
            continue
        ids = encoder.encode_ordinary_batch([t for _, t in rows])
        for (k, _), tokens in zip(rows, ids, strict=True):
            room = limits[k] - counts[k]
            if room:
                tokens.append(encoder.eot_token)
                ids16 = np.asarray(tokens[:room], dtype="<u2")
                handles[k].write(ids16.tobytes())
                counts[k] += len(ids16)
        if counts == limits:
            return


def prepare(root, train_tokens, val_tokens):
    import tiktoken
    from contextlib import ExitStack, closing
    root.mkdir(exist_ok=True, parents=True)
    parts = index()
    encoder = tiktoken.get_encoding("gpt2")
    if (encoder.n_vocab, encoder.eot_token) != (SOURCE["vocab_size"], SOURCE["eot"]):
        raise ValueError("Expected GPT-2 BPE")
    limits = {"train": train_tokens + 1, "val": val_tokens + 1}
    progress, manifest = root / "progress.json", root / "manifest.json"
    spec = dict(source=SOURCE, limits=limits, tiktoken=tiktoken.__version__)
    if manifest.exists():
        raise FileExistsError("Completed dataset already exists. Choose a new directory.")
    if progress.exists():
        state = json.loads(progress.read_text())
        if state["spec"] != spec or state["shards"] != parts[:len(state["shards"])]:
            raise ValueError("Incompatible partial data")
    else:
        if any(root.glob("*.bin")):
            raise FileExistsError("Unmanaged token files in output directory")
        state = dict(spec=spec, counts={"train": 0, "val": 0}, shards=[])
        save_json(progress, state)
    counts = state["counts"]
    with ExitStack() as stack:
        files = {}
        for k in limits:
            path = root / (k + ".bin")
            f = stack.enter_context(path.open("r+b" if path.exists() else "x+b"))
            if path.stat().st_size < counts[k] * 2:
                raise ValueError(f"Short partial stream {k}")
            # Roll back only the uncommitted tail of our own interrupted shard.
            f.seek(counts[k] * 2)
            f.truncate()
            files[k] = f
        for part in parts[len(state["shards"]):]:
            if counts == limits:
                break
            with closing(texts(part, root)) as batches:
                pack(batches, files, counts, limits, encoder)
            for f in files.values():
                f.flush()
            state["shards"].append(part)
            save_json(progress, state)
            print(part["path"], counts, flush=True)
    if counts != limits:
        raise ValueError(f"Source exhausted at {counts}, required {limits}")
    state["sha256"] = {k: file_hash(root / (k + ".bin")) for k in limits}
    save_json(manifest, state)
    print("Prepared", manifest, file_hash(manifest))


def open_streams(root, train_tokens, val_tokens, *, source=SOURCE):
    p = root / "manifest.json"
    meta = json.loads(p.read_text())
    if meta["spec"]["source"] != source or meta["spec"]["limits"] != meta["counts"]:
        raise ValueError("Dataset identity or packing mismatch")
    arrays = {}
    for k, required in (("train", train_tokens), ("val", val_tokens)):
        path = root / (k + ".bin")
        if path.stat().st_size != meta["counts"][k] * 2 or meta["counts"][k] <= required:
            raise ValueError(f"Insufficient {k} tokens, including one lookahead ID")
        if file_hash(path) != meta["sha256"][k]:
            raise ValueError(f"{k} stream checksum failed")
        arrays[k] = np.memmap(path, mode="r", dtype="<u2")
    return arrays, file_hash(p)


def batches(stream, offset, count, batch, length, device):
    """Predict each target exactly once. The last microbatch may be short."""
    if offset < 0 or count < 1 or offset + count >= len(stream):
        raise ValueError("Training window exceeds packed stream or lacks lookahead")
    while count:
        n = min(count, batch * length)
        width = length if n >= length else n
        n = (n // width) * width
        ids = torch.from_numpy(stream[offset:offset+n+1].astype(np.int64)).to(device)
        yield ids[:-1].view(-1, width), ids[1:].view(-1, width)
        offset += n
        count -= n
