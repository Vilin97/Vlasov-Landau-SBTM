"""Convert offline wandb runs (wandb/offline-run-*) to CSV files of their scalar history.

Usage: python scripts/revision/read_offline.py OUT_DIR [RUN_DIR ...]
"""
import csv
import glob
import json
import os
import sys

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore


def read(path):
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    name, rows = None, []
    while True:
        try:
            data = ds.scan_data()
        except AssertionError:  # file still being written
            break
        if data is None:
            break
        rec = pb.Record()
        rec.ParseFromString(data)
        kind = rec.WhichOneof("record_type")
        if kind == "run":
            name = rec.run.display_name
        elif kind == "history":
            row = {}
            for it in rec.history.item:
                key = "/".join(it.nested_key) if it.nested_key else it.key
                try:
                    val = json.loads(it.value_json)
                except json.JSONDecodeError:
                    continue
                if isinstance(val, (int, float)):
                    row[key] = val
            if "E_L2" in row:
                rows.append(row)
    return name, rows


if __name__ == "__main__":
    out = sys.argv[1]
    runs = sys.argv[2:] or sorted(glob.glob("wandb/offline-run-*"))
    os.makedirs(out, exist_ok=True)
    for d in runs:
        f = glob.glob(os.path.join(d, "run-*.wandb"))
        if not f:
            continue
        name, rows = read(f[0])
        if not rows:
            continue
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(out, f"{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), rows[-1].get("time"))
