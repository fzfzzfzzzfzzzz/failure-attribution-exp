"""Freeze the paired E5 generation budget on every original native exam item in compact."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    source = a.panel.read_bytes().splitlines()
    keep = [s for s in source if (r := json.loads(s))["group"] == "native_math" and r["variant"] == "original"]
    if not keep or len({json.loads(s)["item_id"] for s in keep}) != len(keep):
        raise ValueError("Expected unique original native exam questions")
    a.output.write_bytes(b"\n".join(keep) + b"\n")
