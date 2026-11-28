"""Rebuild the 18-item private review selection from the frozen R0 case ledger."""

import argparse
import hashlib
import json
from pathlib import Path


def make_index(raw):
    original = json.loads(raw)
    if original["status"] != "OFFLINE_CASE_INDEX":
        raise ValueError("Expected the private R0 case ledger")
    picked = {group: rows[:2] for group, rows in original["cases"].items()}
    count = sum(map(len, picked.values()))
    if count != 18:
        raise ValueError("Expected the original 18 priority cases")
    index = dict(original, cases=picked, full_index_sha256=hashlib.sha256(raw).hexdigest(), chosen=count)
    # Preserve the original Windows byte format regardless of the current host.
    return (json.dumps(index, ensure_ascii=False, indent=2)+"\n").replace("\n", "\r\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_ledger", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Private experiment output")
    args = parser.parse_args()
    payload = make_index(args.case_ledger.read_bytes())
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
