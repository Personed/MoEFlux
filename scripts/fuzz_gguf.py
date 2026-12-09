#!/usr/bin/env python3
"""GGUF malformed-input fuzz harness: verify clean errors, never panics.

Mutates header fields, counts, offsets and truncation of a real GGUF header,
runs `moeflux inspect` on each mutation and fails if the process panics,
crashes (signal) or hangs instead of returning a structured error.
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

SOURCE = "benchmarks/raw/models/p-e-w_gpt-oss-20b-heretic-MXFP4_MOE.gguf"
BINARY = "./target/release/moeflux"
HEAD_BYTES = 1 << 20  # first MiB covers metadata + tensor headers


def mutations(head: bytes):
    out = []
    # truncation sweep
    for cut in [0, 3, 4, 8, 16, 24, 100, 4096, 65536]:
        out.append((f"truncate-{cut}", head[:cut]))
    # bit flips in header region
    rng = random.Random(20261209)
    for i in range(40):
        pos = rng.randrange(0, min(4096, len(head)))
        mutated = bytearray(head)
        mutated[pos] ^= 1 << rng.randrange(8)
        out.append((f"bitflip-{i}-at-{pos}", bytes(mutated)))
    # corrupted counts: tensor count and kv count huge
    for name, offset in [("n_tensors", 12), ("n_kv", 20)]:
        mutated = bytearray(head)
        mutated[offset : offset + 8] = struct.pack("<Q", 2**40)
        out.append((f"huge-{name}", bytes(mutated)))
    # bad magic
    mutated = bytearray(head)
    mutated[0:4] = b"XXXX"
    out.append(("bad-magic", bytes(mutated)))
    # version garbage
    mutated = bytearray(head)
    mutated[4:8] = struct.pack("<I", 99999)
    out.append(("bad-version", bytes(mutated)))
    # zeroed metadata region
    mutated = bytearray(head)
    mutated[24:4096] = b"\x00" * (4096 - 24)
    out.append(("zeroed-metadata", bytes(mutated)))
    return out


def main():
    with open(SOURCE, "rb") as f:
        head = f.read(HEAD_BYTES)
    failures = []
    results = []
    for name, blob in mutations(head):
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
            tmp.write(blob)
            path = tmp.name
        try:
            proc = subprocess.run(
                [BINARY, "inspect", "--model", path],
                capture_output=True,
                timeout=30,
            )
            stderr = proc.stderr.decode(errors="replace")
            panicked = "panicked" in stderr or proc.returncode < 0
            status = "panic" if panicked else ("clean-error" if proc.returncode != 0 else "parsed")
            results.append({"mutation": name, "status": status, "returncode": proc.returncode})
            if panicked:
                failures.append((name, stderr[:200]))
        except subprocess.TimeoutExpired:
            results.append({"mutation": name, "status": "hang", "returncode": None})
            failures.append((name, "timeout"))
        finally:
            os.unlink(path)
    report = {
        "experiment": "GGUF malformed-input fuzz",
        "mutations": len(results),
        "panics_or_hangs": len(failures),
        "results": results,
    }
    print(json.dumps(report, indent=2))
    if failures:
        print("FAILURES:", failures[:5], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
