# SPDX-License-Identifier: Apache-2.0
"""Check that each completed operation survives finalization exactly once."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


expected = sorted((comm, rank, kind, sn + offset)
                  for comm in ("0x1", "0x2") for rank in range(2)
                  for kind, offset in (("coll", 0), ("p2p", 1)) for sn in range(8))

for interval in (-1, 0, 60_000_000):
    with tempfile.TemporaryDirectory() as output:
        env = {k: v for k, v in os.environ.items() if not k.startswith("NCCL_INSPECTOR_")}
        env.update(NCCL_INSPECTOR_ENABLE="1", NCCL_INSPECTOR_DUMP_DIR=output,
                   NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=str(interval),
                   NCCL_INSPECTOR_DUMP_COLL_RING_SIZE="8", NCCL_INSPECTOR_DUMP_P2P_RING_SIZE="8")
        subprocess.run([sys.argv[1]], env=env, check=True, timeout=10)
        log, = Path(output).glob("*.log")
        actual = []
        for line in log.read_text().splitlines():
            record = json.loads(line)
            header = record["header"]
            kind = "coll" if "coll_perf" in record else "p2p"
            sn = record[kind + "_perf"][kind + "_sn"]
            actual.append((header["id"], header["rank"], kind, sn))
        assert sorted(actual) == expected, (interval, actual)
        print(f"PASS interval {interval} us, {len(actual)} records")
