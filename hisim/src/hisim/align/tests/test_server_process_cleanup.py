from __future__ import annotations

import subprocess
import sys
import time

from run_acc_bench_compare import process_group_exists, stop_process


def test_stop_process_cleans_workers_after_leader_exits() -> None:
    leader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys; "
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(300)']); "
                "print(child.pid, flush=True)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert leader.stdout is not None
    child_pid = int(leader.stdout.readline().strip())
    leader.wait(timeout=5)

    assert process_group_exists(leader.pid)
    stop_process(leader)

    deadline = time.monotonic() + 2
    while process_group_exists(leader.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not process_group_exists(leader.pid), f"child pid {child_pid} survived cleanup"
