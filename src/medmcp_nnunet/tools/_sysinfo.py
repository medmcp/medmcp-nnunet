"""Resources this container may actually use (standard library only).

``os.cpu_count()``, which nnU-Net uses to size its worker pools, reports the host's
cores even when docker caps the container with ``--cpus``; a capped container
started with nnU-Net's defaults oversubscribes its quota.
"""

import math
import os
from pathlib import Path


def _cgroup_cpu_limit() -> float | None:
    """CPU quota in cores from cgroup v2 or v1, or None when unlimited."""
    try:  # v2: "<quota> <period>" or "max <period>"
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
        return None
    except (OSError, ValueError):
        pass
    try:  # v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
    except (OSError, ValueError):
        return None
    return quota / period if quota > 0 else None


def available_cpus() -> int:
    """CPUs this process may run on: affinity mask, capped by the cgroup quota."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        n = os.cpu_count() or 1
    limit = _cgroup_cpu_limit()
    if limit is not None:
        n = min(n, max(1, math.floor(limit)))
    return max(1, n)


def shm_bytes() -> int | None:
    """Total size of /dev/shm in bytes, or None if it cannot be read."""
    try:
        st = os.statvfs("/dev/shm")
    except OSError:
        return None
    return st.f_blocks * st.f_frsize
