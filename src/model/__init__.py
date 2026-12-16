import os
import random


def _container_cpus() -> int:
    """CPUs this process may actually use: the cgroup quota if there is one
    (docker --cpus), else the CPU affinity mask, else os.cpu_count()."""
    try:
        # cgroup v2: this process's own cgroup ("0::/path"; "/" inside docker).
        path = open("/proc/self/cgroup").read().split("::", 1)[1].strip()
        quota, period = open(f"/sys/fs/cgroup{path.rstrip('/')}/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError, IndexError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _cap_thread_pools() -> None:
    """Size every library's thread pools to the container, not the host.

    TensorFlow (incl. tf.data) and PyTorch size their pools from the CPUs the
    process may run on. The LMDS executor limits CPU by quota (--cpus 8), not
    by pinning cores, so on the 128-core server each library sees 128 CPUs and
    their pools together exceed the per-container thread limit
    (CONTAINER_PIDS_LIMIT, 512): TensorFlow aborts mid-training with
    "pthread_create() failed". So restrict this process's CPU affinity to as
    many cores as the quota allows (a random subset, so concurrent runs spread
    out) and set the thread-count variables to match. Threads inherit the
    affinity, so this must run before torch/tensorflow are imported.
    Values already set in the environment win.
    """
    n = _container_cpus()
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) > n:
            os.sched_setaffinity(0, random.sample(allowed, n))
    except (AttributeError, OSError):
        pass
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS"):
        os.environ.setdefault(var, str(n))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")


_cap_thread_pools()

from model.model import PhaseFieldRankingModel  # noqa: E402  (after the thread caps)

# Wire the concrete model for the runner. This is the single tool-owned wiring
# point — the runner imports `handler` from here.
handler = PhaseFieldRankingModel()
