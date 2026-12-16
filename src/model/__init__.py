import os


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
    """Size the numeric libraries' thread pools to the container, not the host.

    TensorFlow and PyTorch (OpenMP) size their pools from the host's core
    count. On the LMDS server (128 cores) TensorFlow's intra/inter-op pools
    plus PyTorch's pool exceed the executor's per-container thread limit
    (CONTAINER_PIDS_LIMIT, 512), and TensorFlow aborts mid-training with
    "pthread_create() failed". These must be set before torch/tensorflow are
    imported; values already set in the environment win.
    """
    n = str(_container_cpus())
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS"):
        os.environ.setdefault(var, n)
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")


_cap_thread_pools()

from model.model import PhaseFieldRankingModel  # noqa: E402  (after the thread caps)

# Wire the concrete model for the runner. This is the single tool-owned wiring
# point — the runner imports `handler` from here.
handler = PhaseFieldRankingModel()
