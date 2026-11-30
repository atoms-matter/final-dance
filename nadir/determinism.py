"""Deterministic GPU retrieval: call set_deterministic() before the first CUDA call of a process (scripts/cfog_rank.py, scripts/retrieve_shared_vlad.py). No TF32, no cudnn autotuning, deterministic kernels (an op without one only warns), cuBLAS workspace fixed."""
import os


def set_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class deterministic_scope:
    """Context manager: the deterministic-retrieval flags of set_deterministic() inside the block, the previous settings restored after it (an engine that retrieves and matches in
    one process keeps the matcher's numerics unchanged; cuBLAS reads CUBLAS_WORKSPACE_CONFIG once, so set it before the first CUDA call)."""

    def __enter__(self):
        import torch
        self.prev = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
                     torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        set_deterministic()
        return self

    def __exit__(self, *exc):
        import torch
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = self.prev[:4]
        torch.use_deterministic_algorithms(self.prev[4], warn_only=self.prev[5])
        return False
