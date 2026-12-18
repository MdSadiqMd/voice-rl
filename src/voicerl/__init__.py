"""Experiments for "Reward symmetries are not conserved" (see docs/)."""
import os

# Fail with an out-of-memory error instead of letting MPS allocate past physical memory and swap.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.7")

# Checkpoints are cached locally; a stalled hub request must not be able to hang a run.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
