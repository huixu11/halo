"""The Modal Volumes the Spark recovery runners share, by name and by where a container mounts each: the Hub cache that
keeps a model's download across containers, and the checkpoints Volume that keeps each training run under its name."""

from __future__ import annotations

from pathlib import PurePosixPath

HF_CACHE_VOLUME = "spark-recovery-hf-cache"
HF_CACHE_MOUNT = PurePosixPath("/hf-cache")
CHECKPOINTS_VOLUME = "spark-recovery-checkpoints"
CHECKPOINTS_MOUNT = PurePosixPath("/checkpoints")
