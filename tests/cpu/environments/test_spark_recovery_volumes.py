"""The Modal Volumes the Spark recovery runners share: both runners take every Volume's name and mount from the one
Modal-free module and spell none of them themselves."""

import pytest

from scripts.environments.spark_recovery import volumes
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY, imported_modules

NAMES = ("HF_CACHE_VOLUME", "HF_CACHE_MOUNT", "CHECKPOINTS_VOLUME", "CHECKPOINTS_MOUNT")


def test_both_runners_take_every_volume_and_mount_from_the_one_module():
    spelled = [str(getattr(volumes, name)) for name in NAMES]
    assert len(set(spelled)) == len(NAMES)
    for runner in ("modal_training.py", "modal_evaluation.py"):
        path = SPARK_RECOVERY / runner
        assert {f"{volumes.__name__}.{name}" for name in NAMES} <= imported_modules(path), runner
        source = path.read_text(encoding="utf-8")
        assert not [value for value in spelled if f'"{value}"' in source], runner


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
