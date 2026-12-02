"""The tm_track callbacks the patched seq_models/trainer.py adds to its Lightning Trainer (instead of the WandbLogger).

* tm_track.lightning_callback: every `train_*` value NOS logs through self.log_dict (train_loss, train_nll,
  train_accuracy, train_regression_mse, train_regression_spearman, the per-timestep-bucket values) as `train/*`, decimated
  to stay under the UI's 20,000-point cap; at the end of every validation epoch the `val_*` values as `val/*` and, when
  `val/loss` (the diffusion NLL, what upstream's ModelCheckpoint(monitor="val_loss") selects on) improves, a checkpoint
  directory holding the complete artifact (checkpoint.ckpt + tamarind_sidecar.json).
* LearningRateToTm: `train/lr` once per epoch. Upstream logged it through LearningRateMonitor, which needs a Lightning
  logger; the offline WandbLogger is gone, so the value is forwarded here.

BEST CHECKPOINT: `val/loss` is the diffusion loss only. NOS adds the regression head's MSE (the guidance signal the label
trains) to the training loss, but not to the logged `train_loss`/`val_loss`, so the checkpoint selection, upstream's and
this one, ignores how well the label head fits. `val/regression_mse` and `val/regression_spearman` are reported too.

NOS_TM_SIDECAR (JSON, set by train.py) is written into the artifact for the predictor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytorch_lightning as pl

import tm_track

OBJECTIVE = ("val/loss", "min")
CHECKPOINT_FILE = "checkpoint.ckpt"
ENV_SIDECAR = "NOS_TM_SIDECAR"


def sidecar_payload() -> dict[str, Any]:
    raw = os.environ.get(ENV_SIDECAR, "")
    try:
        value = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def save_artifact(trainer: Any, pl_module: Any, path: Path) -> None:
    """The complete artifact: the model weights as a Lightning checkpoint without optimizer or loop state. The built-in
    inference reads only ['state_dict'] with torch.load(weights_only=True), so nothing else is needed."""
    trainer.save_checkpoint(str(Path(path) / CHECKPOINT_FILE), weights_only=True)


class LearningRateToTm(pl.Callback):
    def __init__(self, clock: tm_track.StepClock) -> None:
        super().__init__()
        self.clock = clock

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.optimizers:
            lr = trainer.optimizers[0].param_groups[0]["lr"]
            tm_track.log({"train/lr": lr}, step=self.clock.step(int(trainer.global_step)))


def build_callbacks(config: Any, num_train_batches: int) -> list[Any]:
    clock = tm_track.StepClock()
    tracker = tm_track.lightning_callback(
        module="pytorch_lightning",
        objective=OBJECTIVE,
        save_fn=save_artifact,
        sidecar=sidecar_payload(),
        stride=tm_track.Stride(total_steps=int(num_train_batches) * int(config.max_epochs)),
        clock=clock,
    )
    return [tracker, LearningRateToTm(clock)]
