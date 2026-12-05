"""NOS antibody guided-diffusion finetuning, reporting through tm_track.

Port of the built-in `nos` tool (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: tool_scripts/run-nos.sh,
run_scripts/preprocess_nos.py, run_scripts/select_nos_checkpoint.py, get_inputs.py `nos`) over the upstream trainer
(ngruver/NOS @ 569f1c85, MIT, vendored in nos/). Same steps: ANARCI-align every row to AHo and split 80/20 with
random_state=42, then `python -m scripts.train_seq_model` (Hydra + PyTorch Lightning, 100 epochs, batch size 64).
The best-by-validation checkpoint is chosen by tm_track (tm_hooks.py), not by select_nos_checkpoint.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track
from nos_prep import TamarindInputError, prepare_training_set
from platform_io import single_path

ROOT = Path(__file__).resolve().parent
NOS_DIR = ROOT / "nos"
VOCAB_FILE = NOS_DIR / "vocab.txt"
EXTRA_OVERRIDES: list[str] = []  # Hydra overrides appended by the tests (empty in production)


@tm.training_run(
    gpu="T4",
    memory="24Gi",
    cpu=4,
    timeout_hours=24,
    hyperparameters={
        "learningRate": tm.Float(0.005, 0, 1),
        "batchRatio": tm.Int(5, 1),
    },
    objective=("val/loss", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "val/regression_mse"},
        {"type": "curve", "metric": "val/regression_spearman"},
        {"type": "curve", "metric": "val/accuracy"},
        {"type": "curve", "metric": "train/lr"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "scatter", "metric": "val/loss", "x": "learningRate"},
        {"type": "scatter", "metric": "val/loss", "x": "batchRatio"},
    ],
)
def main():
    hp = tm.hyperparameters()
    csv_file = single_path(os.environ.get("csvFile"), "csvFile", TamarindInputError)
    heavy = os.environ.get("heavySequenceColumn", "heavy_chain")
    light = os.environ.get("lightSequenceColumn", "light_chain")
    label = os.environ.get("labelColumn", "label")
    model_type = os.environ.get("modelType") or "mlm"
    # The architecture, not a pretrained model: NOS trains the diffusion network from scratch (prajjwal1/bert-small
    # supplies only the BERT config, and ProtGPT2 only scores the samples it draws while training).
    tm.base_model(f"nos-{model_type}-diffusion")

    work = Path(os.environ.get("NOS_WORK_DIR") or tempfile.mkdtemp(prefix="nos-work-"))
    work.mkdir(parents=True, exist_ok=True)

    train_df, valid_df = prepare_training_set(csv_file, heavy, light, label, work)
    # The 80/20 split is made by the tool (random_state=42) and is what checkpoints are selected on: no separate test set.
    tm_track.log_dataset_safe(train_df, "train", name="80% of aligned rows", key=["seq", "label"])
    tm_track.log_dataset_safe(valid_df, "validation", name="20% of aligned rows (random_state=42)", key=["seq", "label"])

    sidecar = {
        "baseModel": model_type,  # the built-in inference reads this from the model row: the Hydra `model` group
        "targetChannels": 1,
        "checkpoint": "checkpoint.ckpt",
        "hyperparameters": {"learningRate": hp["learningRate"], "batchRatio": int(hp["batchRatio"])},
        "upstream": "ngruver/NOS@569f1c85",
    }
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), str(NOS_DIR), env.get("PYTHONPATH", "")) if p)
    env["NOS_TM_SIDECAR"] = json.dumps(sidecar)
    env["TOKENIZERS_PARALLELISM"] = "false"
    # tamarind-utils tool_scripts/run-nos.sh
    cmd = [
        sys.executable, "-m", "scripts.train_seq_model",
        f"model={model_type}",
        f"model.optimizer.lr={hp['learningRate']}",
        f"data_dir={NOS_DIR / 'data'}",
        f"train_fn={work / 'train.csv'}",
        f"val_fn={work / 'valid.csv'}",
        f"vocab_file={VOCAB_FILE}",
        f"log_dir={work / 'logs'}",
        "target_cols=[label]",
        "model.network.target_channels=1",
        f"discr_batch_ratio={int(hp['batchRatio'])}",
        *EXTRA_OVERRIDES,
    ]
    print("[nos] $ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(NOS_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"NOS training failed (rc={proc.returncode})")

    records = recorded_checkpoints()
    if not records:
        raise RuntimeError("Training finished without recording a checkpoint; there is no model to register.")
    best = min((r for r in records if tm_track.numeric(r.get("metrics")).get("val/loss") is not None),
               key=lambda r: r["metrics"]["val/loss"], default=records[-1])
    tm_track.log_final(best.get("metrics"), best_step=best.get("step"))
    print(f"[nos] done; best checkpoint at step {best.get('step')}", flush=True)


def recorded_checkpoints() -> list[dict]:
    try:
        lines = (tm.run_dir() / "checkpoints.jsonl").read_text().splitlines()
    except OSError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


if __name__ == "__main__":
    main()
