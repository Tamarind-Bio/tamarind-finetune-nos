"""CPU smoke: the REAL train.py main() (NOS Lightning trainer, MLM diffusion model, data pipeline, tm_hooks), the REAL
predictor (NOS sampler with the guidance grid), then the conformance checker.

What is real: the CSV checks, the 80/20 split, NOS's data loading and tokenisation, the MLMDiffusion model with the
bert-small architecture and the regression head, the Lightning trainer with NOS's own callbacks and the tm_track
callbacks, the checkpoint directory the platform would register, the SDK's own predict() runner, NOS's sample_outer_loop.
What is stubbed (needs ANARCI/hmmer, 3 GB of ProtGPT2 weights, a GPU hour): the AHo alignment (a pad/truncate stand-in),
ProtGPT2 scoring (use_lm=False), the guidance grid (3 configurations instead of 180), the diffusion timesteps (4 instead
of 64), 3 epochs instead of 100, bert-small read from a locally written config.json instead of the hub.
Skipped when torch / pytorch_lightning / hydra are not installed (CI installs none of them).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, fake_align_chain

pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("hydra")

import nos_infer
import nos_prep
import train


def load_checker():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trained(tmp_path, monkeypatch, antibody_csv, fake_anarci_modules, bert_small_dir):
    run = tmp_path / "run"
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.setenv("TAMARIND_INPUTS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setenv("NOS_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("csvFile", json.dumps([str(antibody_csv)]))  # a one-element array: the list shape must be unwrapped
    monkeypatch.setenv("heavySequenceColumn", "heavy")
    monkeypatch.setenv("lightSequenceColumn", "light")
    monkeypatch.setenv("labelColumn", "pKd")
    monkeypatch.setenv("learningRate", "0.005")
    monkeypatch.setenv("batchRatio", "2")
    monkeypatch.chdir(ROOT)
    small = [
        "max_epochs=3", "min_epochs=3", "batch_size=8", "loader_workers=0", "val_sample_frequency=1000",
        f"model.network.bert_config_name={bert_small_dir}", "model.noise_schedule.timesteps=4",
    ]
    monkeypatch.setattr(train, "EXTRA_OVERRIDES", small)
    monkeypatch.setattr(nos_infer, "EXTRA_OVERRIDES", small[-2:])
    monkeypatch.setattr(nos_prep, "align_chain", fake_align_chain)
    train.main()
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
    chosen, _ = load_checker().chosen_checkpoint(records, ("val/loss", "min"), run)
    return run, Path(chosen), records


def test_training_run_reports_what_the_platform_reads(trained):
    run, chosen, records = trained
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    names = {k for m in metrics for k in m if k not in ("step", "time")}
    assert {"train/loss", "train/nll", "train/accuracy", "train/regression_mse", "train/regression_spearman",
            "val/loss", "val/nll", "val/regression_mse", "train/lr"} <= names
    assert any(n.startswith("final/") for n in names)  # the step-less summary of log_final
    assert records and all("val/loss" in r["metrics"] for r in records)

    datasets = [json.loads(line) for line in (run / "datasets.jsonl").read_text().splitlines()]
    assert {(d["role"], d["rows"]) for d in datasets} == {("train", 24), ("validation", 6)}

    sidecar = json.loads((chosen / "tamarind_sidecar.json").read_text())
    assert sidecar["baseModel"] == "mlm" and sidecar["hyperparameters"] == {"learningRate": 0.005, "batchRatio": 2}
    import torch

    state = torch.load(chosen / "checkpoint.ckpt", weights_only=True, map_location="cpu")["state_dict"]
    assert any(k.startswith("network.") for k in state)

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/loss:min",
         "--require-file", "tamarind_sidecar.json", "--require-file", "checkpoint.ckpt",
         "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_predictor_infills_cdrs_with_the_registered_checkpoint(trained, tmp_path, monkeypatch):
    _, chosen, _ = trained
    from seq_models import metrics
    from seq_models.util import numbering
    from tamarind.finetune import predict as sdk_predict

    import predictor

    monkeypatch.setattr(numbering, "align_chain", fake_align_chain)
    real = metrics.BioPythonSeqLabeler
    monkeypatch.setattr(metrics, "BioPythonSeqLabeler", lambda: real(use_lm=False))
    monkeypatch.setattr(nos_infer, "GUIDANCE_OPTIONS", {
        "step_size": [1.0], "stability_coef": [0.01], "num_steps": [2], "guidance_layer": ["last"],
        "return_best": [True, False],
    })
    monkeypatch.setenv("NOS_WORK_DIR", str(tmp_path / "infer"))
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "predict-run"))

    heavy, light = "EVQLVESGGGLVQPGRSMKLSCAASGFTFNNYDMAWVCQAPKKGLEWVATISYDGSST", "DIQMTQSPASLSASLGETVTIECLASEDIYSNLAWYQQKPGKS"
    out = tmp_path / "predictions.csv"
    sdk_predict.run(predictor.NosPredictor, weights_dir=chosen, inputs={
        "heavyChain": heavy, "lightChain": light, "regions": "hcdr1 hcdr2"}, out=out)

    import pandas as pd

    df = pd.read_csv(out)
    assert list(df.columns[:2]) == ["vh_sample", "vl_sample"]
    assert len(df) == 30  # 3 configurations (return_best True, False, and the autoregressive variant) x 10 samples
    assert {"vh_seed", "vl_seed", "sample_num", "vh_mask", "vl_mask", "sample_tag", "model_tag", "fixed_length",
            "guidance_step_size", "guidance_stability_coef", "guidance_num_steps", "guidance_guidance_layer",
            "guidance_return_best", "autoregressive_sample"} <= set(df.columns)
    assert set(df["sample_tag"]) == {"aho_hcdr1_hcdr2"} and df["model_tag"].str.startswith("mlm_").all()  # one tag per configuration
    assert df["vh_sample"].str.len().gt(0).all()

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(tmp_path / "run"), "--objective", "val/loss:min",
         "--predictions", str(out), "--columns", "vh_sample,vl_sample"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert "FAIL  predictions" not in done.stdout and "vh_sample" in done.stdout


def test_alignment_failure_is_the_built_in_message(trained, tmp_path, monkeypatch):
    _, chosen, _ = trained
    from seq_models.util import numbering

    import predictor

    monkeypatch.setattr(numbering, "align_chain", lambda *a, **k: (_ for _ in ()).throw(Exception("cannot align")))
    monkeypatch.setenv("NOS_WORK_DIR", str(tmp_path / "infer-bad"))
    model = predictor.NosPredictor()
    model.load(chosen)
    with pytest.raises(RuntimeError, match="Every sampling configuration failed"):
        model.predict({"heavyChain": "EVQL", "lightChain": "DIQM", "regions": "hcdr1"})
