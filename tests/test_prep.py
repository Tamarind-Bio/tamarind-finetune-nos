"""Input preparation and the inference driver's pure logic (ported from tamarind-utils): no torch, no ANARCI."""

import pandas as pd
import pytest
from conftest import fake_align_chain

import nos_infer
import nos_prep


@pytest.fixture(autouse=True)
def _fake_alignment(monkeypatch):
    monkeypatch.setattr(nos_prep, "align_chain", fake_align_chain)


def test_split_is_80_20_shuffled_with_random_state_42_and_label_renamed(antibody_csv, tmp_path):
    train, valid = nos_prep.prepare_training_set(antibody_csv, "heavy", "light", "pKd", tmp_path / "work")
    assert (len(train), len(valid)) == (24, 6)  # 30 aligned rows (the bad one dropped silently): int(0.8 * 30)
    assert list(pd.read_csv(tmp_path / "work" / "train.csv").columns) == ["heavy", "light", "label", "seq", "full_seq"]
    first = train.iloc[0]["full_seq"].split(" ")
    assert first[0] == "[AbHC]" and first[150] == "[AbLC]" and first[-1] == "[Ag]" and len(first) == 300
    again, _ = nos_prep.prepare_training_set(antibody_csv, "heavy", "light", "pKd", tmp_path / "work2")
    assert again["seq"].tolist() == train["seq"].tolist()


def test_input_checks_use_the_built_in_messages(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("heavy,light,pKd\nAAA,CCC,high\nAAA,CCC,2.0\n")
    with pytest.raises(nos_prep.TamarindInputError, match="must contain only numbers for the NOS guidance label"):
        nos_prep.check_input_table(path, "heavy", "light", "pKd")
    with pytest.raises(nos_prep.TamarindInputError, match=r"Column\(s\) 'nope' not found"):
        nos_prep.check_input_table(path, "heavy", "nope", "pKd")
    with pytest.raises(nos_prep.TamarindInputError, match="CSV file not found"):
        nos_prep.check_input_table(tmp_path / "missing.csv", "heavy", "light", "pKd")


def test_regions_parser_accepts_commas_and_spaces_and_refuses_the_rest():
    assert nos_infer.parse_regions("hcdr1 hcdr2") == ["hcdr1", "hcdr2"] == nos_infer.parse_regions("hcdr1,hcdr2")
    with pytest.raises(ValueError, match="No regions"):
        nos_infer.parse_regions(" ,")
    with pytest.raises(ValueError, match="Unknown region"):
        nos_infer.parse_regions("HCDR1")
    with pytest.raises(ValueError, match="Unknown region"):
        nos_infer.parse_regions("hfr1")


def test_guidance_grid_is_180_configurations_for_mlm_and_120_otherwise():
    mlm = nos_infer.sampling_kwargs_list("mlm")
    assert len(mlm) == 180
    assert sum(1 for k in mlm if k["autoregressive_sample"]) == 60
    assert all(not k["guidance_kwargs"]["return_best"] for k in mlm if k["autoregressive_sample"])
    assert all(k["fixed_length"] is True for k in mlm)
    assert len(nos_infer.sampling_kwargs_list("gaussian")) == 120
    # the +guidance_kwargs.* flags of the wrapper are inert: every key they set is already a grid axis
    assert {k["guidance_kwargs"]["step_size"] for k in mlm} == {1.0, 0.5, 0.1}


def test_inputs_are_checked_before_the_gpu_is_reached():
    assert nos_infer.check_inputs("EVQL", "DIQM", None) == ["hcdr1", "hcdr2"]
    assert nos_infer.check_inputs("EVQL", "DIQM", "lcdr3 hcdr3") == ["lcdr3", "hcdr3"]
    with pytest.raises(ValueError, match="heavy chain and a light chain"):
        nos_infer.check_inputs("", "DIQM", "hcdr1")
