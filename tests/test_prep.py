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


def _table(tmp_path, rows):
    path = tmp_path / "t.csv"
    if rows is None:  # a zero-byte upload: no header at all
        path.write_text("")
        return path
    path.write_text("heavy,light,pKd\n" + "\n".join(",".join(str(c) for c in r) for r in rows) + "\n")
    return path


GOOD_H, GOOD_L = "EVQLVESGG", "DIQMTQSPA"
BAD_H = "BAD" + GOOD_H


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([(BAD_H, GOOD_L, 1.0), (BAD_H, GOOD_L, 2.0)], "Only 0 of the 2 antibodies could be aligned"),
        ([(GOOD_H, GOOD_L, 1.0), (BAD_H, GOOD_L, 2.0), (BAD_H, GOOD_L, 3.0)], "Only 1 of the 3 antibodies could be aligned"),
        ([(GOOD_H, GOOD_L, 1.0), (GOOD_H, GOOD_L, ""), (GOOD_H, GOOD_L, 3.0)], r"has 1 blank value\(s\) among the 3 antibodies.*data rows 2,"),
        ([(GOOD_H, GOOD_L, ""), (GOOD_H, GOOD_L, ""), (GOOD_H, GOOD_L, 3.0)], r"has 2 blank value\(s\).*data rows 1, 2,"),
        (None, "The uploaded CSV is empty"),  # pandas raised EmptyDataError, which reached the customer unexplained
        ([], "has a header but no data rows"),  # used to die on a bare KeyError ('seq') in process_dataframe_with_alignment
    ],
)
def test_runs_that_would_train_on_nothing_or_on_nan_are_refused_before_training(tmp_path, rows, message):
    with pytest.raises(nos_prep.TamarindInputError, match=message):
        nos_prep.prepare_training_set(_table(tmp_path, rows), "heavy", "light", "pKd", tmp_path / "work")
    assert not (tmp_path / "work" / "train.csv").exists()  # nothing was written for a trainer to pick up


@pytest.mark.parametrize(
    "rows",
    [
        [(GOOD_H, GOOD_L, 1.0), (GOOD_H, GOOD_L, 2.0)],  # two aligned rows: one train, one validation
        [(GOOD_H, GOOD_L, 1.0), (GOOD_H, GOOD_L, 2.0), (BAD_H, GOOD_L, "")],  # a blank label on a row ANARCI drops anyway
    ],
)
def test_valid_runs_are_unchanged_by_the_guards(tmp_path, rows):
    train, valid = nos_prep.prepare_training_set(_table(tmp_path, rows), "heavy", "light", "pKd", tmp_path / "work")
    assert (len(train), len(valid)) == (1, 1) and not train["label"].isna().any() and not valid["label"].isna().any()


def test_the_nos_package_is_importable_for_the_model_load(monkeypatch):
    # The platform runs `python train.py` from /app, where nos/ (the seq_models package) is not on sys.path, and load_model builds the
    # model from a Hydra target in that package: it must put the path there itself (conftest adds it for the tests, which hid this).
    import sys

    kept = [p for p in sys.path if p not in (str(nos_infer.NOS_DIR), str(nos_infer.ROOT))]
    monkeypatch.setattr(sys, "path", kept)
    nos_infer.ensure_import_paths()
    assert str(nos_infer.NOS_DIR) in sys.path and str(nos_infer.ROOT) in sys.path
