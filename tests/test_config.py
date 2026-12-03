"""The decorators and config.json against the limits the platform enforces (tamarind-website custom_tool_finetune.py and
the conformance checker's rules), read from the source: the build reads these files without importing them."""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
MEMORY = {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi", "96Gi", "180Gi"}
RESERVED = {"model", "modelId", "baseModel", "trainingJob", "task"}


def decorator_kwargs(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        for dec in getattr(node, "decorator_list", []):
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == name:
                return {kw.arg: kw.value for kw in dec.keywords}
    raise AssertionError(f"no @tm.{name} in {path}")


def literal(node):
    if isinstance(node, ast.Call):  # tm.Float(0.005, 0, 1)
        return (node.func.attr, [ast.literal_eval(a) for a in node.args])
    if isinstance(node, ast.Dict):
        return {ast.literal_eval(k): literal(v) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def test_training_run_declares_the_built_in_form_and_valid_resources():
    kw = decorator_kwargs("train.py", "training_run")
    assert literal(kw["gpu"]) == "T4" and literal(kw["memory"]) in MEMORY and 1 <= literal(kw["cpu"]) <= 8
    assert 0 < literal(kw["timeout_hours"]) <= 24
    hp = literal(kw["hyperparameters"])
    # job_settings.js `nos`: learningRate default 0.005 in [0, 1]; batchRatio default 5 (the form has no bounds; min 1 added)
    assert hp == {"learningRate": ("Float", [0.005, 0, 1]), "batchRatio": ("Int", [5, 1])}
    assert not RESERVED & set(hp)
    assert literal(kw["objective"]) == ("val/loss", "min")
    plots = literal(kw["plots"])
    assert len(plots) <= 12
    for plot in plots:
        if plot["type"] == "scatter":
            assert plot["x"] in hp


def test_predictor_declares_valid_resources_inputs_and_outputs():
    kw = decorator_kwargs("predictor.py", "predictor")
    assert literal(kw["gpu"]) == "T4" and literal(kw["memory"]) in MEMORY  # the built-in's 16Gi is not valid
    names = [i["name"] for i in literal(kw["inputs"])]
    assert names == ["heavyChain", "lightChain", "regions"] and not RESERVED & set(names)
    assert set(literal(kw["outputs"])) == {"vh_sample", "vl_sample"}


def test_config_json_inputs_match_the_built_in_form():
    names = [i["name"] for i in CONFIG["inputs"]]
    assert names == ["csvFile", "heavySequenceColumn", "lightSequenceColumn", "labelColumn", "modelType"]
    assert not RESERVED & set(names)
    assert "finetune" not in CONFIG  # derived from the decorators at build; a hand-written block must equal it exactly
    assert all(re.match(r"^[A-Za-z][A-Za-z0-9_]*$", n) for n in names)
