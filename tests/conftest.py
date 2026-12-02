"""Fixtures are generated here, in code: example and test data files are never committed to this repo.

ANARCI (hmmer + the anarci/abnumber conda packages) is not installable on a laptop, so the tests align chains with a
stand-in that pads or truncates to the AHo lengths NOS needs (149 heavy, 148 light positions). The model, the data
pipeline, the trainer, the sampler and the tm_track hooks under test are the real ones.
"""

import json
import random
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "nos"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

AA = "ACDEFGHIKLMNPQRSTVWY"
# prajjwal1/bert-small config.json at revision 0ec5f86f (MIT): the only part of that model NOS loads. `model_type` is added: the hub
# file has none and transformers then guesses the architecture from substrings of the path, which for a pytest tmp path
# ("..._alignment_...") picked ALIGN.
BERT_SMALL_CONFIG = {
    "model_type": "bert",
    "hidden_size": 512, "hidden_act": "gelu", "initializer_range": 0.02, "vocab_size": 30522,
    "hidden_dropout_prob": 0.1, "num_attention_heads": 8, "type_vocab_size": 2, "max_position_embeddings": 512,
    "num_hidden_layers": 4, "intermediate_size": 2048, "attention_probs_dropout_prob": 0.1,
}


def fake_align_chain(seq, chain_id):
    """Stand-in for ANARCI AHo numbering: the residues, padded with gaps (or cut) to the AHo length."""
    n = 149 if chain_id.upper() == "H" else 148
    if str(seq).startswith("BAD"):
        raise Exception("Skipping because species is unknown")  # noqa: TRY002
    return (str(seq)[:n]).ljust(n, "-")


def random_chain(rng, n):
    return "".join(rng.choice(AA) for _ in range(n))


@pytest.fixture
def antibody_csv(tmp_path):
    rng = random.Random(0)
    lines = ["name,heavy,light,pKd"]
    for i in range(30):
        lines.append(f"ab{i},{random_chain(rng, 120)},{random_chain(rng, 107)},{rng.uniform(5, 9):.3f}")
    lines.append(f"bad,BAD{random_chain(rng, 100)},{random_chain(rng, 107)},7.0")  # ANARCI refuses it: dropped silently
    path = tmp_path / "antibodies.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def fake_anarci_modules(tmp_path, monkeypatch):
    """Importable `anarci` and `abnumber` (seq_models.util.numbering imports both at module load), in-process and for
    the training subprocess (PYTHONPATH)."""
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    (fakes / "anarci.py").write_text("def run_anarci(*a, **k):\n    raise RuntimeError('ANARCI is a stand-in in tests')\n")
    (fakes / "abnumber.py").write_text("class Chain:\n    pass\n")
    # Upstream's get_trainer passes `strategy=None` on a machine without CUDA, which pytorch-lightning 2.5 rejects (the platform
    # always has a GPU, so the branch never ran there). The product code is left as upstream wrote it; the CPU test process maps
    # None to "auto" through sitecustomize.
    (fakes / "sitecustomize.py").write_text(
        "import pytorch_lightning as pl\n"
        "_init = pl.Trainer.__init__\n"
        "def _patched(self, *args, **kwargs):\n"
        "    if 'strategy' in kwargs and kwargs['strategy'] is None:\n"
        "        kwargs['strategy'] = 'auto'\n"
        "    _init(self, *args, **kwargs)\n"
        "pl.Trainer.__init__ = _patched\n"
    )
    for name in ("anarci", "abnumber"):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
    mod = sys.modules["anarci"]
    mod.run_anarci = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ANARCI is a stand-in in tests"))
    monkeypatch.setenv("PYTHONPATH", str(fakes))
    return fakes


@pytest.fixture
def bert_small_dir(tmp_path):
    d = tmp_path / "bert-small"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(BERT_SMALL_CONFIG))
    return d
