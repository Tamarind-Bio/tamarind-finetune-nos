"""NOS antibody CDR infilling with a finetuned checkpoint.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  run_scripts/run_nos_inference.py (:16-109)    the 180-configuration guidance grid and the call into NOS's sampler
  run_scripts/nos_inference_regions.py          parse_regions / VALID_REGIONS (copied unchanged)
  tool_scripts/run-nos-inference.sh (:16-24)    the Hydra overrides (model group from the model row, target_channels=1,
                                                guidance_kwargs step_size 1.0, stability_coef 0.01, num_steps 10)
  get_inputs.py `nos_inference` (:18046-18066)  regions check, one-row seeds file (vh, vl)
  process_outputs.py `process_nos_inference` (:27762-27765)  vh_sample and vl_sample first

Nothing seeds torch, numpy or random here, as in the built-in tool: two calls with the same inputs give different rows.
"""

from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
NOS_DIR = ROOT / "nos"
CONFIG_DIR = NOS_DIR / "configs"
VOCAB_FILE = NOS_DIR / "vocab.txt"

# The CDRs NOS can infill; the website offers exactly these (job_settings.js nos-inference).
VALID_REGIONS = ("hcdr1", "hcdr2", "hcdr3", "lcdr1", "lcdr2", "lcdr3")
DEFAULT_REGIONS = "hcdr1,hcdr2"
EXTRA_OVERRIDES: list[str] = []  # Hydra overrides appended by the tests (empty in production)


def parse_regions(raw):
    """The regions as a list, from the value of the `regions` setting.

    Accepts spaces and commas both (a list setting arrives space-joined). Raises ValueError when nothing is left (an empty
    selection crashed inside NOS's sampler with nothing to infill), or when a name is not one of VALID_REGIONS."""
    regions = [r for r in raw.replace(",", " ").split() if r]
    if not regions:
        raise ValueError(
            "No regions were selected to redesign. Choose at least one CDR, for example "
            "hcdr1, hcdr2, hcdr3, lcdr1, lcdr2 or lcdr3."
        )
    unknown = [r for r in regions if r not in VALID_REGIONS]
    if unknown:
        raise ValueError(
            f"Unknown region(s): {', '.join(unknown)}. Choose from {', '.join(VALID_REGIONS)}."
        )
    return regions


# guidance grid of run_nos_inference.py:67-98 (the commented-out wider grid there is not carried)
GUIDANCE_OPTIONS = {
    "step_size": [1.0, 0.5, 0.1],
    "stability_coef": [10.0, 1.0, 0.1, 0.01, 0.001],
    "num_steps": [5, 10],
    "guidance_layer": ["last", "first"],
    "return_best": [True, False],
}
# +guidance_kwargs.* flags of run-nos-inference.sh: inert, because the loop skips any key already in the grid; they only
# make config.guidance_kwargs non-null.
CLI_GUIDANCE_KWARGS = {"step_size": 1.0, "stability_coef": 0.01, "num_steps": 10}


def sampling_kwargs_list(model_tag, guidance_kwargs=None):
    """The list of sampling configurations: 3 x 5 x 2 x 2 x 2 = 120 guidance settings, plus an autoregressive variant
    of every `return_best=False` one for the mlm model (60): 180 configurations."""
    combos = pd.DataFrame(
        list(itertools.product(*GUIDANCE_OPTIONS.values())),
        columns=list(GUIDANCE_OPTIONS.keys()),
    )
    for k in guidance_kwargs if guidance_kwargs is not None else CLI_GUIDANCE_KWARGS:
        if k in GUIDANCE_OPTIONS:
            continue
        combos[k] = (guidance_kwargs if guidance_kwargs is not None else CLI_GUIDANCE_KWARGS)[k]

    base_sampling_kwargs = {
        "fixed_length": True,
        "autoregressive_sample": False,
    }
    out = []
    for guidance_options in combos.to_dict("records"):
        kwargs = base_sampling_kwargs.copy()
        kwargs.update({"guidance_kwargs": guidance_options})
        out.append(kwargs)
        if "mlm" in model_tag and not guidance_options["return_best"]:
            kwargs = base_sampling_kwargs.copy()
            kwargs.update({
                "guidance_kwargs": guidance_options,
                "autoregressive_sample": True,
            })
            out.append(kwargs)
    return out


def ensure_import_paths():
    """`seq_models` (the vendored NOS package) lives in nos/, which is not on sys.path when the platform runs `python train.py`
    from /app (the tests put it there themselves). The model is built from a Hydra target in that package, so both load_model
    and sample need it importable."""
    for p in (str(NOS_DIR), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_model(ckpt_path, base_model="mlm", vocab_file=VOCAB_FILE):
    """The NOS model for `base_model` (the Hydra `model` group the training recorded) with the finetuned weights."""
    import hydra
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    ensure_import_paths()  # the Hydra target below is seq_models.model.mlm_diffusion.MLMDiffusion
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="sample", overrides=[
            f"model={base_model}",
            "model.network.target_channels=1",
            f"vocab_file={vocab_file}",
            *EXTRA_OVERRIDES,
        ])
    model = hydra.utils.instantiate(config.model, _recursive_=False)

    state_dict = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")["state_dict"]
    result = model.load_state_dict(state_dict, strict=False)
    if len(result.missing_keys) > 0:
        raise ValueError(f"Missing keys: {result.missing_keys}")
    elif len(result.unexpected_keys) > 0:
        print(f"Unexpected keys: {result.unexpected_keys}")

    if torch.cuda.is_available():
        model.cuda()
    model.eval()
    return model, config


def model_tag_of(config):
    model_tag = ""
    if "mlm" in config.model["_target_"]:
        model_tag += "mlm"
    elif "gaussian" in config.model["_target_"]:
        model_tag += "gaussian"
    return model_tag


def sample(model, config, heavy, light, regions, work_dir, vocab_file=VOCAB_FILE):
    """Run the whole grid for one (VH, VL) pair; returns combined_samples as a DataFrame, vh_sample and vl_sample first."""
    ensure_import_paths()
    from seq_models.sample import sample_outer_loop

    work_dir = Path(work_dir)
    results_dir = work_dir / "out"
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds_fn = work_dir / "input.csv"
    pd.DataFrame({"vh": [heavy], "vl": [light]}).to_csv(seeds_fn, index=False)

    model_tag = model_tag_of(config)
    try:
        sample_outer_loop(
            model,
            model_tag,
            str(results_dir),
            str(seeds_fn),
            str(vocab_file),
            ["aho"],
            [regions],
            sampling_kwargs_list(model_tag),
        )
    except ValueError as exc:
        if "No objects to concatenate" in str(exc):
            raise RuntimeError(
                "Every sampling configuration failed (the per-configuration errors are printed above). The usual cause is a "
                "heavy or light chain that ANARCI cannot align to AHo numbering (149 heavy / 148 light positions; rabbit, "
                "rat, mouse, human, rhesus, camel or alpaca)."
            ) from exc
        raise
    df = pd.read_csv(results_dir / "combined_samples.csv")
    return df[["vh_sample", "vl_sample"] + [c for c in df.columns if c not in ("vh_sample", "vl_sample")]]


def check_inputs(heavy, light, regions_raw):
    """get_inputs.nos_inference: a valid regions selection; the chains must be present."""
    if not str(heavy or "").strip() or not str(light or "").strip():
        raise ValueError("Both a heavy chain and a light chain sequence are required.")
    return parse_regions(str(regions_raw if regions_raw not in (None, "", "None") else os.getenv("regions", DEFAULT_REGIONS)))
