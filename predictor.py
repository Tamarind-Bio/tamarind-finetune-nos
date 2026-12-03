"""Predictor for models trained by this tool: NOS guided-diffusion CDR infilling of an antibody.

Port of the built-in nos-inference (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, see nos_infer.py). One
(VH, VL) pair per call; the call runs NOS's whole 180-configuration guidance grid (10 samples each, up to 1,800 rows;
measured 61 minutes on a T4 on staging for one region, 1,800 rows; the built-in tool's notes say about 80). The rows are
predictions.csv with vh_sample and vl_sample first, then NOS's own columns (seeds, masks, the sampling configuration).

Models trained by this tool only: the model row's `baseModel` is the sidecar's `baseModel` here.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import tamarind as tm

import nos_infer


@tm.predictor(
    gpu="T4",
    memory="24Gi",
    task="generate",
    inputs=[
        {"name": "heavyChain", "type": "sequence", "required": True, "displayName": "Heavy Chain Sequence",
         "descr": "Heavy chain sequence"},
        {"name": "lightChain", "type": "sequence", "required": True, "displayName": "Light Chain Sequence",
         "descr": "Light chain sequence"},
        {"name": "regions", "type": "text", "required": True, "default": "hcdr1,hcdr2", "displayName": "Regions to Infill",
         "descr": "The model will mutate the selected regions (aho numbering) while keeping other regions fixed. "
                  "Comma or space separated, from hcdr1, hcdr2, hcdr3, lcdr1, lcdr2, lcdr3."},
    ],
    outputs={"vh_sample": "sequence", "vl_sample": "sequence"},
)
class NosPredictor:
    def load(self, artifact_dir):
        """artifact_dir is the ONE registered directory: checkpoint.ckpt (state_dict) and tamarind_sidecar.json."""
        directory = Path(artifact_dir)
        sidecar = directory / "tamarind_sidecar.json"
        self.sidecar = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        self.base_model = self.sidecar.get("baseModel") or "mlm"
        checkpoint = directory / self.sidecar.get("checkpoint", "checkpoint.ckpt")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{directory} holds no checkpoint.ckpt")
        self.model, self.config = nos_infer.load_model(checkpoint, self.base_model)

    def predict(self, inputs):
        def value(name, default=None):
            v = inputs.get(name)
            if v in (None, "", "None"):
                v = os.environ.get(name)
            return default if v in (None, "", "None") else v

        heavy, light = value("heavyChain", ""), value("lightChain", "")
        regions = nos_infer.check_inputs(heavy, light, value("regions", nos_infer.DEFAULT_REGIONS))
        work = Path(os.environ.get("NOS_WORK_DIR") or tempfile.mkdtemp(prefix="nos-infer-"))
        df = nos_infer.sample(self.model, self.config, str(heavy).strip(), str(light).strip(), regions, work)
        return df.to_dict("records")
