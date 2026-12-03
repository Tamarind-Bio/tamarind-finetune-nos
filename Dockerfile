# syntax=docker/dockerfile:1
# NOS (guided discrete diffusion for antibodies, ngruver/NOS, MIT): finetuning + serving. Everything the run needs is
# baked here, outside /app: the runtime has no network.
FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl ca-certificates bzip2 build-essential \
    && rm -rf /var/lib/apt/lists/*

# Miniconda at a PINNED installer (the `latest` installer floats its base interpreter).
RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-py314_26.5.3-1-Linux-x86_64.sh -o /tmp/mc.sh \
    && bash /tmp/mc.sh -b -p /opt/miniconda3 \
    && rm /tmp/mc.sh \
    && /opt/miniconda3/bin/conda --version

# The tool env, built in two stages as the built-in tool's image is (the pin set is a self-consistent closure that a
# strict all-at-once resolver rejects: e.g. biotite 1.2.0's numpy>=2 metadata against the pinned numpy==1.24.0 that
# coexists fine, which `pip check` also reports on the built-in image):
#   (1) conda, binary dependencies only: python 3.10 + hmmer 3.3.2 + abnumber 0.1.4 (-> ANARCI)
#   (2) pip --no-deps from the exact freeze, which installs the closure verbatim, with no re-solve.
# The conda export lists the Anaconda `defaults` channel, so its terms are accepted here, as in the built-in image.
COPY build/nos-conda-only.yml build/nos-pip-requirements.txt /opt/nos-build/
RUN /opt/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && /opt/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && /opt/miniconda3/bin/conda env create -f /opt/nos-build/nos-conda-only.yml \
    && /opt/miniconda3/envs/nos_try2/bin/pip install --no-cache-dir --no-deps -r /opt/nos-build/nos-pip-requirements.txt \
    && /opt/miniconda3/bin/conda clean -afy

# biopython 1.79 (NOT newer: Bio.SubsMat was removed in 1.80 and abnumber 0.1.4 imports it) and the Tamarind SDK from the
# pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset), both resolved under the freeze as constraints so
# nothing in the pinned closure moves.
RUN /opt/miniconda3/envs/nos_try2/bin/pip install --no-cache-dir -c /opt/nos-build/nos-pip-requirements.txt \
    "biopython==1.79" \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz

# `python` is the tool env's interpreter, and the env's `hmmscan` (ANARCI) resolves from the same bin directory.
ENV PATH=/opt/miniconda3/envs/nos_try2/bin:$PATH

# The two Hugging Face models the code loads by name, from the public hub at pinned revisions, then forced offline:
#   prajjwal1/bert-small  (MIT)         AutoConfig.from_pretrained in the diffusion network: config.json only
#   nferruz/ProtGPT2      (Apache-2.0)  BioPythonSeqLabeler in metrics.evaluate_samples (the training-time sampling
#                                       callback every 4th epoch AND every sampling configuration at inference)
ENV HF_HOME=/opt/hf
# The code asks for both by name (default revision "main"), and a download by commit hash writes no refs/main, so the offline lookup
# would find nothing: point refs/main at the pinned revision of each.
RUN python -c "\
import pathlib; \
from huggingface_hub import snapshot_download; \
hub = pathlib.Path('/opt/hf/hub'); \
b = '0ec5f86f27c1a77d704439db5e01c307ea11b9d4'; g = 'ff981fc96771d6f6d3b6453f94772d3cb6c7b90b'; \
snapshot_download('prajjwal1/bert-small', revision=b, allow_patterns=['config.json']); \
snapshot_download('nferruz/ProtGPT2', revision=g); \
[(hub / d / 'refs').mkdir(parents=True, exist_ok=True) or (hub / d / 'refs' / 'main').write_text(r) for d, r in (('models--prajjwal1--bert-small', b), ('models--nferruz--ProtGPT2', g))]" \
    && echo "95ee34898a635ad046aa3c53a08f50ca169ff67443db50c0ba328320d8ed1f04  $(find /opt/hf/hub/models--nferruz--ProtGPT2/blobs -size +1G)" | sha256sum -c -
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Fail the build loudly if the env or the tool imports are broken.
RUN python -c "import torch, hydra, omegaconf, transformers, anarci, abnumber, pandas, numpy, sklearn, Bio, wandb, tamarind; \
print('imports ok, torch', torch.__version__, 'wandb', wandb.__version__)" \
    && python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('prajjwal1/bert-small'); print('bert-small config ok offline')" \
    && python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('nferruz/ProtGPT2'); print('ProtGPT2 tokenizer ok offline')"

WORKDIR /app
COPY . /app
