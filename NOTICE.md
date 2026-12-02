# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `nos/LICENSE` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| NOS (ngruver/NOS) | MIT, Copyright (c) 2023 Nate Gruver | https://github.com/ngruver/NOS | vendored; licence text in `nos/LICENSE` |
| bert-small (prajjwal1/bert-small) | MIT (Hugging Face model tag) | https://huggingface.co/prajjwal1/bert-small | only config.json is baked; not stored in this repository |
| ProtGPT2 (nferruz/ProtGPT2) | Apache-2.0 (Hugging Face model tag and LICENSE file) | https://huggingface.co/nferruz/ProtGPT2 | weights; not stored in this repository |
| Conda environment (Anaconda `defaults` channel) | Anaconda terms of service (the Dockerfile accepts them, as the built-in image does) | https://www.anaconda.com/legal | OPEN: needs a licensing decision before this repo or image is public |
