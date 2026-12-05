# NOS Antibody Generation

Finetune [NOS](https://github.com/ngruver/NOS) (guided discrete diffusion over antibody heavy and light chains, MLM corruption) on
your own antibodies and a numeric property of interest, on Tamarind. Watch the training and validation loss live, compare runs in
Experiments, and use the finetuned model to infill antibody CDRs toward higher values of the property. Open source; fork it to
change the training. It is a port of Tamarind's built-in NOS Antibody Generation and NOS Infilling tools, with the reporting the
built-in trainer lacks.

## What it trains

The NOS MLM-diffusion model (a BERT-small sized transformer over AHo-aligned antibodies) together with a regression head on your label,
which provides the guidance signal at sampling time. Steps, as the built-in tool:

1. Every row's heavy and light chain is aligned to AHo numbering with ANARCI (species rabbit, rat, mouse, human, rhesus, camel).
   Rows whose heavy chain does not align to 149 positions or whose light chain does not align to 148 are **dropped silently**
   (the counts are printed in the log).
2. The aligned rows are shuffled with `random_state=42` and split 80% train / 20% validation.
3. `python -m scripts.train_seq_model` (Hydra + PyTorch Lightning): 100 epochs, batch size 64, gradient clip 10, AdamW with a linear
   warmup schedule, 64 diffusion timesteps, `bert-small` architecture. Every 4th epoch NOS also samples 256 sequences and scores them
   with ProtGPT2 (the scores are not used for selection).

Input: **Training Data** (`csvFile`, a CSV, required) with one antibody per row, and the names of its heavy chain, light chain and label
columns (`heavySequenceColumn`, `lightSequenceColumn`, `labelColumn`; the label must be numeric, blank labels are left as they are).
Example header: `heavy,light,pKd`.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `learningRate` | float, 0 to 1 | 0.005 | AdamW learning rate (`model.optimizer.lr`; the upstream default is 5e-4) |
| `batchRatio` | int, min 1 | 5 | Update ratio: every `batchRatio`-th batch trains only the regression head (its loss is the regression MSE); every other batch trains only the generative (diffusion) loss. **`batchRatio=1` makes every batch a regression batch, so the generative model is never trained** (the run still completes and registers a checkpoint; the same happens in the built-in tool, whose form has no bound). **Small datasets:** the batch counter restarts every epoch and a batch holds 64 rows, so a training set of 64 rows or fewer (at most 81 antibodies that align, after the 80/20 split) has one batch per epoch, always batch 0, and trains only the regression head whatever the ratio; the generative model is trained only from 82 aligned antibodies up, and only with `batchRatio` 2 or more (the built-in tool passes no batch size either and behaves the same). The built-in form had no bound; 0 divides by zero there, so 1 is the minimum here |
| `modelType` (input) | choice `mlm` | `mlm` | The model variant. Only `mlm` is offered, as in the built-in form (the `gaussian` model and its `noiseScale` are hidden there and not vendored here) |

Epochs (100), batch size (64), timesteps (64) are fixed as in the built-in tool and are not settings.

## What it reports

* **Live**: every `train_*` value NOS logs through Lightning (`train/loss`, `train/nll`, `train/accuracy`, `train/regression_mse`,
  `train/regression_spearman` and the per-timestep-bucket `train/accuracy_<a-b>`, `train/regression_mse_<a-b>`), decimated under the UI's
  point cap, `train/lr` once per epoch; after every validation epoch the same set as `val/*`.
* **Objective: `val/loss`, lower is better** (what upstream's ModelCheckpoint selects on). **`val/loss` is the diffusion negative
  log-likelihood only**: NOS adds the regression head's MSE to the training loss but not to the logged losses, so neither this selection
  nor the built-in one looks at how well the label head fits. `val/regression_mse` and `val/regression_spearman` are reported next to it;
  the Spearman is a mean of per-batch values, not a dataset-level rank correlation. Two caveats, both identical in the built-in tool:
  upstream scales each split's labels with that split's own mean and standard deviation (`nos/seq_models/data.py:124`, unchanged from
  ngruver/NOS @ `569f1c85`) while the head learns the training scale, so `val/regression_mse` is not on the scale of
  `train/regression_mse` (the Spearman is rank-based and unaffected); and a label column with a single value in the training rows
  (always so for a two-antibody CSV) is scaled to all zeros: the run completes with finite losses (measured), the Spearman is
  undefined and not reported, and the label head learns nothing to steer designs with.
* **Checkpoints**: whenever `val/loss` improves, one directory holding the complete artifact (below). The platform registers the best.
* **Datasets**: the 80% train and 20% validation rows (`tm.log_dataset`). The validation rows are also the selection set; there is no
  separate test set.
* **Final**: the best epoch's metrics, also logged at the best checkpoint's step (`final/*`).

Artifact (one directory): `checkpoint.ckpt` (the model weights as a Lightning checkpoint without optimizer or loop state; inference reads
only its `state_dict`) and `tamarind_sidecar.json` (the model variant the sampler builds, hyperparameters).

## Serving the model

`predictor.py:NosPredictor`, same image. One (VH, VL) pair per call: inputs `heavyChain`, `lightChain` (sequences) and `regions` (text,
comma or space separated from `hcdr1, hcdr2, hcdr3, lcdr1, lcdr2, lcdr3`, default `hcdr1,hcdr2`). It runs NOS's whole guidance grid, which
is hard-coded in the built-in tool and ported as is: step size {1.0, 0.5, 0.1} x stability coefficient {10, 1, 0.1, 0.01, 0.001} x
guidance steps {5, 10} x layer {last, first} x return-best {true, false} = 120 configurations, plus an autoregressive variant of each
`return_best=false` one = **180 configurations of 10 samples, up to 1,800 rows per call** (measured on staging, T4 / g4dn.2xlarge, one
region `hcdr1`: 61 minutes and 1,800 rows; the built-in tool's resource notes say about 80). Output: `predictions.csv` with `vh_sample`, `vl_sample` first, then NOS's own columns
(`vh_seed`, `vl_seed`, `sample_num`, `vh_mask`, `vl_mask`, `sample_tag`, `model_tag`, `fixed_length`, the `guidance_*` settings,
`autoregressive_sample`).

Not seeded, as in the built-in tool: the same inputs give different rows each call. A chain that ANARCI cannot align fails every
configuration; the call then stops with a message naming that cause (the built-in tool's message was "No objects to concatenate").
ProtGPT2 is still loaded and run for every configuration, as in the built-in tool, though its scores do not reach the output.
`task` is `generate`, but the SDK cannot tag `vh_sample`/`vl_sample` as the designed chains, so the platform does not add the designs to
Molecules (the build warns `no_lead_column`).

Models trained by this tool only. The built-in NOS Infilling tool has no base-model mode either, so nothing is lost.

## Differences from the built-in Tamarind tool

Only changes the platform forces or that tracking needs:

* The offline `WandbLogger` is replaced by tm_track callbacks (`seq_models/trainer.py`: `logger=False`, `LearningRateMonitor` removed
  because it needs a logger and `train/lr` is forwarded instead). The sampling callback's `wandb.log` of histograms is unchanged
  and still goes to a disabled offline run.
* The best checkpoint is chosen by tm_track on `val/loss` (min), the criterion `select_nos_checkpoint.py` applied to upstream's
  `best_by_valid` directory; upstream's two top-5 `ModelCheckpoint` callbacks still run (their files stay in the scratch folder).
  The registered file is weights only.
* **A single GPU runs without a process group.** Upstream's `get_trainer` builds `DDPStrategy(find_unused_parameters=True)` on every GPU machine, even for
  `ngpu: 1` (the only value this tool uses; it is not a form field). On the platform that made Lightning initialise `torch.distributed` and the rendezvous never
  completed (c10d "The server socket ... has timed out, will retry" and "The hostname of the client socket cannot be retrieved", job hung for 30 minutes
  before being cancelled), so `seq_models/trainer.py` now sets the strategy only when `ngpu` is not 1. One device has nothing to synchronise, so training is the
  same computation; a Hydra override such as `ngpu=2` still gets DDP as before.
* `batchRatio` has a minimum of 1. The predictor's `regions` is a text input (the SDK has no multi-select), and its memory is 24Gi
  (the built-in inference asks for 16Gi, which custom tools cannot declare). Run time is capped at 24 h (the built-in tool has no limit;
  its form says 5 h, unmeasured).
* **Two input guards the built-in tool does not have**, both before training starts and both only for runs that would otherwise fail
  or train on garbage: fewer than 2 antibodies surviving the alignment (the 80/20 split would leave an empty training set), and a blank
  label on a row that survives the alignment (it stays NaN through the label scaling and turns the regression loss, and then every
  weight, into NaN). A blank label on a row ANARCI drops anyway is still accepted. Valid runs are unchanged.
* **The heavy, light and label columns are renamed together, to `heavy`, `light` and `label`.** The built-in tool renamed only the label column, so a header
  that is `label` (chosen as the heavy or light chain), or the `seq` / `full_seq` names the preparation adds, gave two columns of one name or overwrote a
  chosen column, and the trainer's fixed target `label` then read antibody sequences. The frame now holds exactly the three chosen columns under those names, then
  `seq` and `full_seq`. Choosing one header for two roles (for example the same column as heavy and light chain) is refused with a message; it never made a usable run.
* Weights come from the public hub, not a Tamarind bucket: `prajjwal1/bert-small` (config only) and `nferruz/ProtGPT2` at pinned revisions.
* The vendored NOS tree carries the deltas Tamarind's image has over upstream commit `569f1c85`: epochs 1000 to 100, batch size 128 to 64,
  `train_seq_model.py` offline wandb environment, DDP `find_unused_parameters=True`, `chothia` numbering via `imgt`, a traceback print in
  the sampler, and an empty-label return fix in `metrics.py` (the gaussian timesteps delta is not carried: that model is not vendored).
  Hydra's `config_path` is `../configs` (upstream's own value) in this repo's layout.

## Why decorators here

The designs are rows (sequences), so `@tm.predictor` with `outputs=` covers it and the `finetune` block is derived from the decorators.

## Upstream and licences

* Code: [ngruver/NOS](https://github.com/ngruver/NOS) @ `569f1c85`, **MIT** (`nos/LICENSE`), vendored in `nos/`; the input preparation and
  the inference driver are vendored from Tamarind's `tamarind-utils`.
* Weights: [prajjwal1/bert-small](https://huggingface.co/prajjwal1/bert-small) @ `0ec5f86f27c1a77d704439db5e01c307ea11b9d4` (MIT; config
  only), [nferruz/ProtGPT2](https://huggingface.co/nferruz/ProtGPT2) @ `ff981fc96771d6f6d3b6453f94772d3cb6c7b90b` (Apache-2.0; sha256-checked).
* The image's conda environment is built from the same lock files the built-in tool uses, which name the Anaconda `defaults` channel;
  the Dockerfile accepts its terms as the built-in image does.

## Develop locally (CPU, no Docker)

```bash
uv run --python 3.12 --with pytest --with pandas \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q
```

`tests/test_smoke.py` also needs the NOS stack (python 3.10, torch 2.7.1, pytorch-lightning 2.5.1.post0, transformers 4.52.4, hydra-core,
scikit-learn, scipy, biopython 1.79, wandb); it trains and samples with the real model and the stand-ins its docstring lists, then runs
`python dev/check_conformance.py <run dir> --objective val/loss:min --require-file tamarind_sidecar.json --require-file checkpoint.ckpt`.
`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
