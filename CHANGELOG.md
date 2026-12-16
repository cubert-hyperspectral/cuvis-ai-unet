# Changelog

## 0.7.0 - 2026-12-16

### Changed

- The `dev` extra floors `cuvis-ai[onnx]>=0.24.0` and the `notebooks` extra `cuvis-ai>=0.24.0`, the first release with the five built-ins named under Removed. The lock moves cuvis-ai 0.21.0 to 0.24.0, cuvis-ai-core 0.19.3 to 0.21.2 and cuvis-ai-schemas 0.14.4 to 0.15.1, and huggingface-hub 1.23.0 to 2.7.0 and transformers 5.17.0 to 5.27.1 (cuvis-ai 0.24.0 asks for huggingface-hub 1.33.0 or later), plus the packages they pull along.
- `examples/lentils/_engine.py`, both lentils notebooks and the diagnostics smokes (`smoke_tiled_inference.py`, `smoke_train_infer.py`, `lentils_unet_binary.yaml`, `lentils_unet_npz.yaml`) build cuvis-ai's built-in `DiceLoss`, `CrossEntropyLoss` and `SegMetrics`; the notebooks' Colab install asks for `cuvis-ai>=0.24.0`. `build_graph(with_metrics=True)` gives `SegMetrics` `num_classes` on a head of more than two classes, so an 8-class run reports the IoU of every class; a two-class head on category ids keeps `num_classes=None` and scores any object against the background. `build_graph` (and so `train.py --num-classes`) refuses fewer than two classes when it builds the graph: the built-in `CrossEntropyLoss` and `SegMetrics` refuse a single-logit head, where with unet's copies such a run stopped at the first batch that held an object (`IndexError: Target 1 is out of bounds` from the cross-entropy). The two adaclip diagnostics configs keep unet's class paths: they reproduce the July numbers, need cuvis-ai 0.20.x and now also cuvis-ai-unet 0.6.0, as their README says.
- `plugins.yaml` lists `DynUNet` only and is regenerated with cuvis-ai-core's `emit_metadata`, which adds `DynUNet`'s `hparams:` block and the `onnx` tag it has carried since 0.5.0. cuvis-ai-schemas reads `hparams:` from 0.15.0 on and 0.14.x refuses the manifest, so the base dependencies floor `cuvis-ai-schemas>=0.15.0` and `cuvis-ai-core>=0.21.0`, up from 0.8.0 and 0.19.2 (core runs on schemas 0.15 from 0.20.6 on; 0.21.0 is the core cuvis-ai 0.24.0 asks for).
- The README, the examples' comments and CLI help, the notebooks and `pyproject.toml` write the product name CUVIS.SDK in capitals, where they had `Cuvis SDK`, `cuvis SDK` or `Cuvis C++ SDK`.

### Removed

- The five segmentation plugin copies and their helpers: `DiceLoss`, `CrossEntropyLoss` and `OHEMCrossEntropyLoss` (`cuvis_ai_unet.node.losses`), `SegMetrics` (`cuvis_ai_unet.node.seg_metrics`), `SegmentationAnomalyScore` (`cuvis_ai_unet.node.scoring`) and `cuvis_ai_unet.functional`. cuvis-ai 0.24.0 ships them as built-ins with the same hparams and ports: `cuvis_ai.node.losses.DiceLoss`, `cuvis_ai.node.losses.CrossEntropyLoss`, `cuvis_ai.node.losses.OHEMCrossEntropyLoss`, `cuvis_ai.node.segmentation_metrics.SegMetrics` and `cuvis_ai.node.conversion.SegmentationAnomalyScore`. A pipeline saved with 0.6.0 or earlier that names one of them loads after `migrate-plugin-nodes <pipeline>.yaml --out-dir <dir>` (cuvis-ai 0.24.0), which rewrites the class paths, adds `cuvis_ai_builtin` to `plugins:` and keeps the hparams; DynUNet's weights load as before. On the inputs the lentils runs use, the numbers stay the same, with these differences; `migrate-plugin-nodes` prints a note for each node they concern:
  - `SegmentationAnomalyScore` clamps its score to 1, where the unet node's float32 score could land just above 1. At a `top_frac` other than the default 0.001 the frame score can average one pixel fewer (5 pixels at `top_frac` 0.8: the built-in averages the top 4, the unet node averaged 5), so frame thresholds set at such a fraction need a recheck.
  - `DiceLoss` on more than two classes raises on an id outside 0 to K-1, where the unet node clamped it into range. On one logit every id other than 0 and `ignore_index` is the object, where the unet node took id 1 only. On one or two logits `ignore_index=1` makes every object id void, where the unet node voided id 1 only. Its `ignore_index` defaults to -100, where the unet node defaulted to None; on a mask without -100 the loss is the same. On one or two logits a negative id other than `ignore_index` raises, where the unet node counted it as background.
  - `CrossEntropyLoss`, `OHEMCrossEntropyLoss` and `SegMetrics` refuse a single-logit head (`[B, H, W, 1]`). There the unet losses raised `IndexError` on the first batch that held an object, and the unet `SegMetrics` scored every pixel as background (`fg_iou` and `fg_dice` of 0).
- `torchmetrics` as a dependency: only `SegMetrics` used it, and pytorch-lightning still installs it.

### Fixed

- `examples/lentils/_engine.evaluate` (behind `evaluate.py`), `examples/diagnostics/eval_ckpt.py` and the `fg_stats` of `examples/diagnostics/diag_2d128.py` score a frame by the summed probability of every object class, clamped to 1 as the built-in `SegmentationAnomalyScore` does, where they took class 1 alone. On a head of more than two classes a frame whose only object was of another class scored as clean, so `image_auroc_maxprob` read low. A two-class head gives the same numbers as before.
- `DynUNet` returns float32 logits under mixed precision. Under the trainer's `16-mixed` or `bf16-mixed` autocast the direct (untiled) path returned the network's half-precision logits, and the pipeline's runtime check against the float32 `logits` port stopped training at the first batch. Both paths now cast the logits to float32; the tiled path already returned float32 from cuvis-ai-core's `sliding_window_inference`. The lentils runs train in `32-true` and were not affected.
- `DynUNet`'s tiled path (val, test and inference on frames larger than `tile_size`) passes `amp=torch.is_autocast_enabled(...)` to cuvis-ai-core's `sliding_window_inference` instead of its default `amp=True`. Before, CUDA tiles ran in float16 also when the trainer ran `32-true`; now they follow the trainer's precision. On the CPU nothing changes: core runs the tiles in float32 there either way. Val and test numbers of earlier CUDA runs with tiling came from float16 tiles.
- Passes outside an autocast now run `DynUNet`'s CUDA tiles in float32 instead of float16: inference over gRPC (cuvis-ai-core's inference service opens no autocast) and the example scripts that call the pipeline directly (`examples/lentils/evaluate.py`, `examples/lentils/profile_pipeline.py`, `examples/diagnostics/smoke_two_phase.py`). Float32 tiles take about twice the activation memory of float16 tiles and run slower; the tile timings in the README predate this change. A `slow` test checks the tile dtype on a CUDA device.
- `DynUNet`'s export adapter casts the logits to float32 as `forward` does, so the two return the same dtype also inside an autocast. An export still has to run outside an autocast: cuvis-ai-core traces the network in the autocast's precision, and ONNX Runtime refused the resulting bfloat16 `Conv` on the CPU. The float32 graph is unchanged; the exporter drops the cast there.
- The torch floor is `torch>=2.4`, the first release whose `torch.is_autocast_enabled` takes a device type. Installs were not affected: cuvis-ai-core 0.19.2 and later require torch 2.11.

## 0.6.0 - 2026-12-07

### Added

- `SegMetrics` takes `num_classes` and `class_names`; both default to `None`, which keeps the earlier metrics. With `num_classes` set it reports the IoU of every object class on the object frames (frames whose target holds a class >= 1) as `iou_<name>`, or `iou_class_<k>` without names, and their mean as `miou_objects`; a class whose union over the pass is empty reads NaN and stays out of the mean. `confusion_matrix()` returns the pixel counts of the pass; they are kept apart from the logged objects, so they survive the reset Lightning does after `GradientTrainer.validate` or `test`. With or without `num_classes`, every pass also reports `false_alarm_frame_rate`, the share of clean frames with at least one pixel predicted as foreground, and `false_alarm_pixel_rate`, the share of clean-frame pixels predicted as foreground. These two rates and `pixel_acc` count frames and pixels in int64 (torchmetrics `BinaryStatScores` and `BinaryAccuracy`), so the counts stay exact and no metric state is float64, which Apple MPS lacks; nothing has run on MPS yet. With `num_classes` set, torchmetrics counts the class-wise pixels on MPS, as in deterministic mode, with a comparison table of pixels times K * K entries instead of `torch.bincount`, which takes gigabytes on megapixel frames. The new metrics are torchmetrics objects named in `POOLED_METRIC_NAMES`, so `GradientTrainer` and `evaluate_split` log their value pooled over the pass, not a mean of batch values. A batch without pixels adds nothing and reports no values. torchmetrics becomes a declared dependency (`torchmetrics>=1.8.0`, the first release whose segmentation `DiceScore` takes `aggregation_level`); the lock keeps 1.9.0 and only gains the dependency edge.
- `train.py --crops-per-frame N` / `build_graph(crops_per_frame=N)`: N foreground-biased crops from every frame through cuvis-ai-augment's `RandomForegroundBiasedCrop(samples_per_input=N)` (v0.5.0). The loader ships each frame once and the crops multiply inside the graph, after the normalizer, where `--samples-per-frame N` reads the whole frame once per crop. A step sees `--batch` x N crops. The lentils examples use it: `train.py`'s champion recipe is `--batch 2 --crops-per-frame 4` (was `--batch 8 --samples-per-frame 4`) and `01_train` takes `CROPS_PER_FRAME = 8` with `BATCH = 2` frames per step (was `SAMPLES_PER_FRAME = 8`, `BATCH = 4`). Over 20 epochs on an RTX 4090 (`--normalizer persample`, test split of `splits/adaclip.json`) the read-once recipe reached foreground IoU 0.810 in 11716 s from cu3s, the old one 0.814 in 18250 s from NPZ; from cu3s the old recipe re-read every frame once per crop and was about twice as slow as NPZ.

### Changed

- `SegMetrics` logs `fg_iou`, `fg_dice` and `pixel_acc` pooled over the pass, like its other metrics. Before, the trainer logged them per batch: a batch without object frames counted `fg_iou` and `fg_dice` as 0 and Lightning averaged the batch values, so the logged values read low and moved with the batch size (on the lentils val split, batch 4, about 0.46 for every model). A batch without object frames now reports no `fg_iou` or `fg_dice`. The pooled values go to the trainer's logger; the `metrics` port still carries each batch's values, so the TensorBoard monitor that `examples/lentils/train.py --tensorboard` wires to the port still plots batch values. Both are torchmetrics objects fed the object frames only: `fg_dice` a segmentation `DiceScore`, `fg_iou` a `MeanIoU` or a `BinaryJaccardIndex`. New hparam `aggregation_level`, named and valued as `DiceScore`'s, picks how the object frames pool: `"samplewise"` (default) averages the per-frame IoU and Dice, the rule `compute()` and `examples/lentils/evaluate.py` already used; `"global"` sums the foreground pixels of all object frames first, the rule of `iou_<name>`. `MeanIoU` has no global mode, hence `BinaryJaccardIndex` there. Curves logged before this change are not comparable with new ones. A pipeline yaml without `aggregation_level` loads with `"samplewise"`. `compute()` now reads NaN for every name after `GradientTrainer.validate` or `test`, where 0.5.0 returned the values of the last pass: Lightning resets the logged objects at the end of the epoch. Take the values the trainer logs or returns, or read `compute()` after a `Predictor` or `evaluate_split` pass; `confusion_matrix()` keeps its counts. After `GradientTrainer.fit` nothing changes for a data module with a val or a test split: cuvis-ai-core evaluates those splits once more when the fit is done, so `compute()` and `confusion_matrix()` hold that last pass (the test split when there is one), as in 0.5.0. After a fit without either split `compute()` reads NaN.
- `SegMetrics` runs in one process only, also in a pipeline that sets none of the new hparams: when an initialised `torch.distributed` process group has more than one process, `forward` raises `RuntimeError`. 0.5.0 had no such check, so a fit on several devices with `SegMetrics` in its graph now stops at its first validation batch. Train on one device, or take the node out of the graph for the fit and evaluate on one device afterwards. Which pooled metrics are logged and computed is decided on each process, by the node's `pooled_metrics()` (it lists an object once it holds data on that process) and by cuvis-ai-core's `evaluate_split`, so the processes could wait for each other forever; the error can go once both decide across processes.
- The lentils examples (`examples/lentils/`, `examples/diagnostics/`) and the segmentation notebooks read the cu3s recordings directly with cuvis-ai-dataloader's `MultiCu3sDataModule` (`cu3s_multi`) instead of per-frame NPZ. They take the `universe.csv` and `splits/adaclip.json` the HF dataset ships; that split is the legacy segmentation split frame for frame (808 train / 148 val / 180 test). The conversion step and its NPZ copy (about 165 GB for the 1136 frames) are gone.
- `CrossEntropyLoss` and `OHEMCrossEntropyLoss` on two-class logits fold target ids above 1 into 1, keeping `ignore_index` pixels (new `functional.fold_targets`); with more classes the targets pass through unchanged, so an out-of-range id still raises. The cu3s data modules deliver the COCO category ids (0 to 7 on lentils) as the mask, so a two-class net trains on them as background vs any object, the same target the binary NPZ masks gave; binary masks are unaffected. A void label such as 255 must be passed as `ignore_index`: otherwise it folds into 1 and trains as foreground, where it used to raise an index error.
- `examples/lentils/train.py`: `--num-workers` defaults to 0 (the cuvis SDK reads in the training process), with new `--max-open-sessions` (default 3) and `--read-ahead` (default 1), which fit an 8 GB GPU (a laptop), and `--cuda-cubes`; every loader keeps its own open recordings, and 15 open per loader ran a 24 GB GPU out of memory within two epochs. `evaluate.py` and `profile_pipeline.py` read the frames through the split's cu3s dataset.
- `examples/lentils/`: `train.py`, `evaluate.py` and `profile_pipeline.py` take `--sdk-cuda/--no-sdk-cuda` (the Cuvis SDK processes the cubes on the GPU or the CPU), and `_engine.make_datamodule` / `split_dataset` / `evaluate` / `profile` pass it through. The segmentation notebooks have an `SDK_ON_GPU` variable, and `01_train` and `train.py` name a setting for an 8 GB laptop GPU (batch 2, features 16 to 256, 128 px crops): every frame of a batch reaches the GPU whole, 264 MB, before it is cropped.
- `examples/diagnostics/`: the scripts read frames through the lentils engine's cu3s data module (`--universe-csv` / `--splits-json` replace `--csv`, `--splits-csv` and `--npz-dir`; 0 workers), `smoke_npz_gradienttrainer.py` is now `smoke_cu3s_gradienttrainer.py`, and the five scripts that still built `GradientTrainer(trainer_config=..., optimizer_config=...)` with the removed `TrainerConfig` (cuvis-ai-schemas 0.8.0, cuvis-ai-core 0.11.0) take a `TrainingConfig`, so they import again. The smokes draw their frames from the train split of `splits/adaclip.json`.
- The `notebooks` extra floors `cuvis-ai-dataloader[cu3s,coco]>=0.9.1` (lock 0.5.0 to 0.9.1) and `examples/lentils/cuvis_ai_dataloader.yaml` moves from v0.5.0 to v0.9.1. 0.8.2 is the first release whose `cu3s_multi` keeps a bounded set of recordings open; from 0.9.0 the reader reads a recording's frame rate only when asked, so the Cuvis SDK no longer logs `SessionFile seems to not have fps in header` for every recording it opens (with 0.8.2 the notebook's 20-epoch training printed 12,547 of those error pairs). With the dataloader the lock moves the `cuvis` binding from 3.5.3.1 to 3.6.1.1 (`cuvis-il` from 3.5.0 to 3.6.1.2). The binding has to match the installed Cuvis SDK, so a machine on another SDK version pins `cuvis` to match.
- The lentils examples and notebooks normalize with cuvis-ai's `Standardize`; the `notebooks` extra floors `cuvis-ai>=0.21.0` (lock 0.20.2 to 0.21.0), which removed `ZScoreNormalizer` and ships its running-statistics mode as `Standardize(stats="fit")`. `train.py --normalizer zscore`, the default, fits one mean and std on the first `--max-init-frames` train frames (`axis="global"`, the champion's z-score), `zscore-perband` fits them per band (`axis="channel"`) and `persample` standardizes every frame by itself (`axis="spatial"` with `ddof=0`, `eps=1e-6`, `eps_mode="add"`, the former per-sample normalizer bit for bit); `zscore` no longer stops with an error. `01_train` fits the global z-score as the July champion did; on cuvis-ai 0.20 its `use_running_stats` keyword was ignored and it standardized every frame by itself. `02_inference` calls the normalizer through its `cube` port, and `_engine.evaluate` calls `Standardize` through `cube` and the `ZScoreNormalizer` of a legacy `evaluate.py --config ... --raw-ckpt` checkpoint through `data`. The diagnostics keep `ZScoreNormalizer` for the July checkpoints and need cuvis-ai 0.20.x; their README says so.
- The `notebooks` extra floors `cuvis-ai-core>=0.19.3` (the lock already holds 0.19.3): its post-fit steps reuse the readers the fit already holds instead of reopening every val recording next to the open ones, which with the Cuvis SDK on the GPU ran an 8 GB card out of memory.
- The lentils examples and notebooks pin cuvis-ai-augment v0.5.0 (was v0.3.2; `examples/lentils/augment.yaml`, the notebooks' Colab install, the `notebooks` extra note). v0.3.2 passes `execution_stages=` to the node constructor, which the cuvis-ai-core these examples now need (0.19.3 or later) rejects since 0.15.0. v0.4.0 and later ship `RandomForegroundBiasedCrop` itself, so the vendored copy in `cuvis_ai_unet.transforms` stands down (its registration is guarded); with `probabilistic=True`, which the examples and notebooks use, the two crops are the same code. v0.5.0 adds its `samples_per_input` for the read-once crops. The CI test job installs v0.5.0 from git, pinned to the tag's commit (`uv pip install --no-deps`), so `tests/test_transforms.py` runs there instead of skipping.

### Removed

- `examples/lentils/gen_splits.py` and `examples/lentils/lentils_adaclip.splits.json`: they turned the legacy npz split CSV into a universe and splits pair; the HF `splits/adaclip.json` holds the same split.
- `train.py --dataset-crop` and `_engine.build_graph(dataset_crop=...)`, an `npz_multi` crop that no dataloader release shipped.

## 0.5.0 - 2026-11-05

### Added

- `DynUNet.export_module()`: an ONNX export adapter for configurations without tiling, running the direct inference path (BHWC to NCHW, grid padding, the backbone, cropping, back to BHWC) with tensor ops only. A tiled configuration (`tile_size` set) raises `NotImplementedError` naming the hparam to change, since sliding-window inference branches on the input size and cannot be exported as a static graph. Tagged `NodeTag.ONNX`. Floors `cuvis-ai-core>=0.19.2`; the dev extra adds `cuvis-ai-core[onnx]` and `cuvis-ai[onnx]` for the parity tests and the deploy-folder round trip (`torch`/`torchvision` unchanged).

## 0.4.0 - 2026-11-04

### Changed

- `DynUNet` pads, tiles and blends with cuvis-ai-core's `utils.tiling` (core 0.18.5), which carries this plugin's former tiling helpers with the same behavior and shares them with the cuvis-ai nodes. Outputs are unchanged. The examples import from core. Floors `cuvis-ai-core>=0.18.5`; the lock moves cuvis-ai-core 0.14.1 to 0.18.5 and cuvis-ai-schemas 0.10.0 to 0.14.1, plus the packages they pull along.

### Removed

- `cuvis_ai_unet.tiling`. Import the helpers from `cuvis_ai_core.utils.tiling`.

## 0.3.0 - 2026-09-04

### Changed

- The segmentation losses, `SegmentationAnomalyScore` and `SegMetrics` declare their execution stages on the class (`EXECUTION_STAGES`, cuvis-ai-core 0.14.1) instead of passing `execution_stages=` to the constructor. The `execution_stages` parameter of `SegMetrics` is removed (`**kwargs` stays, so a yaml `execution_stages: null` still loads); `consume_base_kwargs` is no longer used. The profiling examples no longer assign `node.execution_stages` (read-only since core 0.14.1). Floors `cuvis-ai-core>=0.14.1`.

## 0.2.2 - 2026-08-31

### Changed
- Scoped the torch / torchvision cu128 index pin to a `cuda` dependency group (installed by
  default in this checkout), matching cuvis-ai 0.13.4 and the dataloader v0.6.2 / augment v0.4.2 /
  inspecscrap v0.2.4 / wafer-thickness v0.3.1 sweep. This corrects the 0.2.1 documentation: uv DOES
  read a git dependency's `[tool.uv.sources]`, so the previous unscoped pin reached every composed
  child environment that pulls this repo from git and collided with the host-mirrored torch index
  on non-cu128 hosts (Jetson Thor cu130, CPU-only). Consumers never install a dependency's groups,
  so the scoped pin binds nothing outside this checkout. The committed lock is now resolved with
  the group source (torch 2.11.0+cu128, the cu128 index ceiling); CI `--locked` runs drop
  `--no-sources` accordingly. On an aarch64 checkout, sync without the pin:
  `uv sync --no-default-groups`. Base dependencies audited for aarch64 wheel coverage
  (`uv pip compile --python-platform aarch64-manylinux_2_39 --only-binary :all:`): clean.

## 0.2.1 - 2026-08-20

### Changed
- Documented the torch cu128 index tables as local-development-only: installs of this package as
  a git or registry dependency never read them, the committed lock is resolved without these
  sources, and composed child environments mirror the host's torch build
  (cuvis-ai-core >= 0.12.1). Corrected the torchvision dependency comment that claimed the cu128
  override binds for dependency installs.

## [0.2.0] - 2026-08-14

### Added
- Added `DynUNet` node — a pure-PyTorch reimplementation of MONAI DynUNet's dynamic topology
  (per-stage kernel/stride lists, basic or residual double-conv blocks, InstanceNorm + LeakyReLU)
  with three spectral-axis modes: `2d` (bands as channels), `2p5d` (factorised (2+1)D, not in
  MONAI), and `3d` (full volumetric). No MONAI dependency.
- Added sliding-window tiled inference with Gaussian-blended overlaps (nnU-Net v2 recipe),
  fp16 autocast, and `tile_batch` — stacking multiple tiles into one backbone forward for up to
  ~16x faster 2D inference at identical output.
- Added `DiceLoss` and `CrossEntropyLoss` segmentation loss nodes (binary and multiclass, BHWC
  logits). These are planned to migrate into cuvis-ai's builtin loss library; the plugin copies
  will be removed in a later minor release once that lands.
- Added `OHEMCrossEntropyLoss` segmentation loss node: cross-entropy with online hard-example
  mining on the background — keeps all foreground pixels plus the hardest `clamp(ratio * n_fg,
  min_kept, n_bg)` background pixels, so the strong easy-background majority cannot average away
  the signal on hard normal pixels. Same migration path as `DiceLoss`/`CrossEntropyLoss`: it will
  move into cuvis-ai's builtin loss library alongside them once that lands (see cuvis-ai#58).
- Added `SegmentationAnomalyScore` node (`cuvis_ai_unet.node.scoring`): adapts per-pixel
  segmentation logits into anomaly-detection inputs — a foreground-probability map, a per-image
  score (mean of the top-`top_frac` score pixels, default 0.1 %), and, when an integer `targets`
  mask is connected, a boolean foreground mask for a paired AUROC node. The per-image reduction
  uses the integer-floor quantile convention `k = int((1 - top_frac) * N)`, mean of `flat[k:]`,
  identical to `cuvis_ai_rfdetr.functional.top_frac_mean`, so a segmentation and a detection head
  scored side by side use the same image-score rule. `targets` is optional so the node also serves
  inference-time thresholding; default stages are VAL/TEST/INFERENCE.
- Added `RandomForegroundBiasedCrop` transform (vendored from a pending cuvis-ai-augment change;
  removed here once it ships upstream).
- Added the lentils segmentation example suite: shared engine plus `train.py` / `evaluate.py` /
  `profile.py` CLIs (code-built pipeline, two-phase training, artifact save/restore, fg-IoU /
  fg-Dice / image-AUROC evaluation, per-node profiling) and `gen_splits.py` split generation.
- Added `SegMetrics` metric node (foreground IoU / Dice / pixel accuracy over per-pixel class
  logits, VAL/TEST stages, `compute()` aggregation over an eval pass), registered in the plugin
  manifest alongside the DynUNet and loss nodes.
- Added training conveniences to the lentils example engine: `--save-best-val` (best-`val_loss`
  checkpointing, the saved artifact is the best epoch, robust to late divergence), `--tensorboard`
  (wires SegMetrics + the cuvis-ai TensorBoard monitor into the graph), `--grad-clip`, vertical
  flips, and a guarded `--dataset-crop` for dataloaders with npz_multi crop support.
- Added executed tutorial notebooks (`notebooks/lentils_segmentation/01_train.ipynb` /
  `02_inference.ipynb`): inline data provisioning from HuggingFace, two-phase training, full
  test-split evaluation with prediction overlays.
- Added a pipeline save -> load -> forward round-trip integration test
  (`tests/test_pipeline_roundtrip.py`) that rebuilds the pipeline from its config through a fresh
  `NodeRegistry` and asserts the restored output matches.
- Added unit + integration tests (network blocks, functional losses, tiling equivalence, node
  contracts, manifest loading) and CI (lint, typecheck, security scans, coverage, build).

### Changed
- Migrated the lentils examples and notebooks to the cuvis-ai-dataloader 0.5.0 data-spec:
  `universe.csv` (`source, index, materialized_path`) + committable `splits.json` selectors
  replace the legacy `(split, npz_path, image_id)` CSV; `gen_splits.py` now converts a legacy CSV
  into both artifacts, and patches-per-frame multiplicity moved to the datamodule's
  `samples_per_frame`.
- Raised dependency floors to the released compatible pair `cuvis-ai-core>=0.11.0` /
  `cuvis-ai-schemas>=0.8.0`; the notebooks extra now floors
  `cuvis-ai-dataloader[cu3s,coco]>=0.5.0` and includes `cuvis-ai` (builtin nodes the tutorials
  wire).

<!--
Conventions (Keep-a-Changelog flavour used across the cuvis-ai plugin family):

  - The Unreleased heading is always bracketed: `## [Unreleased]`.
  - Released versions use plain `## X.Y.Z - YYYY-MM-DD` (no brackets, ISO date).
    The release workflow greps for this heading to extract release notes;
    `## X.Y.Z` (no date) and `## [X.Y.Z]` (bracketed) will both fail the extraction.
  - Terse past-tense bullets: "Added X.", "Fixed Y." Not "Add X.", not "Adding X.".
  - No "All notable changes to this project..." preamble. The heading shape and
    Keep-a-Changelog convention are self-explanatory.
  - No bold severity prefixes (`**Fix (critical):**`). Severity is communicated
    through the wording of the bullet.
  - Section order within a version: Added, Changed, Fixed, Removed.
    Omit sections that have no bullets before tagging.
-->
