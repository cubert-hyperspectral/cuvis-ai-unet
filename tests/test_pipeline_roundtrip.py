"""Integration: a DynUNet pipeline survives save_to_file -> load_pipeline -> forward.

The manifest-loading smoke (test_plugin_manifest_loading) proves DynUNet resolves from the
manifest; this proves the stronger reload contract the plugin skill calls out: a built pipeline
serializes, rebuilds from its config through a fresh NodeRegistry, restores its weights, and
reproduces its output to within a 1e-6 tolerance. It uses DynUNet and cuvis-ai's built-in
segmentation nodes, so it needs neither the augment plugin nor the running-stats normalizer, and
runs CPU-only.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"


@pytest.mark.integration
def test_pipeline_save_load_forward_roundtrip(tmp_path) -> None:
    import torch
    from cuvis_ai.node.losses import CrossEntropyLoss, DiceLoss
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
    from cuvis_ai_schemas.enums import ExecutionStage

    from cuvis_ai_unet.node.dynunet import DynUNet

    in_channels, num_classes = 4, 2
    net = DynUNet(
        name="DynUNet",
        mode="2d",
        in_channels=in_channels,
        num_classes=num_classes,
        features=(8, 16),
        tile_size=None,  # small synthetic frame -> direct (untiled) forward
    )
    dice = DiceLoss(name="DiceLoss")
    ce = CrossEntropyLoss(name="CrossEntropyLoss")

    pipe = CuvisPipeline("roundtrip")
    # DynUNet feeds both losses; the losses are TRAIN/VAL/TEST-gated, so at INFERENCE
    # only DynUNet executes, taking its cube from the injected batch.
    pipe.connect(
        (net.outputs.logits, dice.inputs.logits),
        (net.outputs.logits, ce.inputs.logits),
    )

    cube = torch.randn(1, 32, 40, in_channels)  # [B, H, W, C]
    batch = {"data": cube}
    before = pipe.forward(batch=batch, stage=ExecutionStage.INFERENCE)[("DynUNet", "logits")]
    assert before.shape == (1, 32, 40, num_classes)

    # Serialize, then rebuild from the config through a *fresh* registry + restore weights.
    pipe.save_to_file(str(tmp_path / "p.yaml"), save_weights=True)
    restored = _load(tmp_path / "p.yaml", tmp_path / "p.pt")
    after = restored.forward(batch=batch, stage=ExecutionStage.INFERENCE)[("DynUNet", "logits")]

    assert after.shape == before.shape
    assert torch.allclose(before, after, atol=1e-6)  # reload reproduces the output


# The segmentation losses, the metric and the anomaly score are cuvis-ai built-ins; a pipeline
# saved with cuvis-ai-unet 0.6.0 names its plugin copies by these unet paths until
# migrate-plugin-nodes rewrites it.
NAMES = ["bg", "a", "b", "c", "d"]
BUILTIN_PATHS = {
    "DiceLoss": "cuvis_ai.node.losses.DiceLoss",
    "CrossEntropyLoss": "cuvis_ai.node.losses.CrossEntropyLoss",
    "OHEM": "cuvis_ai.node.losses.OHEMCrossEntropyLoss",
    "SegMetrics": "cuvis_ai.node.segmentation_metrics.SegMetrics",
    "Score": "cuvis_ai.node.conversion.SegmentationAnomalyScore",
}
UNET_060_PATHS = {
    "DiceLoss": "cuvis_ai_unet.node.losses.DiceLoss",
    "CrossEntropyLoss": "cuvis_ai_unet.node.losses.CrossEntropyLoss",
    "OHEM": "cuvis_ai_unet.node.losses.OHEMCrossEntropyLoss",
    "SegMetrics": "cuvis_ai_unet.node.seg_metrics.SegMetrics",
    "Score": "cuvis_ai_unet.node.scoring.SegmentationAnomalyScore",
}
HPARAMS = {
    "DiceLoss": {"weight": 0.7, "ignore_index": 255, "include_background": False, "eps": 1e-5},
    "CrossEntropyLoss": {
        "weight": 0.3,
        "class_weights": [0.5, 1.0, 1.0, 2.0, 1.0],
        "ignore_index": 255,
    },
    "OHEM": {"weight": 0.5, "ratio": 2.0, "min_kept": 16, "ignore_index": 255},
    "SegMetrics": {"num_classes": 5, "class_names": NAMES, "aggregation_level": "global"},
    "Score": {"top_frac": 0.01},
}


def _segmentation_pipeline():
    """DynUNet with the five built-in segmentation nodes on its logits (five classes)."""
    from cuvis_ai.node.conversion import SegmentationAnomalyScore
    from cuvis_ai.node.losses import CrossEntropyLoss, DiceLoss, OHEMCrossEntropyLoss
    from cuvis_ai.node.segmentation_metrics import SegMetrics
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

    from cuvis_ai_unet.node.dynunet import DynUNet

    net = DynUNet(
        name="DynUNet", mode="2d", in_channels=4, num_classes=5, features=(8, 16), tile_size=None
    )
    dice = DiceLoss(name="DiceLoss", **HPARAMS["DiceLoss"])
    ce = CrossEntropyLoss(name="CrossEntropyLoss", **HPARAMS["CrossEntropyLoss"])
    ohem = OHEMCrossEntropyLoss(name="OHEM", **HPARAMS["OHEM"])
    seg = SegMetrics(name="SegMetrics", **HPARAMS["SegMetrics"])
    score = SegmentationAnomalyScore(name="Score", **HPARAMS["Score"])
    pipe = CuvisPipeline("segmentation")
    pipe.connect(
        (net.outputs.logits, dice.inputs.logits),
        (net.outputs.logits, ce.inputs.logits),
        (net.outputs.logits, ohem.inputs.logits),
        (net.outputs.logits, seg.inputs.logits),
        (net.outputs.logits, score.inputs.logits),
    )
    return pipe


def _batch() -> dict:
    """Two frames: one with objects of every class, one clean (for the false-alarm rates)."""
    import torch

    g = torch.Generator().manual_seed(0)
    targets = torch.zeros(2, 16, 16, dtype=torch.int32)
    for cls in range(1, 5):
        targets[0, 2 * cls : 2 * cls + 2, 2:6] = cls
    return {"data": torch.randn(2, 16, 16, 4, generator=g), "targets": targets}


def _builtin_manifest() -> Path:
    """cuvis-ai's manifest of its built-in nodes, packaged with cuvis-ai."""
    import importlib.resources

    return Path(
        str(importlib.resources.files("cuvis_ai") / "configs/plugins/cuvis_ai_builtin.yaml")
    )


def _load(config_path: Path, weights_path: Path):
    """Load through the built-in and the unet manifests, as a pipeline listing both loads."""
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
    from cuvis_ai_core.utils.node_registry import NodeRegistry

    registry = NodeRegistry()
    registry.register_plugin(str(_builtin_manifest()))
    registry.register_plugin(str(MANIFEST))
    return CuvisPipeline.load_pipeline(
        str(config_path), weights_path=str(weights_path), node_registry=registry
    )


def _assert_builtins_with_their_hparams(pipe) -> None:
    nodes = {node.name: node for node in pipe.nodes()}
    for name, path in BUILTIN_PATHS.items():
        node = nodes[name]
        assert f"{type(node).__module__}.{type(node).__qualname__}" == path
        assert {key: getattr(node, key) for key in HPARAMS[name]} == HPARAMS[name], name


def _assert_runs_at_every_stage(pipe, batch: dict) -> None:
    """Losses train, SegMetrics reports at VAL and TEST only, the score maps lie in [0, 1]."""
    import torch
    from cuvis_ai_schemas.enums import ExecutionStage

    train = pipe.forward(batch=batch, stage=ExecutionStage.TRAIN)
    for loss in ("DiceLoss", "CrossEntropyLoss", "OHEM"):
        assert torch.isfinite(train[(loss, "loss")]), loss
    assert ("SegMetrics", "metrics") not in train
    for stage in (ExecutionStage.VAL, ExecutionStage.TEST):
        out = pipe.forward(batch=batch, stage=stage)
        names = {m.name for m in out[("SegMetrics", "metrics")]}
        assert {"fg_iou", "fg_dice", "pixel_acc", "iou_a", "iou_d"} <= names, stage
        scores = out[("Score", "scores")]
        assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0, stage
        assert torch.equal(out[("Score", "targets_bool")], (batch["targets"] >= 1).unsqueeze(-1))


@pytest.mark.integration
def test_builtin_segmentation_nodes_reload_with_their_hparams(tmp_path) -> None:
    """A DynUNet pipeline with the built-ins saves, reloads through the manifest and runs."""
    pipe = _segmentation_pipeline()
    pipe.save_to_file(str(tmp_path / "p.yaml"), save_weights=True)

    restored = _load(tmp_path / "p.yaml", tmp_path / "p.pt")

    _assert_builtins_with_their_hparams(restored)
    _assert_runs_at_every_stage(restored, _batch())


@pytest.mark.integration
def test_pipeline_saved_with_the_unet_copies_loads_after_migrate_plugin_nodes(tmp_path) -> None:
    """A unet 0.6.0 pipeline, rewritten by migrate-plugin-nodes, resolves, loads and runs."""
    import shutil

    import torch
    from cuvis_ai_core.utils.plugin_resolver import resolve_pipeline_plugins
    from cuvis_ai_schemas.enums import ExecutionStage
    from cuvis_ai_schemas.pipeline.config import PipelineConfig
    from scripts.migrate_plugin_nodes import migrate_file

    pipe = _segmentation_pipeline()
    pipe.save_to_file(str(tmp_path / "p.yaml"), save_weights=True)
    doc = yaml.safe_load((tmp_path / "p.yaml").read_text(encoding="utf-8"))
    for node in doc["nodes"]:  # the document as cuvis-ai-unet 0.6.0 wrote it
        node["class_name"] = UNET_060_PATHS.get(node["name"], node["class_name"])
    doc["plugins"] = ["unet"]
    saved_060 = tmp_path / "saved_060"
    saved_060.mkdir()
    (saved_060 / "p.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    shutil.copy(tmp_path / "p.pt", saved_060 / "p.pt")

    # The plugins directory the migrated pipeline loads from; this manifest lists DynUNet only.
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()
    shutil.copy(MANIFEST, plugins_dir / "unet.yaml")
    shutil.copy(_builtin_manifest(), plugins_dir / "cuvis_ai_builtin.yaml")

    # What `migrate-plugin-nodes saved_060/p.yaml --out-dir migrated` runs: the yaml and its .pt.
    report = migrate_file(saved_060 / "p.yaml", tmp_path / "migrated", plugins_dir)

    assert set(report.renamed) == set(BUILTIN_PATHS)
    migrated = yaml.safe_load((tmp_path / "migrated" / "p.yaml").read_text(encoding="utf-8"))
    assert migrated["plugins"] == ["cuvis_ai_builtin", "unet"]
    by_name = {node["name"]: node for node in migrated["nodes"]}
    for name, path in BUILTIN_PATHS.items():
        assert by_name[name]["class_name"] == path
        assert by_name[name]["hparams"] == HPARAMS[name], name
    resolved = resolve_pipeline_plugins(PipelineConfig.from_dict(migrated), [plugins_dir])
    assert set(resolved) == {"cuvis_ai_builtin", "unet"}

    restored = _load(tmp_path / "migrated" / "p.yaml", tmp_path / "migrated" / "p.pt")

    _assert_builtins_with_their_hparams(restored)
    batch = _batch()
    before = pipe.forward(batch=batch, stage=ExecutionStage.INFERENCE)[("DynUNet", "logits")]
    after = restored.forward(batch=batch, stage=ExecutionStage.INFERENCE)[("DynUNet", "logits")]
    assert torch.allclose(before, after, atol=1e-6)
    _assert_runs_at_every_stage(restored, batch)
