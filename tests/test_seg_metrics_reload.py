"""SegMetrics reload: a saved pipeline loads through the plugin manifest with its hparams.

An integration test (manifest loading through ``NodeRegistry``), in its own module so that the
``unit`` mark of ``test_seg_metrics.py`` does not apply to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage

from cuvis_ai_unet.node.seg_metrics import SegMetrics

MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"
NAMES = ["bg", "a", "b", "c", "d"]


@pytest.mark.integration
def test_reload_keeps_the_hparams_and_runs_at_val_and_test_only(tmp_path) -> None:
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
    from cuvis_ai_core.utils.node_registry import NodeRegistry

    from cuvis_ai_unet.node.dynunet import DynUNet

    net = DynUNet(
        name="DynUNet", mode="2d", in_channels=4, num_classes=5, features=(8, 16), tile_size=None
    )
    seg = SegMetrics(
        name="SegMetrics", num_classes=5, class_names=NAMES, aggregation_level="global"
    )
    pipe = CuvisPipeline("seg_reload")
    pipe.connect((net.outputs.logits, seg.inputs.logits))
    pipe.save_to_file(str(tmp_path / "p.yaml"), save_weights=True)

    registry = NodeRegistry()
    registry.register_plugin(str(MANIFEST))
    restored = CuvisPipeline.load_pipeline(
        str(tmp_path / "p.yaml"), weights_path=str(tmp_path / "p.pt"), node_registry=registry
    )
    (loaded,) = [n for n in restored.nodes() if n.name == "SegMetrics"]
    assert isinstance(loaded, SegMetrics)
    assert loaded.num_classes == 5 and loaded.class_names == NAMES
    assert loaded.aggregation_level == "global"
    assert loaded.POOLED_METRIC_NAMES == seg.POOLED_METRIC_NAMES

    targets = torch.zeros(1, 16, 16, dtype=torch.int32)
    targets[0, 4:8, 4:8] = 2
    batch = {"data": torch.randn(1, 16, 16, 4), "targets": targets}
    assert ("SegMetrics", "metrics") not in restored.forward(
        batch=batch, stage=ExecutionStage.TRAIN
    )
    for stage in (ExecutionStage.VAL, ExecutionStage.TEST):
        out = restored.forward(batch=batch, stage=stage)
        names = {m.name for m in out[("SegMetrics", "metrics")]}
        assert {"fg_iou", "fg_dice", "pixel_acc"} <= names, stage
