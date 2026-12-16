"""The lentils example engine's frame-by-frame evaluation, on fake nodes and frames (no cu3s data)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

ENGINE = Path(__file__).resolve().parents[1] / "examples" / "lentils" / "_engine.py"


@pytest.fixture(scope="module")
def eng():
    sharing = torch.multiprocessing.get_sharing_strategy()
    spec = importlib.util.spec_from_file_location("lentils_engine", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    torch.multiprocessing.set_sharing_strategy(sharing)  # the engine switches it on import


class _Node:
    def __init__(self, name):
        self.name = name


class _Standardize(_Node):
    INPUT_SPECS = {"cube": None}

    def forward(self, cube):
        return {"cube": cube}


class _ZScoreNormalizer(_Node):
    """The July checkpoints' normalizer (cuvis-ai 0.20.x): ``data`` in, ``normalized`` out."""

    INPUT_SPECS = {"data": None}

    def forward(self, data):
        return {"normalized": data}


class _Net(_Node):
    """Two-class logits that predict foreground wherever band 0 of the cube is positive."""

    def __init__(self):
        super().__init__("DynUNet")
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.weight])

    def forward(self, cube, context):
        fg = cube[..., :1]
        return {"logits": torch.cat([-fg, fg], dim=-1)}


class _Pipeline:
    def __init__(self, norm):
        self.nodes = [norm, _Net()]


def _frames():
    cube = torch.full((4, 4, 3), -1.0)
    cube[:2, :2, 0] = 1.0
    mask = torch.zeros(4, 4, dtype=torch.int64)
    mask[:2, :2] = 3  # a category id; any id >= 1 is foreground
    return [{"cube": cube, "mask": mask}, {"cube": torch.full((4, 4, 3), -1.0), "mask": mask * 0}]


@pytest.mark.parametrize("norm_cls", [_Standardize, _ZScoreNormalizer])
def test_evaluate_runs_either_normalizer(eng, monkeypatch, norm_cls):
    monkeypatch.setattr(eng, "split_dataset", lambda *args, **kwargs: _frames())
    metrics = eng.evaluate(_Pipeline(norm_cls("Norm")), "universe.csv", "splits.json")
    assert metrics["frames"] == 2 and metrics["object_frames"] == 1
    assert metrics["fg_iou"] == pytest.approx(1.0)
    assert metrics["fg_dice"] == pytest.approx(1.0)


class _ThreeClassNet(_Net):
    """Three-class logits: band 0 drives class 2 (and against the background), band 1 class 1."""

    def forward(self, cube, context):
        fg, c1 = cube[..., :1], cube[..., 1:2]
        return {"logits": torch.cat([-fg, c1, fg], dim=-1)}


def test_evaluate_frame_score_counts_every_object_class(eng, monkeypatch):
    """A frame whose only object is class 2 outranks a clean frame on the max-probability score."""
    obj = torch.full((4, 4, 3), -1.0)
    obj[..., 1] = -5.0
    obj[:2, :2, 0] = 1.0
    obj_mask = torch.zeros(4, 4, dtype=torch.int64)
    obj_mask[:2, :2] = 2
    clean = torch.full((4, 4, 3), -1.0)
    clean[..., 1] = -5.0
    clean[0, 0, 1] = 0.5  # leans to class 1 at one pixel, background still wins there
    frames = [{"cube": obj, "mask": obj_mask}, {"cube": clean, "mask": obj_mask * 0}]
    monkeypatch.setattr(eng, "split_dataset", lambda *args, **kwargs: frames)
    pipeline = _Pipeline(_Standardize("Norm"))
    pipeline.nodes[1] = _ThreeClassNet()

    metrics = eng.evaluate(pipeline, "universe.csv", "splits.json")

    assert metrics["fg_iou"] == pytest.approx(1.0)
    assert metrics["image_auroc_area"] == pytest.approx(1.0)
    assert metrics["image_auroc_maxprob"] == pytest.approx(1.0)


@pytest.mark.parametrize(("num_classes", "expected"), [(2, None), (8, 8)])
def test_build_graph_gives_seg_metrics_num_classes_above_two_classes(
    eng, tmp_path, num_classes, expected
):
    """An 8-class head reports per-class IoU; a 2-class head on category ids keeps None."""
    pytest.importorskip("cuvis_ai_augment")
    from cuvis_ai.node.segmentation_metrics import SegMetrics

    pipe = eng.build_graph(
        in_channels=4,
        num_classes=num_classes,
        features=(8, 16),
        patch=16,
        with_metrics=True,
        tb_dir=str(tmp_path),
    )
    (seg,) = [node for node in pipe.nodes() if node.name == "SegMetrics"]
    assert isinstance(seg, SegMetrics)
    assert seg.num_classes == expected


@pytest.mark.parametrize("num_classes", [0, 1])
def test_build_graph_refuses_fewer_than_two_classes(eng, num_classes):
    """Cross-entropy and SegMetrics need two or more classes, so a single-logit head stops at build."""
    with pytest.raises(ValueError, match="num_classes must be >= 2"):
        eng.build_graph(in_channels=4, num_classes=num_classes, features=(8, 16), patch=16)
