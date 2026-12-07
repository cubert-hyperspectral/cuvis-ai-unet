"""SegMetrics contract: foreground, class-wise and false-alarm metrics over class logits.

The pure-tensor tests feed the node directly: foreground scores average over object frames
only, pixel accuracy counts every frame, the class-wise IoU, the confusion matrix and the
false-alarm rates match hand-counted values, a class absent from a pass is NaN and stays out of
``miou_objects``, several batches pool to the values of one batch, and the state resets at
``batch_idx == 0``. The pipeline tests run the node through ``evaluate_split`` and
``GradientTrainer.test`` and check that both report the pooled values, then reload a pipeline
from its yaml through the plugin manifest.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context, Metric
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai_unet.node.seg_metrics import SegMetrics

pytestmark = pytest.mark.unit

H = W = 8
MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"
NAMES = ["bg", "a", "b", "c", "d"]  # K = 5 classes for the hand-counted frames
FALSE_ALARMS = {"false_alarm_frame_rate", "false_alarm_pixel_rate"}
FOREGROUND = {"fg_iou", "fg_dice", "pixel_acc"}
CLASS_WISE = {"iou_a", "iou_b", "iou_c", "iou_d", "miou_objects"}


def _logits_from_mask(mask: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """One-hot logits [B, H, W, K] whose argmax reproduces ``mask`` exactly."""
    return torch.nn.functional.one_hot(mask.long(), num_classes).float() * 10.0


def _mask_with_block(rows: slice, cols: slice) -> torch.Tensor:
    """[1, H, W] int32 mask with a foreground block at ``[rows, cols]``."""
    m = torch.zeros(1, H, W, dtype=torch.int32)
    m[0, rows, cols] = 1
    return m


def _frames() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Hand-counted 4 x 4 frames with K = 5 classes, each name mapped to (target, prediction).

    A and D are object frames; B, C and F are clean frames. On A, class 1 loses one of its four
    pixels to class 2, class 2 hits one of its two pixels and class 3 is predicted on one
    background pixel. B holds two false alarms, one of class 1 and one of class 4, so class 4
    appears on no object frame. C and F are predicted clean. On D, class 2 misses one pixel of
    its 2 x 2 block.
    """
    a_target = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 0, 0]])
    a_pred = torch.tensor([[1, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]])
    clean = torch.zeros(4, 4, dtype=torch.int64)
    b_pred = clean.clone()
    b_pred[0, 0], b_pred[3, 3] = 1, 4
    d_target = clean.clone()
    d_target[1:3, 1:3] = 2
    d_pred = d_target.clone()
    d_pred[2, 2] = 0
    return {
        "A": (a_target, a_pred),
        "B": (clean, b_pred),
        "C": (clean, clean),
        "D": (d_target, d_pred),
        "F": (clean, clean),
    }


def _batch(*names: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(logits [B, 4, 4, 5], int32 targets [B, 4, 4]) of the named hand-counted frames."""
    frames = _frames()
    targets = torch.stack([frames[n][0] for n in names]).to(torch.int32)
    preds = torch.stack([frames[n][1] for n in names])
    return _logits_from_mask(preds, len(NAMES)), targets


def _ctx(batch_idx: int = 0) -> Context:
    return Context(stage=ExecutionStage.TEST, batch_idx=batch_idx)


def _by_name(out: dict) -> dict[str, float]:
    return {m.name: m.value for m in out["metrics"]}


def _approx(expected: dict[str, float]):
    """Equal or both NaN; the torchmetrics Jaccard index computes in float32."""
    return pytest.approx(expected, rel=1e-6, abs=1e-9, nan_ok=True)


# Pooled over the frames A, B, C, D and F, counted by hand from _frames().
POOLED = {
    "fg_iou": (5 / 7 + 3 / 4) / 2,  # A: inter 5, union 7; D: inter 3, union 4
    "fg_dice": (5 / 6 + 6 / 7) / 2,
    "pixel_acc": 75 / 80,  # wrong pixels: A 2, B 2, D 1
    "false_alarm_frame_rate": 1 / 3,  # B of B, C, F
    "false_alarm_pixel_rate": 2 / 48,
    "iou_a": 3 / 4,
    "iou_b": 4 / 7,  # A: tp 1, fp 1, fn 1; D: tp 3, fn 1
    "iou_c": 0.0,  # only predicted, once on A
    "iou_d": math.nan,  # predicted on clean B only: empty union on the object frames
    "miou_objects": (3 / 4 + 4 / 7 + 0.0) / 3,
}
# aggregation_level="global": the foreground pixels of the object frames A and D summed before the ratio.
# A: target 6 px, predicted 6 px, intersection 5; D: target 4 px, predicted 3 px, intersection 3.
POOLED_GLOBAL = {**POOLED, "fg_iou": (5 + 3) / (7 + 4), "fg_dice": 2 * (5 + 3) / (6 + 6 + 4 + 3)}
BY_LEVEL = pytest.mark.parametrize(
    ("aggregation_level", "expected"), [("samplewise", POOLED), ("global", POOLED_GLOBAL)]
)
# The value the per-batch path logged before 0.6.0 for the batches [A, B], [C, F], [D]: the
# batch [C, F] has no object frame and counted 0, and Lightning weighted the batches by size.
OLD_LOGGED_FG_IOU = (2 * 5 / 7 + 2 * 0.0 + 1 * 3 / 4) / 5
# The same metrics as a plain mean of the batch values of the batches [A, B], [C, F], [D].
BATCH_MEAN = {
    "false_alarm_frame_rate": (1.0 + 0.0) / 2,
    "false_alarm_pixel_rate": (2 / 16 + 0.0) / 2,
    "iou_b": (1 / 3 + 3 / 4) / 2,
    "miou_objects": ((3 / 4 + 1 / 3 + 0.0) / 3 + 3 / 4) / 2,
}
PASS_BATCHES = (("A", "B"), ("C", "F"), ("D",))


def test_node_contract() -> None:
    node = SegMetrics(name="SegMetrics")
    assert node._category == NodeCategory.METRIC
    assert set(node.execution_stages) == {ExecutionStage.VAL, ExecutionStage.TEST}
    assert set(node.INPUT_SPECS) == {"logits", "targets"}
    assert set(node.OUTPUT_SPECS) == {"metrics"}
    assert node.aggregation_level == "samplewise"
    assert node.POOLED_METRIC_NAMES == FOREGROUND | FALSE_ALARMS


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_fg_metrics_are_torchmetrics_objects_on_object_frames_only(aggregation_level: str) -> None:
    from torchmetrics.classification import BinaryJaccardIndex
    from torchmetrics.segmentation import DiceScore, MeanIoU

    node = SegMetrics(name="SegMetrics", aggregation_level=aggregation_level)
    assert isinstance(node.fg_dice_metric, DiceScore)
    assert node.fg_dice_metric.aggregation_level == aggregation_level
    iou_type = MeanIoU if aggregation_level == "samplewise" else BinaryJaccardIndex
    assert isinstance(node.fg_iou_metric, iou_type)

    # The false alarm on the clean frame B stays out of fg_iou and fg_dice (fed B, torchmetrics
    # would score it as a 0 frame in samplewise and as false-positive pixels in global); it
    # counts in the false-alarm rates.
    only_a = SegMetrics(name="SegMetrics", num_classes=5, aggregation_level=aggregation_level)
    only_a.forward(*_batch("A"), context=_ctx())
    with_b = SegMetrics(name="SegMetrics", num_classes=5, aggregation_level=aggregation_level)
    with_b.forward(*_batch("A", "B"), context=_ctx())
    for name in ("fg_iou", "fg_dice"):
        assert with_b.compute()[name] == pytest.approx(only_a.compute()[name]), name
    assert with_b.compute()["false_alarm_frame_rate"] == pytest.approx(1.0)


def test_port_contract_with_classes() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    out = node.forward(*_batch("A", "B"), context=_ctx())

    assert set(out) == set(node.OUTPUT_SPECS)
    metrics = out["metrics"]
    assert isinstance(metrics, node.OUTPUT_SPECS["metrics"].dtype)
    assert all(isinstance(m, Metric) and isinstance(m.value, float) for m in metrics)
    assert all(m.stage == ExecutionStage.TEST and m.batch_idx == 0 for m in metrics)
    assert node.POOLED_METRIC_NAMES == FOREGROUND | FALSE_ALARMS | CLASS_WISE
    # The torchmetrics states are not persistent: checkpoints keep their keys.
    assert node.state_dict() == {}
    assert SegMetrics(name="SegMetrics", aggregation_level="global").state_dict() == {}


def test_perfect_prediction_scores_one() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    out = node.forward(
        _logits_from_mask(targets), targets, context=Context(stage=ExecutionStage.VAL)
    )

    metrics = out["metrics"]
    assert all(isinstance(m, Metric) for m in metrics)
    by_name = {m.name: m.value for m in metrics}
    assert by_name["fg_iou"] == pytest.approx(1.0)
    assert by_name["fg_dice"] == pytest.approx(1.0)
    assert by_name["pixel_acc"] == pytest.approx(1.0)
    assert all(m.stage == ExecutionStage.VAL for m in metrics)


def test_partial_overlap_iou_dice() -> None:
    # gt block 2x2 (4 px), prediction shifted to overlap 2 px: inter=2, union=6 -> IoU=1/3, Dice=1/2.
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    pred = _mask_with_block(slice(2, 4), slice(3, 5))
    out = node.forward(_logits_from_mask(pred), targets, context=Context(stage=ExecutionStage.VAL))

    by_name = {m.name: m.value for m in out["metrics"]}
    assert by_name["fg_iou"] == pytest.approx(1 / 3)
    assert by_name["fg_dice"] == pytest.approx(0.5)
    # 4 px false-negative-ish + 4 px predicted, 2 overlap -> 4 wrong pixels out of H*W
    assert by_name["pixel_acc"] == pytest.approx(1 - 4 / (H * W))


def test_normal_frames_skip_fg_scores_but_count_pixels() -> None:
    # Batch of two frames: one all-background (perfectly predicted), one object frame with
    # partial overlap. fg-IoU/Dice average over the object frame only; pixel accuracy pools both.
    node = SegMetrics(name="SegMetrics")
    targets = torch.cat(
        [_mask_with_block(slice(0, 0), slice(0, 0)), _mask_with_block(slice(2, 4), slice(2, 4))]
    )
    pred = torch.cat(
        [_mask_with_block(slice(0, 0), slice(0, 0)), _mask_with_block(slice(2, 4), slice(3, 5))]
    )
    out = node.forward(_logits_from_mask(pred), targets, context=Context(stage=ExecutionStage.VAL))

    by_name = {m.name: m.value for m in out["metrics"]}
    assert by_name["fg_iou"] == pytest.approx(1 / 3)  # not diluted by the normal frame
    assert by_name["fg_dice"] == pytest.approx(0.5)
    assert by_name["pixel_acc"] == pytest.approx(1 - 4 / (2 * H * W))


def test_compute_aggregates_pass_and_resets_at_batch_zero() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    perfect = _logits_from_mask(targets)
    shifted = _logits_from_mask(_mask_with_block(slice(2, 4), slice(3, 5)))

    # One eval pass: batch 0 perfect, batch 1 partial -> aggregate = mean over both frames.
    node.forward(perfect, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    node.forward(shifted, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=1))
    agg = node.compute()
    assert agg["fg_iou"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert agg["fg_dice"] == pytest.approx((1.0 + 0.5) / 2)

    # A new pass starting at batch_idx == 0 drops the previous accumulators.
    node.forward(shifted, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    agg = node.compute()
    assert agg["fg_iou"] == pytest.approx(1 / 3)
    assert agg["fg_dice"] == pytest.approx(0.5)


def test_compute_nan_without_object_frames() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = torch.zeros(1, H, W, dtype=torch.int32)
    node.forward(_logits_from_mask(targets), targets, context=Context(stage=ExecutionStage.VAL))
    agg = node.compute()
    assert math.isnan(agg["fg_iou"]) and math.isnan(agg["fg_dice"])
    assert agg["pixel_acc"] == pytest.approx(1.0)


def test_golden_class_iou_confusion_matrix_and_false_alarms() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    batch = node.forward(*_batch("A", "B", "C"), context=_ctx())

    # The batch reports every value it defines; iou_d has an empty union, so it is left out.
    assert _by_name(batch) == pytest.approx(
        {
            "fg_iou": 5 / 7,
            "fg_dice": 5 / 6,
            "pixel_acc": 44 / 48,
            "false_alarm_frame_rate": 1 / 2,
            "false_alarm_pixel_rate": 2 / 32,
            "iou_a": 3 / 4,
            "iou_b": 1 / 3,
            "iou_c": 0.0,
            "miou_objects": (3 / 4 + 1 / 3 + 0.0) / 3,
        }
    )
    pooled = node.compute()
    assert math.isnan(pooled.pop("iou_d"))
    assert pooled == pytest.approx(_by_name(batch))

    object_counts = [  # rows target class, columns predicted class, frame A only
        [9, 0, 0, 1, 0],
        [0, 3, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    assert node.confusion_matrix(object_frames_only=True).tolist() == object_counts
    every_frame = node.confusion_matrix()
    assert every_frame.dtype == torch.int64
    assert every_frame[0].tolist() == [39, 1, 0, 1, 1]  # + B and C, all background targets
    assert every_frame[1:].tolist() == object_counts[1:]


def test_class_absent_from_pass_is_nan_and_left_out_of_mean() -> None:
    # Without class_names the metrics are named after the class ids.
    node = SegMetrics(name="SegMetrics", num_classes=4)
    targets = torch.zeros(1, 4, 4, dtype=torch.int32)
    targets[0, 0, :2] = 1
    targets[0, 3, :] = 2
    pred = targets.clone()
    pred[0, 3, 0] = 0  # class 2 misses one of four pixels; class 3 occurs nowhere
    out = node.forward(_logits_from_mask(pred, 4), targets, context=_ctx())

    by_name = _by_name(out)
    assert "iou_class_3" not in by_name  # no NaN on the metrics port
    assert by_name["iou_class_1"] == pytest.approx(1.0)
    assert by_name["iou_class_2"] == pytest.approx(3 / 4)
    pooled = node.compute()
    assert math.isnan(pooled["iou_class_3"])
    assert pooled["miou_objects"] == pytest.approx((1.0 + 3 / 4) / 2)  # class 3 left out
    # The pass had no clean frame: the false-alarm rates have nothing to count.
    assert math.isnan(pooled["false_alarm_frame_rate"])
    assert math.isnan(pooled["false_alarm_pixel_rate"])
    class_wise = {"iou_class_1", "iou_class_2", "iou_class_3", "miou_objects"}
    assert set(node.pooled_metrics()) == FOREGROUND | class_wise


def test_pass_of_clean_frames_only() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    out = node.forward(*_batch("B", "C"), context=_ctx(0))
    node.forward(*_batch("F"), context=_ctx(1))

    # A batch without object frames reports no fg_iou or fg_dice (before 0.6.0 it reported 0).
    assert set(_by_name(out)) == {"pixel_acc"} | FALSE_ALARMS
    pooled = node.compute()
    assert pooled["false_alarm_frame_rate"] == pytest.approx(1 / 3)
    assert pooled["false_alarm_pixel_rate"] == pytest.approx(2 / 48)
    for name in ("fg_iou", "fg_dice", "iou_a", "iou_b", "iou_c", "iou_d", "miou_objects"):
        assert math.isnan(pooled[name]), name
    # Only the objects that saw a batch are offered for pooling.
    assert set(node.pooled_metrics()) == {"pixel_acc"} | FALSE_ALARMS
    assert node.confusion_matrix(object_frames_only=True).sum() == 0
    assert node.confusion_matrix()[0].tolist() == [46, 1, 0, 0, 1]


@BY_LEVEL
def test_batches_pool_to_the_values_of_one_batch(aggregation_level: str, expected: dict) -> None:
    kwargs = {"num_classes": 5, "class_names": NAMES, "aggregation_level": aggregation_level}
    whole = SegMetrics(name="SegMetrics", **kwargs)
    whole.forward(*_batch("A", "B", "C", "D", "F"), context=_ctx())
    split = SegMetrics(name="SegMetrics", **kwargs)
    batch_values = [
        _by_name(split.forward(*_batch(*names), context=_ctx(i)))
        for i, names in enumerate(PASS_BATCHES)
    ]

    for result in (whole.compute(), split.compute()):
        assert result == _approx(expected)
    # The pooled objects give the same values as compute().
    pooled_objects = {k: float(m.compute()) for k, m in split.pooled_metrics().items()}
    assert pooled_objects == _approx({k: expected[k] for k in pooled_objects})
    assert torch.equal(whole.confusion_matrix(), split.confusion_matrix())
    assert torch.equal(
        whole.confusion_matrix(object_frames_only=True),
        split.confusion_matrix(object_frames_only=True),
    )
    # A mean over the batch values would give other numbers.
    for name, batch_mean in BATCH_MEAN.items():
        values = [v[name] for v in batch_values if name in v]
        assert sum(values) / len(values) == pytest.approx(batch_mean)
        assert batch_mean != pytest.approx(POOLED[name])


def test_reset_at_batch_zero_starts_a_new_pass() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "B"), context=_ctx(0))
    node.forward(*_batch("D"), context=_ctx(0))  # batch 0 again: a new pass

    pooled = node.compute()
    assert pooled["iou_b"] == pytest.approx(3 / 4)  # D alone
    assert math.isnan(pooled["iou_a"]) and math.isnan(pooled["iou_c"])
    assert pooled["miou_objects"] == pytest.approx(3 / 4)
    assert math.isnan(pooled["false_alarm_frame_rate"])  # B belonged to the previous pass
    assert set(node.pooled_metrics()) == FOREGROUND | CLASS_WISE
    assert node.compute()["fg_iou"] == pytest.approx(3 / 4)  # D alone
    assert node.confusion_matrix().sum() == 16
    assert node.confusion_matrix()[2].tolist() == [1, 0, 3, 0, 0]


def test_without_num_classes_keeps_the_old_names_and_adds_false_alarms() -> None:
    node = SegMetrics(name="SegMetrics")
    class_logits, class_targets = _batch("A", "B")
    targets = (class_targets >= 1).to(torch.int32)  # binary masks, two-class logits
    logits = _logits_from_mask((class_logits.argmax(dim=-1) >= 1).long())
    out = node.forward(logits, targets, context=_ctx())

    assert set(_by_name(out)) == FOREGROUND | FALSE_ALARMS
    assert set(node.compute()) == FOREGROUND | FALSE_ALARMS
    assert _by_name(out)["fg_iou"] == pytest.approx(5 / 7)  # unchanged definition
    assert node.compute()["false_alarm_pixel_rate"] == pytest.approx(2 / 16)
    with pytest.raises(RuntimeError, match="needs num_classes"):
        node.confusion_matrix()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_classes": 1}, "num_classes must be an int >= 2"),
        ({"num_classes": True}, "num_classes must be an int >= 2"),
        ({"num_classes": 3.0}, "num_classes must be an int >= 2"),
        ({"class_names": ["bg", "a"]}, "class_names needs num_classes"),
        ({"num_classes": 3, "class_names": ["bg", "a"]}, "one name per class id"),
        ({"num_classes": 3, "class_names": ["bg", "a", "a"]}, "distinct, non-empty"),
        ({"num_classes": 3, "class_names": ["bg", "a", ""]}, "distinct, non-empty"),
        ({"aggregation_level": "mean"}, "aggregation_level must be 'samplewise' or 'global'"),
        ({"aggregation_level": None}, "aggregation_level must be 'samplewise' or 'global'"),
    ],
)
def test_invalid_hparams_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SegMetrics(name="SegMetrics", **kwargs)


def test_forward_rejects_logits_and_targets_that_do_not_fit_num_classes() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5)
    logits, targets = _batch("A")
    with pytest.raises(ValueError, match="logits have 3 channels"):
        node.forward(logits[..., :3], targets, context=_ctx())
    with pytest.raises(ValueError, match="outside 0 to 4"):
        node.forward(logits, targets.masked_fill(targets == 2, 7), context=_ctx())
    with pytest.raises(ValueError, match="outside 0 to 4"):
        node.forward(logits, targets.masked_fill(targets == 0, -1), context=_ctx())


class _Identity(Node):
    """Passes class logits through, so a test pipeline feeds SegMetrics from a batch."""

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.SEGMENTATION, NodeTag.TORCH})

    INPUT_SPECS = {
        "scores": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits")
    }
    OUTPUT_SPECS = {
        "logits": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits")
    }

    def forward(self, scores: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
        return {"logits": scores}


def _metric_pipeline(
    aggregation_level: str = "samplewise", batch_names: tuple[tuple[str, ...], ...] = PASS_BATCHES
):
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

    seg = SegMetrics(
        name="seg", num_classes=5, class_names=NAMES, aggregation_level=aggregation_level
    )
    pipe = CuvisPipeline("seg_metrics")
    pipe.connect((_Identity(name="identity").outputs.logits, seg.inputs.logits))
    batches = []
    for names in batch_names:
        logits, targets = _batch(*names)
        batches.append({"scores": logits, "targets": targets})
    return pipe, seg, batches


def _trainer_test(pipe, seg: SegMetrics, batches: list[dict], root: Path) -> dict[str, float]:
    """Run ``GradientTrainer.test`` on CPU over ``batches`` and return the logged values."""
    from cuvis_ai_core.training.trainers import GradientTrainer
    from cuvis_ai_schemas.training import TrainingConfig
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    class _TestBatches(LightningDataModule):
        def test_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

    trainer = GradientTrainer(
        pipeline=pipe,
        datamodule=_TestBatches(),
        loss_nodes=[],
        metric_nodes=[seg],
        training_config=TrainingConfig(
            accelerator="cpu", devices=1, default_root_dir=str(root), enable_progress_bar=False
        ),
    )
    (logged,) = trainer.test(ckpt_path=None)
    return logged


def _seg_values(values: dict[str, float], names) -> dict[str, float]:
    """The ``seg/<name>`` entries of a logged or reported dict, keyed by name."""
    return {name: values[f"seg/{name}"] for name in names}


@BY_LEVEL
def test_evaluate_split_reports_the_pooled_values(aggregation_level: str, expected: dict) -> None:
    from cuvis_ai_core.training.evaluation import evaluate_split

    pipe, seg, batches = _metric_pipeline(aggregation_level)
    summary = evaluate_split(pipe, batches, stage=ExecutionStage.TEST, metric_nodes=[seg])

    assert summary.frames == 5
    reported = _seg_values(summary.metrics, seg.POOLED_METRIC_NAMES)
    assert reported == _approx(seg.compute())
    assert reported == _approx(expected)


@BY_LEVEL
def test_gradient_trainer_test_logs_the_pooled_values(
    tmp_path, aggregation_level: str, expected: dict
) -> None:
    pipe, seg, batches = _metric_pipeline(aggregation_level)
    logged = _trainer_test(pipe, seg, batches, tmp_path)

    assert _seg_values(logged, seg.POOLED_METRIC_NAMES) == _approx(expected)
    for name, batch_mean in BATCH_MEAN.items():
        assert logged[f"seg/{name}"] != pytest.approx(batch_mean), name
    # The clean batch [C, F] no longer pulls fg_iou down.
    assert logged["seg/fg_iou"] != pytest.approx(OLD_LOGGED_FG_IOU)


@pytest.mark.parametrize("size", [1, 2, 5])
def test_logged_fg_iou_does_not_depend_on_the_batch_size(tmp_path, size: int) -> None:
    """The same five frames in batches of 1, 2 and 5 log the same pooled fg_iou and fg_dice."""
    order = ("A", "B", "C", "F", "D")
    batch_names = tuple(order[start : start + size] for start in range(0, len(order), size))
    pipe, seg, batches = _metric_pipeline(batch_names=batch_names)
    logged = _trainer_test(pipe, seg, batches, tmp_path)

    assert _seg_values(logged, FOREGROUND) == _approx({n: POOLED[n] for n in FOREGROUND})


def test_confusion_matrix_survives_the_trainer_reset(tmp_path) -> None:
    pipe, seg, batches = _metric_pipeline()
    _trainer_test(pipe, seg, batches, tmp_path)

    # Lightning reset the logged objects at the end of the test epoch...
    assert math.isnan(seg.compute()["miou_objects"])
    # ...but the confusion matrix still holds every frame of the pass.
    direct = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    direct.forward(*_batch("A", "B", "C", "D", "F"), context=_ctx())
    for object_frames_only in (False, True):
        assert torch.equal(
            seg.confusion_matrix(object_frames_only=object_frames_only),
            direct.confusion_matrix(object_frames_only=object_frames_only),
        )
    assert seg.confusion_matrix(object_frames_only=True).sum() == 32  # frames A and D


def test_empty_batch_adds_nothing() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "B"), context=_ctx(0))
    before = node.compute()
    logits, targets = _batch("A")
    out = node.forward(logits[:0], targets[:0], context=_ctx(1))

    assert out == {"metrics": []}
    assert node.compute() == _approx(before)
    assert node.confusion_matrix().sum() == 32
    # As the first batch of a pass it still starts a new pass.
    out = node.forward(logits[:0], targets[:0], context=_ctx(0))
    assert out == {"metrics": []} and node.pooled_metrics() == {}


def _ddp_worker(
    rank: int, world_size: int, init_file: str, aggregation_level: str, out_dir: str
) -> None:
    """One process of a two-process gloo run: rank 0 scores A, B and D, rank 1 only C and F."""
    import datetime
    import json

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file:///{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),  # a rank left out of a gather fails, not hangs
    )
    try:
        seg = SegMetrics(
            name="seg", num_classes=5, class_names=NAMES, aggregation_level=aggregation_level
        )
        seg.forward(*_batch(*(("A", "B", "D") if rank == 0 else ("C", "F"))), context=_ctx())
        listed = sorted(seg.pooled_metrics())
        values = seg.compute()
    finally:
        dist.destroy_process_group()
    (Path(out_dir) / f"rank{rank}.json").write_text(
        json.dumps({"listed": listed, "values": values})
    )


@BY_LEVEL
def test_distributed_ranks_list_and_pool_the_same_metrics(
    tmp_path, aggregation_level: str, expected: dict
) -> None:
    """A rank without object frames still lists fg_iou, fg_dice and the class-wise metrics.

    Listing an object on one rank only would leave that rank alone in the gather of
    ``compute()``. Both ranks list the same names and compute the values of all five frames.
    """
    import json

    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    init_file = (tmp_path / "init").as_posix()
    mp.spawn(
        _ddp_worker, args=(2, init_file, aggregation_level, str(tmp_path)), nprocs=2, join=True
    )
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)]

    names = sorted(FOREGROUND | FALSE_ALARMS | CLASS_WISE)
    assert results[0]["listed"] == results[1]["listed"] == names
    for result in results:
        assert result["values"] == _approx(expected)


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
        assert FOREGROUND <= names, stage
