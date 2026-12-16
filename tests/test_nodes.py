"""Integration tests for the cuvis-ai node wrappers.

These require a cuvis-ai env (cuvis_ai_core on the path); they skip cleanly
where it is absent (e.g. a bare authoring machine). The two loss tests also need
cuvis-ai itself (the dev extra), whose built-in losses they run, and skip without it.
"""

import contextlib

import pytest

pytest.importorskip("cuvis_ai_core")

from typing import Any  # noqa: E402

import torch  # noqa: E402
from cuvis_ai_core.node import Node  # noqa: E402
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline  # noqa: E402
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag  # noqa: E402
from cuvis_ai_schemas.execution import Context  # noqa: E402
from cuvis_ai_schemas.pipeline import PortSpec  # noqa: E402

import cuvis_ai_unet.node.dynunet as dynunet_module  # noqa: E402
from cuvis_ai_unet.node.dynunet import DynUNet  # noqa: E402

pytestmark = pytest.mark.unit

B, H, W, BANDS, K = 2, 24, 20, 8, 4


def _node(mode: str = "2d", num_classes: int = K, **kw) -> DynUNet:
    return DynUNet(mode=mode, in_channels=BANDS, num_classes=num_classes, features=(8, 16), **kw)


@pytest.mark.parametrize("mode", ["2d", "2p5d", "3d"])
def test_node_forward_bhwc(mode: str) -> None:
    out = _node(mode).forward(torch.randn(B, H, W, BANDS))
    assert out["logits"].shape == (B, H, W, K)
    assert out["logits"].dtype == torch.float32
    assert out["logits"].is_contiguous()


@pytest.mark.parametrize("mode", ["2d", "2p5d", "3d"])
def test_node_pads_odd_sizes(mode: str) -> None:
    # The strict backbone would reject 49x41; the node grid-pads and crops back.
    node = _node(mode)
    ctx = Context(stage=ExecutionStage.TRAIN)
    out = node.forward(torch.randn(B, 49, 41, BANDS), context=ctx)
    assert out["logits"].shape == (B, 49, 41, K)


def test_node_contract() -> None:
    assert "data" in DynUNet.INPUT_SPECS
    assert "logits" in DynUNet.OUTPUT_SPECS
    assert DynUNet._category == NodeCategory.MODEL


def test_hparams_and_state_dict_reload_with_tiling() -> None:
    # Non-default tiling values: catches the serializer silent-default gotcha
    # (a forgotten super().__init__ forward would record the defaults instead).
    n1 = _node("2p5d", tile_size=(16, 16), tile_overlap=0.25, tile_gaussian=False).eval()
    hp = n1.hparams
    assert hp["mode"] == "2p5d" and hp["in_channels"] == BANDS and hp["num_classes"] == K
    assert tuple(hp["tile_size"]) == (16, 16)
    assert hp["tile_overlap"] == 0.25
    assert hp["tile_gaussian"] is False
    n2 = DynUNet(
        mode=hp["mode"],
        in_channels=hp["in_channels"],
        num_classes=hp["num_classes"],
        features=hp["features"],
        tile_size=hp["tile_size"],
        tile_overlap=hp["tile_overlap"],
        tile_gaussian=hp["tile_gaussian"],
    ).eval()
    n2.load_state_dict(n1.state_dict())
    x = torch.randn(B, H, W, BANDS)
    with torch.no_grad():
        assert torch.allclose(n1.forward(x)["logits"], n2.forward(x)["logits"], atol=1e-6)


def _spy_tiling(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Wrap core's tiling in the node module; return the kwargs of every call."""
    calls: list[dict[str, Any]] = []
    real = dynunet_module.sliding_window_inference

    def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(dynunet_module, "sliding_window_inference", spy)
    return calls


def test_stage_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node("2d", tile_size=(16, 16))
    calls = _spy_tiling(monkeypatch)
    oversized = torch.randn(1, 24, 20, BANDS)  # > (16, 16) tile

    node.train()
    node.forward(oversized, context=Context(stage=ExecutionStage.TRAIN))
    assert len(calls) == 0  # TRAIN never tiles
    node.forward(oversized, context=Context(stage=ExecutionStage.VAL))
    assert len(calls) == 1  # VAL + oversize tiles
    node.eval()
    node.forward(oversized)  # no context: module flag decides
    assert len(calls) == 2
    node.train()
    node.forward(oversized)
    assert len(calls) == 2  # no context + training mode -> direct
    node.eval()
    node.forward(torch.randn(1, 16, 16, BANDS))  # exactly tile-sized: not oversize
    assert len(calls) == 2


@pytest.mark.parametrize("autocast", [False, True])
def test_tiling_asks_core_for_autocast_only_under_an_autocast(
    monkeypatch: pytest.MonkeyPatch, autocast: bool
) -> None:
    # Core's tiling runs CUDA tiles in float16 by default, also under 32-true. The node asks for
    # autocast only when the caller runs one, so on CUDA the tiles follow the trainer's
    # precision; on the CPU core runs them in float32 either way. This checks the request.
    calls = _spy_tiling(monkeypatch)
    node = _node("2d", tile_size=(16, 16)).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        node.forward(torch.randn(1, 24, 20, BANDS), context=Context(stage=ExecutionStage.VAL))
    assert calls[0]["amp"] is autocast


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(
    ("autocast", "expected"),
    [(None, torch.float32), (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)],
)
def test_cuda_tiles_run_at_the_callers_precision(
    autocast: torch.dtype | None, expected: torch.dtype
) -> None:
    # Core's tiling opens its autocast without a dtype, so inside the caller's autocast the tiles
    # keep the caller's dtype; outside one the node asks for none and the tiles run in float32.
    node = _node(tile_size=(16, 16)).eval().cuda()
    seen: list[torch.dtype] = []
    handle = node.net.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
    amp = torch.autocast("cuda", dtype=autocast) if autocast else contextlib.nullcontext()
    try:
        with torch.no_grad(), amp:
            out = node.forward(
                torch.randn(1, 24, 20, BANDS, device="cuda"),
                context=Context(stage=ExecutionStage.VAL),
            )
    finally:
        handle.remove()
    assert seen and set(seen) == {expected}
    assert out["logits"].dtype == torch.float32


class _Sink(Node):
    """Consumes the logits, so the pipeline checks them against the float32 port at runtime."""

    _category = NodeCategory.SINK
    _tags = frozenset({NodeTag.SEGMENTATION})
    INPUT_SPECS = {
        "logits": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits.")
    }
    OUTPUT_SPECS = {
        "seen": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits seen.")
    }

    def forward(self, logits: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
        return {"seen": logits}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("stage", "tiled"), [(ExecutionStage.TRAIN, False), (ExecutionStage.VAL, True)]
)
def test_logits_stay_float32_under_mixed_precision(
    monkeypatch: pytest.MonkeyPatch, stage: ExecutionStage, tiled: bool, dtype: torch.dtype
) -> None:
    # 16-mixed and bf16-mixed train under autocast, where the network returns half precision.
    # The pipeline checks the logits against their float32 port at runtime, on both paths. On the
    # CPU core's tiling runs its tiles without autocast and returns float32 by itself, so the
    # tiled cases guard core's behaviour; the direct cases test the node's cast.
    calls = _spy_tiling(monkeypatch)
    pipe = CuvisPipeline("amp_test")
    net, sink = _node(tile_size=(16, 16)), _Sink(name="sink")
    pipe.connect(net.outputs.logits, sink.inputs.logits)
    pipe.torch_layers.train(stage == ExecutionStage.TRAIN)
    with torch.no_grad(), torch.autocast("cpu", dtype=dtype):
        out = pipe.forward(batch={"data": torch.randn(1, 24, 20, BANDS)}, stage=stage)
    assert out[("sink", "seen")].dtype == torch.float32
    assert out[("sink", "seen")].is_contiguous()
    assert len(calls) == int(tiled)


def test_tile_validation_errors() -> None:
    with pytest.raises(ValueError, match="divisible"):
        # 3-stage net -> grid (4, 4); 18 % 4 != 0
        DynUNet(
            mode="2d", in_channels=BANDS, num_classes=2, features=(8, 16, 32), tile_size=(18, 16)
        )
    with pytest.raises(ValueError, match="tile_overlap"):
        _node("2d", tile_size=(16, 16), tile_overlap=1.0)


def test_bottleneck_and_depth_warnings() -> None:
    with pytest.warns(UserWarning, match="InstanceNorm"):
        DynUNet(
            mode="2d", in_channels=BANDS, num_classes=2, features=(8, 16, 32), tile_size=(8, 8)
        )  # 8 / grid 4 = 2 < 4
    with pytest.warns(UserWarning, match="spectral stride grid"):
        DynUNet(
            mode="3d", in_channels=3, num_classes=2, features=(8, 16, 32), spectral_downsample=True
        )  # depth grid 4 > 3 bands


@pytest.mark.parametrize("loss_name", ["DiceLoss", "CrossEntropyLoss"])
def test_dynunet_trains_through_the_builtin_losses(loss_name: str) -> None:
    # The losses are cuvis-ai built-ins; DynUNet's BHWC logits feed them and get a gradient.
    loss_cls = getattr(pytest.importorskip("cuvis_ai.node.losses"), loss_name)
    node = _node()
    logits = node.forward(torch.randn(B, H, W, BANDS))["logits"]
    targets = torch.randint(0, K, (B, H, W, 1))
    ln = loss_cls()
    assert ExecutionStage.INFERENCE not in ln.execution_stages
    loss = ln.forward(logits, targets)["loss"]
    assert loss.dim() == 0
    node.zero_grad()
    loss.backward()
    assert sum(p.grad.abs().sum().item() for p in node.parameters() if p.grad is not None) > 0


def test_binary_target_single_logit() -> None:
    losses = pytest.importorskip("cuvis_ai.node.losses")
    node = _node(num_classes=1)
    logits = node.forward(torch.randn(B, H, W, BANDS))["logits"]
    assert logits.shape == (B, H, W, 1)
    targets = (torch.rand(B, H, W, 1) > 0.5).long()
    loss = losses.DiceLoss().forward(logits, targets)["loss"]
    assert loss.dim() == 0
