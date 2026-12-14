"""DynUNet reload: ``tile_amp`` survives a saved pipeline, and a yaml without it loads as before.

An integration test (manifest loading through ``NodeRegistry``), in its own module so that the
``unit`` mark of ``test_nodes.py`` does not apply to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"


def _save_and_reload(tmp_path: Path, tile_amp: bool | None, drop_key: bool):  # noqa: ANN202
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
    from cuvis_ai_core.utils.node_registry import NodeRegistry

    from cuvis_ai_unet.node.dynunet import DynUNet
    from cuvis_ai_unet.node.losses import CrossEntropyLoss

    net = DynUNet(
        name="DynUNet",
        mode="2d",
        in_channels=4,
        num_classes=2,
        features=(8, 16),
        tile_size=(16, 16),
        tile_amp=tile_amp,
    )
    ce = CrossEntropyLoss(name="CrossEntropyLoss")
    pipe = CuvisPipeline("tile_amp_reload")
    pipe.connect((net.outputs.logits, ce.inputs.logits))
    path = tmp_path / "p.yaml"
    pipe.save_to_file(str(path), save_weights=True)

    if drop_key:
        # A yaml written before tile_amp existed.
        config = yaml.safe_load(path.read_text())
        (node_cfg,) = [n for n in config["nodes"] if n["name"] == "DynUNet"]
        assert node_cfg["hparams"].pop("tile_amp") is tile_amp
        path.write_text(yaml.safe_dump(config, sort_keys=False))

    registry = NodeRegistry()
    registry.register_plugin(str(MANIFEST))
    restored = CuvisPipeline.load_pipeline(
        str(path), weights_path=str(tmp_path / "p.pt"), node_registry=registry
    )
    (loaded,) = [n for n in restored.nodes() if n.name == "DynUNet"]
    assert isinstance(loaded, DynUNet)
    return loaded


@pytest.mark.integration
@pytest.mark.parametrize("tile_amp", [None, True, False])
def test_reload_keeps_tile_amp(tmp_path: Path, tile_amp: bool | None) -> None:
    assert _save_and_reload(tmp_path, tile_amp, drop_key=False).tile_amp is tile_amp


@pytest.mark.integration
def test_yaml_without_tile_amp_loads_with_the_old_behaviour(tmp_path: Path) -> None:
    assert _save_and_reload(tmp_path, None, drop_key=True).tile_amp is None
