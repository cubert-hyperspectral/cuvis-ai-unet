"""DynUNet reload: ``tile_amp`` survives a saved pipeline, and a yaml without it loads as before.

An integration test (manifest loading through ``NodeRegistry``), in its own module so that the
``unit`` mark of ``test_nodes.py`` does not apply to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"


@pytest.mark.integration
def test_reload_keeps_tile_amp_and_a_yaml_without_it_loads_with_none(tmp_path: Path) -> None:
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
        tile_amp=True,
    )
    ce = CrossEntropyLoss(name="CrossEntropyLoss")
    pipe = CuvisPipeline("tile_amp_reload")
    pipe.connect((net.outputs.logits, ce.inputs.logits))
    path = tmp_path / "p.yaml"
    pipe.save_to_file(str(path), save_weights=True)

    registry = NodeRegistry()
    registry.register_plugin(str(MANIFEST))

    def reload() -> DynUNet:
        restored = CuvisPipeline.load_pipeline(
            str(path), weights_path=str(tmp_path / "p.pt"), node_registry=registry
        )
        (loaded,) = [n for n in restored.nodes() if n.name == "DynUNet"]
        assert isinstance(loaded, DynUNet)
        return loaded

    assert reload().tile_amp is True

    # A yaml written before tile_amp existed loads with None: the tiles follow the caller.
    config = yaml.safe_load(path.read_text())
    (node_cfg,) = [n for n in config["nodes"] if n["name"] == "DynUNet"]
    assert node_cfg["hparams"].pop("tile_amp") is True
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    assert reload().tile_amp is None
