"""Integration smoke: the shipped manifest loads via NodeRegistry and resolves all nodes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "plugins.yaml"

UNET_CLASSES = ("cuvis_ai_unet.node.dynunet.DynUNet",)


@pytest.mark.integration
def test_manifest_loads_and_registers_nodes() -> None:
    from cuvis_ai_core.utils.node_registry import NodeRegistry

    registry = NodeRegistry()
    registry.register_plugin(str(MANIFEST))
    assert "unet" in registry.list_plugins()
    for class_name in UNET_CLASSES:
        # The short name resolves only through the registered manifest; NodeRegistry.get imports
        # a full class path directly, whether the manifest lists it or not.
        short_name = class_name.rsplit(".", 1)[1]
        assert registry.get(short_name) is not None, (
            f"{short_name} not resolvable from the manifest"
        )


def test_manifest_lists_dynunet_only() -> None:
    """The segmentation losses, SegMetrics and SegmentationAnomalyScore are cuvis-ai built-ins."""
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    assert [c["class_name"] for c in manifest["capabilities"]] == list(UNET_CLASSES)


@pytest.mark.integration
def test_manifest_is_what_emit_metadata_writes() -> None:
    """The hparams, ports and tags in plugins.yaml follow DynUNet's constructor and class."""
    pytest.importorskip("scripts.emit_metadata")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.emit_metadata",
            "--manifest",
            str(MANIFEST),
            "--check",
            "--strict",
        ],
        capture_output=True,
        text=True,
        cwd=MANIFEST.parent,
    )
    assert result.returncode == 0, result.stdout + result.stderr
