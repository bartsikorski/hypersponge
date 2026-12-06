"""CPU mode switches (hypersponge/software.py)."""
import os

from hypersponge import software


def test_take_flags(monkeypatch):
    monkeypatch.delenv(software.ENV, raising=False)
    assert software.take_flags(["--software", "info"]) == ["info"]
    assert os.environ[software.ENV] == "1" and software.requested()
    assert software.take_flags(["--gpu", "gui"]) == ["gui"]
    assert not software.requested()


def test_pick_asset_prefers_zip():
    rel = {"tag_name": "x", "assets": [{"name": "mesa-llvmpipe-x64-25.0.7z"},
                                        {"name": "mesa-llvmpipe-x64-25.0.zip"},
                                        {"name": "mesa-d3d12-x64-25.0.zip"}]}
    assert software.pick_asset(rel)["name"] == "mesa-llvmpipe-x64-25.0.zip"


def test_software_renderer_names():
    assert software.is_software_renderer("llvmpipe (LLVM 20.1.2, 256 bits)")
    assert not software.is_software_renderer("NVIDIA GeForce RTX 5060 Ti/PCIe/SSE2")
