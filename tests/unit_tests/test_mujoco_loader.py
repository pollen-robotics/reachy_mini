"""Tests for loading MuJoCo MJCF scenes (including non-ASCII paths)."""

import contextlib
from importlib.resources import files
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

import reachy_mini  # noqa: E402
from reachy_mini.daemon.backend.mujoco.backend import (  # noqa: E402
    _load_mjmodel,
    _load_mjmodel_from_string,
)


def _mjcf_root() -> Path:
    return Path(str(files(reachy_mini).joinpath("descriptions/reachy_mini/mjcf")))


@pytest.mark.parametrize("scene", ["empty", "minimal"])
def test_load_mjmodel_from_string_matches_from_xml_path(scene: str) -> None:
    """In-memory asset loading produces the same model as from_xml_path."""
    mjcf_root = _mjcf_root()
    scene_rel = f"scenes/{scene}.xml"
    with contextlib.chdir(mjcf_root):
        ref = mujoco.MjModel.from_xml_path(scene_rel)
    loaded = _load_mjmodel_from_string(mjcf_root / scene_rel)
    assert (loaded.nq, loaded.nbody, loaded.ngeom, loaded.nmesh, loaded.nu) == (
        ref.nq,
        ref.nbody,
        ref.ngeom,
        ref.nmesh,
        ref.nu,
    )


def test_load_mjmodel_falls_back_on_non_ascii_path_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fallback runs only for existing non-ASCII paths when from_xml_path fails."""
    scene_dir = tmp_path / "测试"
    scene_dir.mkdir()
    scene_path = scene_dir / "scene.xml"
    scene_path.write_text('<mujoco><worldbody/></mujoco>', encoding="utf-8")

    def fail_open(path: str) -> mujoco.MjModel:
        raise ValueError(f"ParseXML: Error opening file '{path}'")

    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", fail_open)
    model = _load_mjmodel(scene_path)
    assert model.nbody == 1

    with pytest.raises(ValueError, match="ParseXML"):
        _load_mjmodel(scene_dir / "missing.xml")


def test_load_mjmodel_does_not_mask_ascii_path_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ASCII paths still propagate the original ValueError from MuJoCo."""
    scene_path = tmp_path / "ascii_scene.xml"
    scene_path.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")

    def fail_parse(path: str) -> mujoco.MjModel:
        raise ValueError(f"ParseXML: invalid XML in '{path}'")

    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", fail_parse)
    with contextlib.chdir(tmp_path):
        with pytest.raises(ValueError, match="invalid XML"):
            _load_mjmodel(Path("ascii_scene.xml"))
