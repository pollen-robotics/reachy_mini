"""Tests for finding an app's Hugging Face install info in site-packages (#1603).

All apps share one venv, so the lookup for ``hand_tracker`` must not pick up
``hand_tracker_v2``'s dist-info.
"""

import json
from pathlib import Path

from reachy_mini.apps.sources.app_update_checker import (
    HfInstallInfo,
    _extract_hf_info_from_site_packages,
)

SHA_V1 = "1" * 40
SHA_V2 = "2" * 40


def _dist_info(site_packages: Path, folder: str, direct_url: dict[str, object]) -> None:
    path = site_packages / folder
    path.mkdir()
    (path / "direct_url.json").write_text(json.dumps(direct_url))


def _from_space(space_id: str, sha: str) -> dict[str, object]:
    return {
        "url": f"https://huggingface.co/spaces/{space_id}",
        "vcs_info": {"vcs": "git", "commit_id": sha},
    }


def test_prefix_named_app_is_not_matched(tmp_path: Path) -> None:
    """A locally installed app doesn't inherit a longer-named app's Space."""
    _dist_info(
        tmp_path,
        "hand_tracker-0.1.0.dist-info",
        {"url": "file:///home/pollen/hand_tracker", "dir_info": {}},
    )
    _dist_info(
        tmp_path,
        "hand_tracker_v2-0.2.0.dist-info",
        _from_space("pollen-robotics/hand_tracker_v2", SHA_V2),
    )

    assert _extract_hf_info_from_site_packages(tmp_path, "hand_tracker") is None


def test_each_app_gets_its_own_space(tmp_path: Path) -> None:
    """With both apps from Hugging Face, each lookup returns its own Space."""
    _dist_info(
        tmp_path,
        "hand_tracker-0.1.0.dist-info",
        _from_space("pollen-robotics/hand_tracker", SHA_V1),
    )
    _dist_info(
        tmp_path,
        "hand_tracker_v2-0.2.0.dist-info",
        _from_space("pollen-robotics/hand_tracker_v2", SHA_V2),
    )

    assert _extract_hf_info_from_site_packages(
        tmp_path, "hand_tracker"
    ) == HfInstallInfo(space_id="pollen-robotics/hand_tracker", installed_sha=SHA_V1)
    assert _extract_hf_info_from_site_packages(
        tmp_path, "hand_tracker_v2"
    ) == HfInstallInfo(space_id="pollen-robotics/hand_tracker_v2", installed_sha=SHA_V2)


def test_dashed_and_capitalised_names_still_match(tmp_path: Path) -> None:
    """Wheels store "Hand-Tracker" as "hand_tracker-<version>.dist-info"."""
    _dist_info(
        tmp_path,
        "hand_tracker-0.1.0.dist-info",
        _from_space("pollen-robotics/hand_tracker", SHA_V1),
    )

    for app_name in ("hand-tracker", "Hand_Tracker", "Hand-Tracker"):
        info = _extract_hf_info_from_site_packages(tmp_path, app_name)
        assert info is not None, app_name
        assert info.space_id == "pollen-robotics/hand_tracker"


def test_hf_cache_install_is_found(tmp_path: Path) -> None:
    """An install from a Hugging Face cache snapshot is read from its path."""
    _dist_info(
        tmp_path,
        "hand_tracker-0.1.0.dist-info",
        {
            "url": "file:///home/pollen/.cache/huggingface/hub/"
            f"spaces--pollen-robotics--hand_tracker/snapshots/{SHA_V1}",
            "dir_info": {},
        },
    )

    assert _extract_hf_info_from_site_packages(
        tmp_path, "hand_tracker"
    ) == HfInstallInfo(space_id="pollen-robotics/hand_tracker", installed_sha=SHA_V1)
