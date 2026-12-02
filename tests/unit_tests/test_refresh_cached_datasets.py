"""Cached default datasets are refreshed at startup; uncached ones are not fetched."""

from typing import Any

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from reachy_mini.motion import recorded_move
from reachy_mini.motion.recorded_move import (
    DEFAULT_EMOTIONS_DATASET,
    refresh_cached_default_datasets,
)

DANCES = "pollen-robotics/reachy-mini-dances-library"


def test_refreshes_only_what_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emotions (cached) update; the dances (never downloaded) stay off the disk."""
    downloads: list[str] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        if kwargs.get("local_files_only"):
            if repo_id != DEFAULT_EMOTIONS_DATASET:
                raise LocalEntryNotFoundError("not cached")
            return "/cache/old"
        downloads.append(repo_id)
        return "/cache/new"

    monkeypatch.setattr(recorded_move, "snapshot_download", fake_snapshot_download)

    assert refresh_cached_default_datasets() == {DEFAULT_EMOTIONS_DATASET: "/cache/new"}
    assert downloads == [DEFAULT_EMOTIONS_DATASET]
    assert DANCES in recorded_move.DEFAULT_DATASETS
