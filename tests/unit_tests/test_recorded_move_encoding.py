"""Recorded move JSON loading is independent of the system text encoding."""

import json
from builtins import open as builtin_open
from pathlib import Path
from typing import TextIO

import pytest

from reachy_mini.motion import recorded_move


def test_recorded_moves_reads_utf8_json_with_non_utf8_system_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading a UTF-8 description works even when plain open uses CP1252."""
    description = "Noël, Ïle"
    frame = {
        "head": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "antennas": [0, 0],
    }
    payload = {
        "description": description,
        "time": [0.0, 0.1],
        "set_target_data": [frame, frame],
    }
    (tmp_path / "step.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )

    def open_with_cp1252_default(
        path: Path, mode: str = "r", *, encoding: str | None = None
    ) -> TextIO:
        return builtin_open(path, mode, encoding=encoding or "cp1252")

    monkeypatch.setattr(
        recorded_move, "snapshot_download", lambda *args, **kwargs: str(tmp_path)
    )
    monkeypatch.setattr(recorded_move, "open", open_with_cp1252_default, raising=False)

    library = recorded_move.RecordedMoves("fixture/moves", token=False)

    assert library.get("step").description == description
