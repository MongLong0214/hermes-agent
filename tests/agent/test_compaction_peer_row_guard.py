"""A compaction summary never folds into a canonical peer row; the standalone row it becomes instead keeps
v1.0.8's timestamp anchoring and data_use carry."""

from types import SimpleNamespace
from unittest.mock import patch

from agent.canonical_peer import PEER_DISPLAY_KIND, PEER_METADATA_KEY, new_peer_metadata, peer_metadata
from agent.message_metadata import stamp_data_use

_SUMMARY = "SUMMARY OF THE COMPACTED TURNS"


def _compressor():
    from agent.context_compressor import ContextCompressor

    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=2,
                                 protect_last_n=2, quiet_mode=True)


def _peer_row(body: str) -> dict:
    meta = new_peer_metadata(binding="canonical", author_id="author", channel_id="channel",
                             event_id="event-1", receipt="canonical-receipt:event-1")
    return {"role": "user", "content": body, "display_kind": PEER_DISPLAY_KIND,
            "display_metadata": {PEER_METADATA_KEY: meta}, "timestamp": 140.0}


def _assemble(tail_first: dict) -> list[dict]:
    summarized = {"role": "user", "content": "owner two", "timestamp": 120.0}
    stamp_data_use(summarized, ["no_training"])
    messages = [
        {"role": "user", "content": "owner one", "timestamp": 100.0},
        {"role": "assistant", "content": "a1", "timestamp": 110.0},
        summarized,
        {"role": "assistant", "content": "a2", "timestamp": 130.0},
        tail_first,
        {"role": "assistant", "content": "answer", "timestamp": 150.0},
    ]
    return _compressor()._assemble_compressed(
        messages, 2, 4, SimpleNamespace(tail_start=4, summary_indices=set()), _SUMMARY)


def test_the_summary_stays_a_standalone_row_before_a_peer_opening_row():
    peer = _peer_row("peer body")
    expected_meta = dict(peer["display_metadata"])
    compressed = _assemble(peer)
    [summary_row] = [m for m in compressed if _SUMMARY in str(m.get("content"))]
    [peer_out] = [m for m in compressed if m.get("display_kind") == PEER_DISPLAY_KIND]
    assert summary_row is not peer_out
    assert peer_out["content"] == "peer body" and _SUMMARY not in str(peer_out["content"])
    assert peer_out["display_metadata"][PEER_METADATA_KEY] == expected_meta[PEER_METADATA_KEY]
    assert peer_metadata(peer_out) is not None  # still a valid peer row
    # v1.0.8: the standalone summary is anchored to the summarized span and carries its data_use.
    assert summary_row["timestamp"] == 130.0
    assert summary_row["data_use"] == ["no_training"]
    assert compressed.index(summary_row) < compressed.index(peer_out)


def test_an_ordinary_user_row_in_the_same_place_still_takes_the_summary():
    compressed = _assemble({"role": "user", "content": "owner three", "timestamp": 140.0})
    [carrier] = [m for m in compressed if _SUMMARY in str(m.get("content"))]
    assert "owner three" in str(carrier["content"])  # merged into the first tail row, as upstream does
    assert carrier["data_use"] == ["no_training"]
