"""Acceptance: stable outputs and a frozen protocol."""

import json

from pandas.testing import assert_frame_equal

from p02 import paths
from p02.build import build_outputs
from p02.features import build_audit_table, build_features


def test_rebuild_is_byte_identical_and_matches_the_recorded_hashes(source):
    first, second = build_outputs(), build_outputs()
    assert first == second
    assert first["artifacts/manifest.json"] == (paths.ARTIFACTS / "manifest.json").read_bytes()
    assert first["docs/DATA_DICTIONARY.md"] == (paths.DEV_DIR / "docs/DATA_DICTIONARY.md").read_bytes()


def test_row_order_does_not_matter(source, features):
    shuffled = source.sample(frac=1, random_state=1).reset_index(drop=True)
    assert_frame_equal(build_features(shuffled), features)


def test_protocol_matches_the_manifest():
    manifest = json.loads((paths.ARTIFACTS / "manifest.json").read_text())
    assert manifest["protocol_sha256"] == paths.sha256(paths.PROTOCOL.read_bytes())


def test_sensitivity_flag_covers_the_approved_records(source):
    audit = build_audit_table(source)
    assert audit["identical_except_y"].sum() == 58
    assert audit["y_conflict_same_program"].sum() == 79
