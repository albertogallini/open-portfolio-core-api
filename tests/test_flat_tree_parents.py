"""A tree with no bucketing must still know where its leaves hang.

Attribution asked for flat - no classification - built leaves whose parent
came back as the empty string, which names no node, so build_snapshot_maps
raised KeyError('') on the first date. oport_api caught it, recorded str() of
it, and returned None, which the suite turned into a 502 reading only
"PERFORMANCE ATTRIBUTION: ''". These pin the parent of every node shape.
"""

import pandas as pd

from oport import fields
from oport.functions import functions_tree as ft


def test_an_unbucketed_leaf_hangs_off_the_root():
    assert ft.get_parent_id("\\AAPL") == fields.TREE_TOP_ROW_ID


def test_the_root_still_has_no_parent():
    assert ft.get_parent_id(fields.TREE_TOP_ROW_ID) is None


def test_a_top_level_bucket_still_points_at_the_root():
    assert ft.get_parent_id("[Technology\\]") == fields.TREE_TOP_ROW_ID


def test_a_bucketed_leaf_still_points_at_its_bucket():
    assert ft.get_parent_id("[Technology\\]\\AAPL") == "[Technology\\]"


def test_a_nested_leaf_still_points_at_its_innermost_bucket():
    assert ft.get_parent_id("[EUR\\ETP\\]\\x") == "[EUR\\ETP\\]"


def test_a_nested_bucket_still_points_one_level_up():
    assert ft.get_parent_id("[EUR\\ETP\\]") == "[EUR\\]"


def test_no_node_claims_the_empty_string_as_a_parent():
    """The empty string is not a node id, so it must never be a parent."""
    for position_id in ("\\AAPL", "[Technology\\]", "[Technology\\]\\AAPL",
                        "[EUR\\ETP\\]\\x", fields.TREE_TOP_ROW_ID):
        assert ft.get_parent_id(position_id) != ""


def test_the_maps_resolve_a_flat_snapshot():
    """What crashed: every parent must be a row the snapshot actually holds."""
    snapshot = pd.DataFrame(
        {fields.FIELD_TREE_POSITION_ID_PVSB: [fields.TREE_TOP_ROW_ID, "\\AAPL", "\\MSFT"]}
    )
    index, parents, children, parent_index = ft.build_snapshot_maps(snapshot)
    assert parent_index["\\AAPL"] == index[fields.TREE_TOP_ROW_ID]
    assert parent_index["\\MSFT"] == index[fields.TREE_TOP_ROW_ID]
    assert sorted(children[fields.TREE_TOP_ROW_ID]) == [index["\\AAPL"], index["\\MSFT"]]
    assert fields.TREE_TOP_ROW_ID not in parent_index, "the root has no parent row"


def test_the_maps_still_resolve_a_bucketed_snapshot():
    snapshot = pd.DataFrame(
        {
            fields.FIELD_TREE_POSITION_ID_PVSB: [
                fields.TREE_TOP_ROW_ID,
                "[Technology\\]",
                "[Technology\\]\\AAPL",
            ]
        }
    )
    index, parents, children, parent_index = ft.build_snapshot_maps(snapshot)
    assert parent_index["[Technology\\]\\AAPL"] == index["[Technology\\]"]
    assert parent_index["[Technology\\]"] == index[fields.TREE_TOP_ROW_ID]
