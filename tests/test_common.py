from cluvi.core.common import json_object, normalize_prediction


def test_parse():
    parsed = json_object('{"group6":"damage","defect":"tear_hole","visibility":"localized"}')
    assert normalize_prediction(parsed)["defect"] == "tear_hole"


def test_invalid_pair():
    assert normalize_prediction({"group6":"damage", "defect":"malfunction"})["defect"] is None


def test_reject_non_json_prefix():
    assert json_object('prefix {"group6":"damage"}') is None
