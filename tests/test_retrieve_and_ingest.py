"""Unit tests for query-filter parsing and the ingest transforms (no model needed)."""

import zipfile

from src.config import get_settings
from src.ingest import COLUMNS, build_snapshot, record_to_document
from src.retrieve import Filters, parse_filters

# ----------------------------------------------------------------- filter parsing

def test_parse_single_year_and_make_alias():
    f = parse_filters("Any brake recalls on my 2021 Chevy Silverado?")
    assert f.makes == ["CHEVROLET"] and (f.year_min, f.year_max) == (2021, 2021)


def test_parse_year_range_with_en_dash():
    f = parse_filters("recalls for 2020–2022 midsize SUVs")
    assert (f.year_min, f.year_max) == (2020, 2022)


def test_parse_multiple_makes_and_no_year():
    f = parse_filters("compare GMC and Cadillac airbag recalls")
    assert f.makes == ["CADILLAC", "GMC"] and f.year_min is None


def test_parse_flags_out_of_scope_make():
    assert parse_filters("2021 Hyundai Tucson").unsupported_makes == ["hyundai"]


def test_filters_match_any_model_year_in_range():
    rec = {"makes": ["FORD"], "model_years": [2019, 2020]}
    assert Filters(makes=["FORD"], year_min=2020, year_max=2022).matches(rec)
    assert not Filters(year_min=2021).matches(rec)
    assert not Filters(makes=["TOYOTA"]).matches(rec)


# ----------------------------------------------------------------- ingest

def _row(**kw) -> str:
    base = dict.fromkeys(COLUMNS, "")
    base.update(RCLTYPECD="V", POTAFF="100", RCDATE="20210115")
    base.update(kw)
    return "\t".join(base[c] for c in COLUMNS)


def test_build_snapshot_merges_rows_and_filters(tmp_path):
    lines = [
        _row(CAMPNO="21V001000", MAKETXT="FORD", MODELTXT="EXPLORER", YEARTXT="2020", COMPNAME="BRAKES", DESC_DEFECT="Hose  may   leak."),
        _row(CAMPNO="21V001000", MAKETXT="FORD", MODELTXT="EXPLORER", YEARTXT="2021", COMPNAME="BRAKES"),
        _row(CAMPNO="21V001000", MAKETXT="FORD", MODELTXT="EXPEDITION", YEARTXT="2021", COMPNAME="BRAKES"),
        _row(CAMPNO="21V002000", MAKETXT="KIA", MODELTXT="SOUL", YEARTXT="2021"),          # make filtered out
        _row(CAMPNO="21V003000", MAKETXT="FORD", MODELTXT="F-150", YEARTXT="2012"),        # year filtered out
        _row(CAMPNO="21T004000", MAKETXT="FORD", MODELTXT="TIRE", YEARTXT="2021", RCLTYPECD="T"),  # not a vehicle
    ]
    zpath = tmp_path / "raw.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("FLAT.txt", "\n".join(lines))

    records = build_snapshot(get_settings(raw_zip=zpath))
    assert [r["campaign_id"] for r in records] == ["21V001000"]
    r = records[0]
    assert r["model_years"] == [2020, 2021]
    assert {v["model"] for v in r["vehicles"]} == {"EXPLORER", "EXPEDITION"}
    assert r["summary"] == "Hose may leak."  # whitespace collapsed
    assert r["report_date"] == "2021-01-15"


def test_record_to_document_puts_id_and_vehicles_first():
    rec = {
        "campaign_id": "21V001000", "components": ["BRAKES"], "summary": "S.", "consequence": "C.", "remedy": "R.",
        "vehicles": [{"make": "FORD", "model": "EXPLORER", "years": [2020, 2021]}],
    }
    doc = record_to_document(rec)
    assert doc.startswith("Recall 21V001000. Vehicles: Ford Explorer (2020-2021).")
    assert doc.endswith("Remedy: R.")
