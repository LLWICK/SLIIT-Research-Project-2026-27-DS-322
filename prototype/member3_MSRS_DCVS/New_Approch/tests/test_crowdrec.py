from datetime import date

import pytest

from crowdrec import allocator, config, data, doa, forecasts, model, panel, simulate, store, threshold


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWDREC_DB", str(tmp_path / "t.sqlite3"))


def test_reference_area_uses_only_earlier_seasons():
    area, years = panel.reference_area("leeks", "Maha", 2027)
    assert years == [2024, 2025, 2026]
    assert round(area, 1) == 1126.4
    assert max(panel.reference_area("leeks", "Maha", 2020)[1]) < 2020


def test_limit_prefers_doa_target_then_dcs_average():
    assert model.limit_for("leeks", "Yala", 2027)["hectares"] == 1333
    assert model.limit_for("carrot", "Maha", 2027)["hectares"] == 2001
    assert model.limit_for("tomato", "Maha", 2027)["source"] == "DCS"
    assert model.limit_for("carrot", "Yala", 2027) is None


def test_planting_curve_projects_only_where_it_applies():
    assert doa.projected_total("leeks", "Yala", 772, date(2027, 6, 30))["hectares"] == pytest.approx(1557, abs=1)
    assert doa.projected_total("leeks", "Yala", 100, date(2027, 4, 1)) is None
    assert doa.projected_total("leeks", "Maha", 772, date(2026, 12, 31)) is None


def test_commitments_are_not_added_on_top_of_a_projection():
    total = model.expected_total("leeks", "Yala", 772, date(2027, 6, 30), 100)
    assert total["hectares"] == pytest.approx(1557, abs=1)
    assert model.expected_total("leeks", "Maha", 500, date(2026, 12, 1), 100)["hectares"] == 600


def test_confirming_and_cancelling_updates_headroom():
    def headroom():
        r = model.evaluate("leeks", "Maha", 2027, 1, committed_ha=store.committed("Maha", 2027).get("leeks", 0))
        return r["headroom_ha"]

    before = headroom()
    key = store.add_commitment("demo", "Nuwara Eliya", "leeks", "Maha", 2027, 200)
    assert headroom() == pytest.approx(before - 200)
    assert store.cancel_commitment(key) and not store.cancel_commitment(key)
    assert headroom() == before


def test_crowding_never_raises_the_score():
    for crop in config.CROPS:
        empty = model.evaluate(crop, "Maha", 2027, 1)
        full = model.evaluate(crop, "Maha", 2027, 1, planted_ha=10_000)
        assert full["score"] <= empty["score"] and full["headroom_ha"] < 0


def test_forecasts_are_never_mixed_with_placeholders():
    assert forecasts.outlook("leeks", 12)["week"] == "2025-12-15"
    assert forecasts.outlook("leeks", 12)["lower"] >= 0
    assert model.evaluate("leeks", "Maha", 2027, 1, horizon=12)["forecast_source"].startswith("Component 2")
    assert model.evaluate("cabbage", "Maha", 2027, 1, horizon=12) is None
    assert model.evaluate("cabbage", "Maha", 2027, 1)["forecast_source"].startswith("placeholder")


def test_district_gate():
    assert not model.suitable("leeks", "Colombo", "Maha", 2027)
    assert model.suitable("carrot", "Nuwara Eliya", "Maha", 2027)
    assert "District" not in data.extent("leeks").columns


def test_models_get_a_limit_only_when_they_pass():
    for crop in config.DCS_CROPS:
        for result in threshold.compare(crop):
            assert result["usable"] == (result["limit_ratio"] is not None)


def test_threshold_is_found_when_area_really_drives_price(monkeypatch):
    area = [0.7, 1.3, 0.8, 1.2, 0.9, 1.1] * 4
    frame = panel.pd.DataFrame({"season": ["Maha", "Yala"] * 12, "year": [2000 + i // 2 for i in range(24)], "area_ratio": area})
    frame["price_ratio"] = frame.area_ratio**-2.0
    frame["crash"] = frame.price_ratio < config.CRASH_RATIO
    monkeypatch.setattr(panel, "build", lambda crop: frame)
    threshold.compare.cache_clear()
    chosen = threshold.select("leeks")
    threshold.compare.cache_clear()
    assert chosen and 1.1 < chosen["limit_ratio"] < 1.3


def test_allocator_puts_crops_with_room_first():
    items = [{"crop": "full", "share_of_limit": 1.3, "score": 90}, {"crop": "open", "share_of_limit": 0.5, "score": 20}]
    assert [i["crop"] for i in allocator.order(items)] == ["open", "full"]


def test_simulation_strategies_agree_without_adopters_and_allocator_respects_limits():
    setup = simulate.scenario("Maha", 2027, 12)
    none = [simulate.run_once(setup, s, 0.0, "by habit", True, 1.0, 1)["excess_pct"] for s in simulate.STRATEGIES]
    assert len(set(none)) == 1
    full = simulate.run_once(setup, "dynamic allocator", 1.0, "by habit", True, 0.8, 1)
    assert full["excess_pct"] == pytest.approx(0, abs=0.5)
