from crowdrec import config, data, model, panel, store, threshold


def test_reference_area_uses_only_earlier_seasons():
    area, years = panel.reference_area("leeks", "Maha", 2027)
    assert years == [2024, 2025, 2026]
    assert round(area, 1) == 1126.4
    assert max(panel.reference_area("leeks", "Maha", 2020)[1]) < 2020


def test_planted_area_starts_at_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWDREC_DB", str(tmp_path / "t.sqlite3"))
    assert set(store.planted("Maha", 2027).values()) == {0.0}
    store.set_planted("leeks", "Maha", 2027, 500)
    assert store.planted("Maha", 2027)["leeks"] == 500
    assert store.planted("Maha", 2028)["leeks"] == 0


def test_crowding_never_raises_the_score():
    for crop in ["leeks", "tomato", "cabbage"]:
        empty = model.evaluate(crop, "Maha", 2027, 0, 1)
        full = model.evaluate(crop, "Maha", 2027, 10_000, 1)
        assert full["score"] <= empty["score"]
        assert full["headroom_ha"] < 0


def test_unsupported_crops_are_reported_not_scored():
    result = model.recommend("Nuwara Eliya", "Maha", 2027, 1, {})
    assert "carrot" in result["excluded"]
    assert all(item["crop"] != "carrot" for item in result["ranked"])


def test_district_without_history_fails_the_gate():
    assert not model.suitable("leeks", "Colombo", "Maha", 2027)
    assert "District" not in data.extent("leeks").columns
    assert model.suitable("leeks", "Nuwara Eliya", "Maha", 2027)


def test_models_get_a_limit_only_when_they_pass(monkeypatch):
    for crop in config.CROPS:
        for result in threshold.compare(crop):
            assert result["usable"] == (result["limit_ratio"] is not None)
            if result["usable"]:
                assert result["skill"] >= config.MIN_SKILL


def test_threshold_is_found_when_area_really_drives_price(monkeypatch):
    area = [0.7, 1.3, 0.8, 1.2, 0.9, 1.1] * 4
    frame = panel.pd.DataFrame({"season": ["Maha", "Yala"] * 12, "year": [2000 + i // 2 for i in range(24)], "area_ratio": area})
    frame["price_ratio"] = frame.area_ratio ** -2.0
    frame["crash"] = frame.price_ratio < config.CRASH_RATIO
    monkeypatch.setattr(panel, "build", lambda crop: frame)
    threshold.compare.cache_clear()
    chosen = threshold.select("leeks")
    threshold.compare.cache_clear()
    assert chosen and 1.1 < chosen["limit_ratio"] < 1.3
