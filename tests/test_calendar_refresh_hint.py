"""Last-read time and change summary shown around 「重新读取」."""
import time
from datetime import datetime, timedelta

import pytest

import meetingscribe as ms


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_CALENDAR_CACHE_FILE", tmp_path / "calendar_cache.json")
    ms._calendar_day_cache.clear()
    yield
    ms._calendar_day_cache.clear()


def _ev(start, title):
    return ms.CalendarEvent(title=title, start=start, end="")


def test_fetched_at_none_without_cache():
    assert ms._calendar_fetched_at("2026-12-15") is None


def test_fetched_at_survives_restart_via_disk():
    before = time.time()
    ms._calendar_cache_put("2026-12-15", [_ev("10:00", "A")])
    ms._calendar_day_cache.clear()          # simulate a fresh process
    ts = ms._calendar_fetched_at("2026-12-15")
    assert ts is not None and ts >= before - 1


def test_fmt_fetched_at_minutes_today_date_otherwise():
    now = datetime.now().replace(second=42)
    assert ms._fmt_fetched_at(now.timestamp()) == now.strftime("%H:%M")
    old = now - timedelta(days=2)
    assert ms._fmt_fetched_at(old.timestamp()) == old.strftime("%m-%d %H:%M")
    assert ms._fmt_fetched_at(None) == ""


def test_list_diff_counts_added_and_removed():
    old = [_ev("10:00", "A"), _ev("14:00", "B")]
    new = [_ev("10:00", "A"), _ev("10:45", "A"), _ev("16:00", "C")]
    assert ms._calendar_list_diff(old, new) == (2, 1)
    assert ms._calendar_list_diff(old, list(old)) == (0, 0)


def test_labels_exist_in_both_languages():
    src = open(ms.__file__, encoding="utf-8").read()
    for key in ("cal.menu.refresh_at", "cal.menu.refreshing", "cal.sub.refreshing",
                "cal.refreshed_title", "cal.refreshed_body", "cal.refreshed_changes",
                "cal.refreshed_same", "ctx.cal_reload_at"):
        assert src.count(f'"{key}":') == 2, key
