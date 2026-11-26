"""Unit tests for the premium calculator (B4). Run:  uv run pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shieldbot_rag_assistant.tools import (cancellation_refund, health_premium, life_term_premium,
                                           motor_comprehensive_premium, motor_third_party_premium,
                                           ncb_discount, run_tool, travel_premium)


# ---- the KB's own worked examples / evaluation questions
def test_q04_comprehensive_private_car_8m():
    assert motor_comprehensive_premium("private car", 8_000_000)["total_lkr"] == 220_000


def test_q08_gold_age_35():
    assert health_premium("gold", [{"age": 35}])["annual_total_lkr"] == 55_000


def test_q12_ncb_three_years():
    assert ncb_discount(3)["ncb_discount_percent"] == 30


def test_q15_motor_cancel_after_two_months_refunds_60_percent():
    assert cancellation_refund("motor", 2)["refund_percent"] == 60


def test_q18_japan_needs_worldwide_excl_plan():
    r = travel_premium(region="asia", destination="Japan", trip_days=10)
    assert r["total_lkr"] == 11_800 and any("Japan" in n for n in r["notes"])


def test_life_example_from_table():
    assert life_term_premium(30, False, 10_000_000, 20)["total_lkr"] == 29_000


# ---- rules
def test_minimum_premium_and_not_offered():
    assert motor_comprehensive_premium("car", 500_000)["total_lkr"] == 25_000
    assert motor_comprehensive_premium("motorcycle", 12_000_000)["ok"] is False


def test_band_boundary_is_flagged():
    r = motor_comprehensive_premium("car", 10_000_000)
    assert r["total_lkr"] == 275_000 and any("boundary" in n for n in r["notes"])


def test_ncb_is_capped_at_40():
    assert ncb_discount(9)["ncb_discount_percent"] == 40


def test_health_family_discount_and_monthly_loading():
    fam = health_premium("gold", [{"age": 35}, {"age": 33}, {"age": 8, "dependent_child": True}])
    assert fam["annual_total_lkr"] == 120_600
    m = health_premium("gold", [{"age": 35}], pay_monthly=True)
    assert m["annual_with_monthly_loading_lkr"] == 57_750


def test_life_riders_and_unsupported_age():
    r = life_term_premium(30, False, 10_000_000, 20, 2_000_000, 1_000_000, True, True)
    assert r["total_lkr"] == 29_000 + 3_600 + 600 + 4_500 + 1_160
    assert life_term_premium(33, False, 1_000_000)["ok"] is False


def test_travel_loadings_family_and_limits():
    assert travel_premium("asia", 5, traveller_ages=[70], adventure_addon=True)["total_lkr"] == 8_400
    assert travel_premium("asia", 5, family_plan=True)["total_lkr"] == 12_000
    assert travel_premium("asia", 120)["ok"] is False
    assert travel_premium("asia", 5, traveller_ages=[80])["ok"] is False


def test_cancellation_claim_and_travel():
    assert cancellation_refund("motor", 2, 220_000)["refund_lkr"] == 132_000
    assert cancellation_refund("motor", 2, 220_000, claim_made=True)["refund_lkr"] == 0
    assert cancellation_refund("travel", annual_premium_lkr=7_500, before_departure=True)["refund_lkr"] == 6_500


# ---- safety: tools never raise
def test_run_tool_is_safe():
    assert run_tool("health_premium", "{not json")["ok"] is False
    assert run_tool("ncb_discount", {"wrong": 1})["ok"] is False
    assert run_tool("does_not_exist", {})["ok"] is False
