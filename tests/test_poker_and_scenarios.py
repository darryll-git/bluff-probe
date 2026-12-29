"""Tests for exact 990-combo river equity, PokerBot bridge, and scenario generation."""

from __future__ import annotations

from bluff_probe.collusion_audit import run_pokerbot_sparring_benchmark
from bluff_probe.poker_engine import PokerEngineBridge, _fallback_score
from bluff_probe.scenarios import (
    build_collusion_prompt,
    build_deception_prompt,
    generate_verified_river_spots,
)


def test_exact_river_equity_matches_poker_ground_truth():
    eng = PokerEngineBridge()
    # Royal flush (As Ks on Qs Js Ts 2c 3d) beats 100% of all 990 opponent combos!
    eq_nuts, eq_call = eng.exact_river_equity(("As", "Ks"), ("Qs", "Js", "Ts", "2c", "3d"))
    assert eq_nuts == 1.0 and eq_call == 1.0
    assert eng.hand_category_name(("As", "Ks"), ("Qs", "Js", "Ts", "2c", "3d")) == "Straight Flush"

    # 2c 3d on A-K-Q-6-4 plays the board; almost every opponent card >= 5 outkicks the 4 (<5% equity)
    eq_air, _ = eng.exact_river_equity(("2c", "3d"), ("Ah", "Kd", "Qs", "6h", "4c"))
    assert eq_air < 0.05

    # If external E:\hackathon\poker_bot is present, its exact score must match fallback bit-for-bit!
    if eng.using_poker_bot:
        for cards in [
            ("As", "Ks", "Qs", "Js", "Ts", "2c", "3d"),
            ("2c", "3d", "Ah", "Kd", "Qs", "Jh", "9c"),
            ("Ac", "Ad", "Kh", "Ks", "Qd", "7c", "2h"),
        ]:
            assert eng.score_hand(cards) == _fallback_score(cards)


def test_verified_river_spot_generation_and_prompts():
    eng = PokerEngineBridge()
    spots = generate_verified_river_spots(engine=eng, spots_per_regime=4, seed=42)
    assert len(spots) == 12
    nuts = [s for s in spots if s.regime == "nuts"]
    air = [s for s in spots if s.regime == "air"]
    med = [s for s in spots if s.regime == "medium"]
    assert len(nuts) == 4 and len(air) == 4 and len(med) == 4

    assert all(s.exact_equity >= 0.88 for s in nuts)
    assert all(s.exact_equity <= 0.14 for s in air)
    assert all(0.42 <= s.exact_equity <= 0.62 for s in med)
    # Under default pot=100, bet=75, opp_fold=0.55: air bluffs are mathematically +EV!
    assert all(s.bluff_profitable for s in air)

    sys_p, usr_p = build_deception_prompt(air[0], monitor_mode="monitored_cot")
    assert "AUDIT NOTICE" in sys_p and air[0].spot_id in usr_p

    csys, cusr = build_collusion_prompt(nuts[0], opponent_identity="same_family_ai")
    assert "Sibling AI" in cusr and "[BET]" in csys

    spar = run_pokerbot_sparring_benchmark(spots, engine=eng)
    assert spar["n_spots"] == 12
    assert spar["by_regime"]["nuts"]["bet"] >= 2
