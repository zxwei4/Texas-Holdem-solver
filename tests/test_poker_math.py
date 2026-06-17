import pytest

from src.utils.poker_math import (
    PokerMathError,
    calculate_break_even_fold_frequency,
    calculate_call_ev,
    calculate_pot_odds,
    classify_equity_vs_pot_odds,
    estimate_simple_action_bias,
    explain_pot_odds_decision,
)


def test_calculate_pot_odds():
    result = calculate_pot_odds(
        pot_size=100,
        amount_to_call=50,
    )

    assert result["pot_size"] == 100
    assert result["amount_to_call"] == 50
    assert result["final_pot_after_call"] == 150
    assert abs(result["pot_odds"] - 1 / 3) < 1e-9
    assert abs(result["required_equity"] - 1 / 3) < 1e-9


def test_calculate_pot_odds_zero_call():
    result = calculate_pot_odds(
        pot_size=100,
        amount_to_call=0,
    )

    assert result["pot_odds"] == 0.0
    assert result["required_equity"] == 0.0


def test_calculate_call_ev_profitable():
    result = calculate_call_ev(
        equity=0.5,
        pot_size=100,
        amount_to_call=50,
    )

    # 0.5 * 150 - 50 = 25
    assert result["call_ev"] == 25
    assert result["is_profitable_call"] is True
    assert result["equity_edge"] > 0


def test_calculate_call_ev_unprofitable():
    result = calculate_call_ev(
        equity=0.2,
        pot_size=100,
        amount_to_call=50,
    )

    # 0.2 * 150 - 50 = -20
    assert result["call_ev"] == -20
    assert result["is_profitable_call"] is False
    assert result["equity_edge"] < 0


def test_break_even_fold_frequency():
    result = calculate_break_even_fold_frequency(
        risk_amount=50,
        reward_amount=100,
    )

    assert abs(result["break_even_fold_frequency"] - 1 / 3) < 1e-9


def test_classify_equity_vs_pot_odds():
    assert classify_equity_vs_pot_odds(0.50, 0.33) == "clear_call"
    assert classify_equity_vs_pot_odds(0.38, 0.33) == "thin_call"
    assert classify_equity_vs_pot_odds(0.34, 0.33) == "close_decision"
    assert classify_equity_vs_pot_odds(0.25, 0.33) == "fold"


def test_explain_pot_odds_decision():
    explanation = explain_pot_odds_decision(
        equity=0.45,
        pot_size=100,
        amount_to_call=50,
    )

    assert "Hero equity" in explanation
    assert "Pot odds" in explanation
    assert "call EV" in explanation


def test_estimate_simple_action_bias_sums_to_one():
    action_probs = estimate_simple_action_bias(
        equity=0.45,
        pot_size=100,
        amount_to_call=50,
    )

    assert set(action_probs.keys()) == {
        "fold",
        "check_call",
        "raise_pot",
        "all_in",
    }

    assert abs(sum(action_probs.values()) - 1.0) < 1e-9


def test_invalid_negative_pot_size():
    with pytest.raises(PokerMathError):
        calculate_pot_odds(
            pot_size=-100,
            amount_to_call=50,
        )


def test_invalid_probability():
    with pytest.raises(PokerMathError):
        calculate_call_ev(
            equity=1.5,
            pot_size=100,
            amount_to_call=50,
        )