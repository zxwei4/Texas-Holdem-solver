from src.utils.strategy_explainer import (
    explain_kuhn_info_set,
    explain_leduc_nashconv,
    explain_holdem_reward,
    get_dominant_action,
)


def test_get_dominant_action():
    action, prob = get_dominant_action(
        {
            "pass/check/fold": 0.25,
            "bet/call": 0.75,
        }
    )

    assert action == "bet/call"
    assert prob == 0.75


def test_explain_kuhn_info_set():
    explanation = explain_kuhn_info_set(
        "K|p",
        {
            "pass/check/fold": 0.2,
            "bet/call": 0.8,
        },
    )

    assert "K" in explanation
    assert "bet/call" in explanation
    assert "strongest" in explanation


def test_explain_leduc_nashconv():
    explanation = explain_leduc_nashconv(0.1)

    assert "NashConv" in explanation
    assert "equilibrium" in explanation


def test_explain_holdem_reward():
    explanation = explain_holdem_reward(0.12)

    assert "average payoff" in explanation
    assert "random baseline" in explanation