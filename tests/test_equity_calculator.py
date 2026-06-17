from src.utils.equity_calculator import (
    compare_hands,
    estimate_equity,
    evaluate_best_hand,
    evaluate_five_card_hand,
    get_straight_high_card,
)


def test_get_straight_high_card_normal_straight():
    assert get_straight_high_card([14, 13, 12, 11, 10]) == 14
    assert get_straight_high_card([9, 8, 7, 6, 5]) == 9


def test_get_straight_high_card_wheel():
    assert get_straight_high_card([14, 5, 4, 3, 2]) == 5


def test_evaluate_five_card_hand_pair_vs_high_card():
    pair = evaluate_five_card_hand(["Ah", "Ad", "7s", "4c", "2d"])
    high_card = evaluate_five_card_hand(["Ah", "Kd", "7s", "4c", "2d"])

    assert pair > high_card


def test_evaluate_five_card_hand_flush_vs_straight():
    flush = evaluate_five_card_hand(["Ah", "Kh", "9h", "5h", "2h"])
    straight = evaluate_five_card_hand(["9s", "8d", "7h", "6c", "5s"])

    assert flush > straight


def test_evaluate_best_hand_uses_best_five_cards():
    score = evaluate_best_hand(["Ah", "Ad", "Ac", "Ks", "Kd", "2h", "3c"])

    # Full house: Aces full of Kings
    assert score[0] == 6
    assert score[1] == 14
    assert score[2] == 13


def test_compare_hands_hero_wins():
    result = compare_hands(
        hero_cards=["Ah", "Ad"],
        opponent_cards=["Kc", "Kd"],
        board_cards=["2s", "7h", "9d", "Jc", "3s"],
    )

    assert result == 1


def test_estimate_equity_returns_valid_probabilities():
    result = estimate_equity(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        num_simulations=200,
        seed=42,
    )

    assert 0.0 <= result["hero_equity"] <= 1.0
    assert 0.0 <= result["win_rate"] <= 1.0
    assert 0.0 <= result["tie_rate"] <= 1.0
    assert 0.0 <= result["loss_rate"] <= 1.0

    total = result["win_rate"] + result["tie_rate"] + result["loss_rate"]

    assert abs(total - 1.0) < 1e-9
    assert result["num_simulations"] == 200


def test_pocket_aces_preflop_has_high_equity():
    result = estimate_equity(
        hero_cards="As Ah",
        board_cards="",
        num_simulations=500,
        seed=7,
    )

    assert result["hero_equity"] > 0.7