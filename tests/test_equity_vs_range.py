from src.utils.equity_vs_range import estimate_equity_vs_range


def test_estimate_equity_vs_tight_range():
    result = estimate_equity_vs_range(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        villain_range="tight",
        num_simulations=200,
        seed=42,
    )

    assert 0.0 <= result["hero_equity"] <= 1.0
    assert 0.0 <= result["win_rate"] <= 1.0
    assert 0.0 <= result["tie_rate"] <= 1.0
    assert 0.0 <= result["loss_rate"] <= 1.0
    assert result["villain_num_combos"] > 0
    assert result["num_simulations"] == 200


def test_pocket_aces_vs_random_high_equity():
    result = estimate_equity_vs_range(
        hero_cards="As Ah",
        board_cards="",
        villain_range="random",
        num_simulations=300,
        seed=7,
    )

    assert result["hero_equity"] > 0.70


def test_equity_vs_custom_range():
    result = estimate_equity_vs_range(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        villain_range="AA,KK,QQ,JJ,TT,AKs,AQs,KQs,AKo,AQo",
        num_simulations=200,
        seed=42,
    )

    assert result["villain_num_combos"] > 0
    assert 0.0 <= result["hero_equity"] <= 1.0