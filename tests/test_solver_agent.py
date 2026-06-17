from src.agents.solver_agent import (
    SimplifiedHoldemSolverAgent,
    format_action_probabilities,
    get_recommended_action,
    normalize_action_probabilities,
    solve_holdem_spot,
)


def test_normalize_action_probabilities():
    probs = normalize_action_probabilities(
        {
            "fold": 1,
            "check_call": 1,
            "raise_pot": 2,
            "all_in": 0,
        }
    )

    assert set(probs.keys()) == {
        "fold",
        "check_call",
        "raise_pot",
        "all_in",
    }

    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs["raise_pot"] == 0.5


def test_get_recommended_action():
    action = get_recommended_action(
        {
            "fold": 0.1,
            "check_call": 0.6,
            "raise_pot": 0.2,
            "all_in": 0.1,
        }
    )

    assert action == "check_call"


def test_format_action_probabilities():
    text = format_action_probabilities(
        {
            "fold": 0.1,
            "check_call": 0.6,
            "raise_pot": 0.2,
            "all_in": 0.1,
        }
    )

    assert "fold" in text
    assert "check_call" in text
    assert "60.00%" in text


def test_solver_agent_solve_flop_spot():
    solver = SimplifiedHoldemSolverAgent(
        num_simulations=100,
        seed=42,
    )

    result = solver.solve(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        position="BTN",
        pot_size=100,
        facing_bet=50,
        stack_size=1000,
    )

    assert result["recommended_action"] in {
        "fold",
        "check_call",
        "raise_pot",
        "all_in",
    }

    assert set(result["action_probabilities"].keys()) == {
        "fold",
        "check_call",
        "raise_pot",
        "all_in",
    }

    assert abs(sum(result["action_probabilities"].values()) - 1.0) < 1e-9

    assert 0.0 <= result["equity"] <= 1.0
    assert 0.0 <= result["pot_odds"] <= 1.0
    assert "explanation" in result
    assert "GTO-inspired" in result["explanation"]


def test_solve_holdem_spot_convenience_function():
    result = solve_holdem_spot(
        hero_cards="As Ah",
        board_cards="",
        position="BTN",
        pot_size=3,
        facing_bet=2,
        stack_size=100,
        num_simulations=100,
        seed=7,
        villain_range="random",
    )

    assert result["equity"] > 0.6
    assert result["recommended_action"] in {
        "fold",
        "check_call",
        "raise_pot",
        "all_in",
    }

def test_solver_agent_supports_villain_range():
    result = solve_holdem_spot(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        position="BTN",
        pot_size=100,
        facing_bet=50,
        stack_size=1000,
        villain_range="bb_defend",
        num_simulations=100,
        seed=42,
    )

    assert result["villain_range"] == "bb_defend"
    assert result["villain_num_combos"] > 0
    assert 0.0 <= result["equity"] <= 1.0
    assert "villain range" in result["explanation"]