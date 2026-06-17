import pytest

from src.utils.holdem_state import (
    HoldemStateError,
    create_holdem_state,
    describe_holdem_state,
    normalize_position,
)


def test_create_holdem_state_flop():
    state = create_holdem_state(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        position="btn",
        pot_size=100,
        facing_bet=50,
        stack_size=1000,
    )

    assert state.hero_cards == ["Ah", "Kh"]
    assert state.board_cards == ["Qs", "Jd", "2c"]
    assert state.position == "BTN"
    assert state.street == "flop"
    assert state.pot_size == 100.0
    assert state.facing_bet == 50.0
    assert state.stack_size == 1000.0


def test_create_holdem_state_preflop():
    state = create_holdem_state(
        hero_cards="As Ad",
        board_cards="",
        position="UTG",
        pot_size=3,
        facing_bet=2,
        stack_size=100,
    )

    assert state.street == "preflop"
    assert state.board_cards == []


def test_position_alias():
    assert normalize_position("button") == "BTN"
    assert normalize_position("small blind") == "SB"
    assert normalize_position("big blind") == "BB"
    assert normalize_position("cutoff") == "CO"


def test_invalid_position():
    with pytest.raises(HoldemStateError):
        normalize_position("invalid_position")


def test_street_mismatch():
    with pytest.raises(HoldemStateError):
        create_holdem_state(
            hero_cards="Ah Kh",
            board_cards="Qs Jd 2c",
            position="BTN",
            pot_size=100,
            facing_bet=50,
            stack_size=1000,
            street="turn",
        )


def test_facing_bet_cannot_exceed_stack():
    with pytest.raises(HoldemStateError):
        create_holdem_state(
            hero_cards="Ah Kh",
            board_cards="Qs Jd 2c",
            position="BTN",
            pot_size=100,
            facing_bet=2000,
            stack_size=1000,
        )


def test_describe_holdem_state():
    state = create_holdem_state(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
        position="BTN",
        pot_size=100,
        facing_bet=50,
        stack_size=1000,
    )

    description = describe_holdem_state(state)

    assert "A♥ K♥" in description
    assert "BTN" in description
    assert "flop" in description
    assert "100.00" in description