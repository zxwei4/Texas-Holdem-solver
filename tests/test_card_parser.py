import pytest

from src.utils.card_parser import (
    CardParseError,
    normalize_card,
    parse_cards,
    validate_holdem_cards,
    infer_street_from_board,
    pretty_cards,
)


def test_normalize_card():
    assert normalize_card("ah") == "Ah"
    assert normalize_card("AS") == "As"
    assert normalize_card("td") == "Td"


def test_parse_cards_from_string():
    assert parse_cards("Ah Kh") == ["Ah", "Kh"]
    assert parse_cards("Ah,Kh") == ["Ah", "Kh"]


def test_parse_cards_from_list():
    assert parse_cards(["ah", "KH"]) == ["Ah", "Kh"]


def test_duplicate_cards_raise_error():
    with pytest.raises(CardParseError):
        parse_cards("Ah Ah")


def test_invalid_card_raise_error():
    with pytest.raises(CardParseError):
        normalize_card("1x")


def test_validate_holdem_cards():
    validate_holdem_cards(
        hero_cards=["Ah", "Kh"],
        board_cards=["Qs", "Jd", "2c"],
    )


def test_invalid_hero_card_count():
    with pytest.raises(CardParseError):
        validate_holdem_cards(
            hero_cards=["Ah"],
            board_cards=["Qs", "Jd", "2c"],
        )


def test_infer_street_from_board():
    assert infer_street_from_board([]) == "preflop"
    assert infer_street_from_board(["Qs", "Jd", "2c"]) == "flop"
    assert infer_street_from_board(["Qs", "Jd", "2c", "9h"]) == "turn"
    assert infer_street_from_board(["Qs", "Jd", "2c", "9h", "Ad"]) == "river"


def test_pretty_cards():
    assert pretty_cards(["Ah", "Ks"]) == "A♥ K♠"