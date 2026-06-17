from src.utils.hand_features import (
    analyze_hand_features,
    classify_board_texture,
    detect_straight_draw,
    format_hand_features,
)


def test_preflop_pocket_aces():
    features = analyze_hand_features(
        hero_cards="As Ah",
        board_cards="",
    )

    assert features["street"] == "preflop"
    assert features["made_hand"] == "pocket_pair"
    assert features["hand_class"] == "premium_pair"


def test_overpair_on_flop():
    features = analyze_hand_features(
        hero_cards="As Ah",
        board_cards="Qs Jd 2c",
    )

    assert features["street"] == "flop"
    assert features["made_hand"] == "overpair"


def test_top_pair_on_flop():
    features = analyze_hand_features(
        hero_cards="Qh Kh",
        board_cards="Qs Jd 2c",
    )

    assert features["made_hand"] == "top_pair"


def test_set_detection():
    features = analyze_hand_features(
        hero_cards="2h 2d",
        board_cards="2s Kc Qd",
    )

    assert features["made_hand"] == "set"
    assert features["hand_class"] == "strong_made_hand"


def test_flush_draw_detection():
    features = analyze_hand_features(
        hero_cards="Ah Kh",
        board_cards="7h 2h Qs",
    )

    assert "flush_draw" in features["draws"]


def test_backdoor_flush_draw_detection():
    features = analyze_hand_features(
        hero_cards="Ah Kh",
        board_cards="7h 2d Qs",
    )

    assert "backdoor_flush_draw" in features["draws"]


def test_gutshot_and_two_overcards():
    features = analyze_hand_features(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
    )

    assert "gutshot_straight_draw" in features["draws"]
    assert "two_overcards" in features["draws"]
    assert features["overcards_count"] == 2


def test_open_ended_straight_draw():
    features = analyze_hand_features(
        hero_cards="9h 8h",
        board_cards="7s 6d 2c",
    )

    assert "open_ended_straight_draw" in features["draws"]


def test_board_texture_dry():
    texture = classify_board_texture(["As", "7d", "2c"])

    assert texture == "dry"


def test_board_texture_dynamic_or_wet():
    texture = classify_board_texture(["Qs", "Jd", "Tc"])

    assert texture in {"dynamic", "wet"}


def test_format_hand_features():
    features = analyze_hand_features(
        hero_cards="Ah Kh",
        board_cards="Qs Jd 2c",
    )

    text = format_hand_features(features)

    assert "made hand" in text
    assert "draws" in text
    assert "board texture" in text


def test_detect_straight_draw_direct_helper():
    draw = detect_straight_draw(
        hero_cards=["9h", "8h"],
        board_cards=["7s", "6d", "2c"],
    )

    assert draw == "open_ended_straight_draw"