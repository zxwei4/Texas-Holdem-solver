from src.utils.range_parser import parse_range


def test_parse_pair_range():
    combos = parse_range("AA")

    assert len(combos) == 6


def test_parse_suited_combo():
    combos = parse_range("AKs")

    assert len(combos) == 4


def test_parse_offsuit_combo():
    combos = parse_range("AKo")

    assert len(combos) == 12


def test_parse_unspecified_combo():
    combos = parse_range("AK")

    assert len(combos) == 16


def test_parse_pair_plus_range():
    combos = parse_range("88+")

    # 88,99,TT,JJ,QQ,KK,AA = 7 pairs * 6 combos
    assert len(combos) == 42


def test_parse_ace_suited_plus():
    combos = parse_range("A2s+")

    # A2s through AKs = 12 ranks * 4 suited combos
    assert len(combos) == 48


def test_parse_multiple_tokens():
    combos = parse_range("AA,KK,AKs")

    assert len(combos) == 6 + 6 + 4


def test_parse_with_dead_cards():
    combos = parse_range(
        "AKs",
        dead_cards=["Ah"],
    )

    # AKs = AhKh, AsKs, AdKd, AcKc
    # Ah blocks AhKh
    assert len(combos) == 3


def test_parse_random_range():
    combos = parse_range("random")

    assert len(combos) == 1326


def test_parse_tight_preset():
    combos = parse_range("tight")

    assert len(combos) > 0