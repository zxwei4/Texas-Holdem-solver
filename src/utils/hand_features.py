from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Set

from src.utils.card_parser import (
    RANK_ORDER,
    card_rank_value,
    card_suit,
    infer_street_from_board,
    parse_cards,
    validate_holdem_cards,
)
from src.utils.equity_calculator import evaluate_best_hand, get_straight_high_card


HAND_CATEGORY_NAMES = {
    8: "straight_flush",
    7: "four_of_a_kind",
    6: "full_house",
    5: "flush",
    4: "straight",
    3: "three_of_a_kind",
    2: "two_pair",
    1: "one_pair",
    0: "high_card",
}


@dataclass
class HandFeatures:
    hero_cards: List[str]
    board_cards: List[str]
    street: str
    best_hand_category: str
    made_hand: str
    draws: List[str]
    board_texture: str
    overcards_count: int
    hand_class: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def analyze_hand_features(
    hero_cards: str | List[str],
    board_cards: str | List[str] = "",
) -> Dict[str, Any]:
    """
    Analyze made hand, draws, overcards, and board texture.

    Examples:
        Ah Kh on Qs Jd 2c:
            made_hand = high_card
            draws = ["gutshot_straight_draw", "two_overcards"]
            board_texture = dynamic

        As Ah on Qs Jd 2c:
            made_hand = overpair
    """
    parsed_hero_cards = parse_cards(hero_cards)
    parsed_board_cards = parse_cards(board_cards)

    validate_holdem_cards(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
    )

    street = infer_street_from_board(parsed_board_cards)

    if street == "preflop":
        return analyze_preflop_features(parsed_hero_cards).to_dict()

    best_score = evaluate_best_hand(parsed_hero_cards + parsed_board_cards)
    best_category_id = int(best_score[0])
    best_hand_category = HAND_CATEGORY_NAMES[best_category_id]

    made_hand = classify_made_hand(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
        best_score=best_score,
    )

    draws = detect_draws(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
        best_hand_category=best_hand_category,
    )

    overcards_count = count_overcards(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
    )

    if overcards_count == 2 and "two_overcards" not in draws:
        draws.append("two_overcards")
    elif overcards_count == 1 and "one_overcard" not in draws:
        draws.append("one_overcard")

    board_texture = classify_board_texture(parsed_board_cards)

    hand_class = classify_hand_class(
        made_hand=made_hand,
        draws=draws,
        board_texture=board_texture,
    )

    result = HandFeatures(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
        street=street,
        best_hand_category=best_hand_category,
        made_hand=made_hand,
        draws=draws,
        board_texture=board_texture,
        overcards_count=overcards_count,
        hand_class=hand_class,
    )

    return result.to_dict()


def analyze_preflop_features(hero_cards: List[str]) -> HandFeatures:
    """
    Analyze preflop hand features.
    """
    c1, c2 = hero_cards

    r1 = c1[0]
    r2 = c2[0]

    v1 = card_rank_value(c1)
    v2 = card_rank_value(c2)

    suited = card_suit(c1) == card_suit(c2)
    gap = abs(v1 - v2)

    draws: List[str] = []

    if r1 == r2:
        made_hand = "pocket_pair"
        best_hand_category = "pocket_pair"

        if v1 >= 11:
            hand_class = "premium_pair"
        elif v1 >= 8:
            hand_class = "medium_pair"
        else:
            hand_class = "small_pair"

    else:
        made_hand = "unpaired"
        best_hand_category = "high_card"

        high_card = max(v1, v2)

        if suited:
            draws.append("suited")

        if gap == 1:
            draws.append("connector")
        elif gap == 2:
            draws.append("one_gap_connector")

        if high_card >= 14 and min(v1, v2) >= 10:
            hand_class = "premium_broadway"
        elif high_card >= 13 and min(v1, v2) >= 10:
            hand_class = "broadway"
        elif suited and gap <= 2:
            hand_class = "suited_connector"
        else:
            hand_class = "unpaired_preflop_hand"

    return HandFeatures(
        hero_cards=hero_cards,
        board_cards=[],
        street="preflop",
        best_hand_category=best_hand_category,
        made_hand=made_hand,
        draws=draws,
        board_texture="preflop",
        overcards_count=0,
        hand_class=hand_class,
    )


def classify_made_hand(
    hero_cards: List[str],
    board_cards: List[str],
    best_score: tuple,
) -> str:
    """
    Classify made hand into poker-readable labels.
    """
    category = int(best_score[0])
    base_category = HAND_CATEGORY_NAMES[category]

    if category >= 4:
        return base_category

    hero_ranks = [card_rank_value(card) for card in hero_cards]
    board_ranks = [card_rank_value(card) for card in board_cards]
    all_ranks = hero_ranks + board_ranks

    hero_counter = Counter(hero_ranks)
    board_counter = Counter(board_ranks)
    all_counter = Counter(all_ranks)

    board_unique_sorted = sorted(set(board_ranks), reverse=True)

    if category == 3:
        trips_rank = best_score[1]

        if hero_counter[trips_rank] == 2 and board_counter[trips_rank] == 1:
            return "set"

        if hero_counter[trips_rank] == 1 and board_counter[trips_rank] == 2:
            return "trips"

        return "three_of_a_kind"

    if category == 2:
        return "two_pair"

    if category == 1:
        pair_rank = best_score[1]

        if len(set(hero_ranks)) == 1:
            if pair_rank > max(board_ranks):
                return "overpair"

            return "pocket_pair_below_top_card"

        if not board_unique_sorted:
            return "one_pair"

        top_board_rank = board_unique_sorted[0]
        bottom_board_rank = board_unique_sorted[-1]

        if pair_rank == top_board_rank:
            return "top_pair"

        if pair_rank == bottom_board_rank:
            return "bottom_pair"

        return "middle_pair"

    if any(count >= 2 for count in all_counter.values()):
        return base_category

    return "high_card"


def detect_draws(
    hero_cards: List[str],
    board_cards: List[str],
    best_hand_category: str,
) -> List[str]:
    """
    Detect major postflop draws.
    """
    draws: List[str] = []

    if len(board_cards) >= 5:
        return draws

    if best_hand_category not in {"flush", "straight_flush"}:
        flush_draw_type = detect_flush_draw(hero_cards, board_cards)

        if flush_draw_type:
            draws.append(flush_draw_type)

    if best_hand_category not in {"straight", "straight_flush"}:
        straight_draw_type = detect_straight_draw(hero_cards, board_cards)

        if straight_draw_type:
            draws.append(straight_draw_type)

    return draws


def detect_flush_draw(hero_cards: List[str], board_cards: List[str]) -> str | None:
    """
    Detect flush draw and backdoor flush draw.
    """
    all_cards = hero_cards + board_cards
    suit_counter = Counter(card_suit(card) for card in all_cards)

    max_suit_count = max(suit_counter.values())

    if max_suit_count >= 4:
        return "flush_draw"

    if len(board_cards) == 3 and max_suit_count == 3:
        return "backdoor_flush_draw"

    return None


def detect_straight_draw(hero_cards: List[str], board_cards: List[str]) -> str | None:
    """
    Detect open-ended or gutshot straight draw.

    This uses rank outs:
        - 2 or more completing ranks => open_ended_straight_draw
        - 1 completing rank => gutshot_straight_draw

    It is simplified, but good enough for solver explanation.
    """
    rank_values = sorted(
        set(card_rank_value(card) for card in hero_cards + board_cards),
        reverse=True,
    )

    if get_straight_high_card(rank_values) is not None:
        return None

    completing_ranks = get_straight_completing_ranks(rank_values)

    if len(completing_ranks) >= 2:
        return "open_ended_straight_draw"

    if len(completing_ranks) == 1:
        return "gutshot_straight_draw"

    return None


def get_straight_completing_ranks(rank_values: List[int]) -> Set[int]:
    """
    Return rank values that would complete a straight.
    """
    rank_set = set(rank_values)
    completing_ranks: Set[int] = set()

    for candidate in range(2, 15):
        candidate_set = rank_set | {candidate}

        if get_straight_high_card(list(candidate_set)) is not None:
            completing_ranks.add(candidate)

    return completing_ranks


def count_overcards(hero_cards: List[str], board_cards: List[str]) -> int:
    """
    Count hero cards that are higher than every board card.
    """
    if not board_cards:
        return 0

    highest_board_rank = max(card_rank_value(card) for card in board_cards)

    return sum(
        1
        for card in hero_cards
        if card_rank_value(card) > highest_board_rank
    )


def classify_board_texture(board_cards: List[str]) -> str:
    """
    Classify board texture.

    Returns:
        preflop
        dry
        static
        dynamic
        wet
        paired
    """
    if not board_cards:
        return "preflop"

    board_ranks = [card_rank_value(card) for card in board_cards]
    board_suits = [card_suit(card) for card in board_cards]

    rank_counter = Counter(board_ranks)
    suit_counter = Counter(board_suits)

    is_paired = any(count >= 2 for count in rank_counter.values())
    max_suit_count = max(suit_counter.values())

    connectedness_score = calculate_board_connectedness(board_ranks)

    has_flush_pressure = max_suit_count >= 3
    has_two_tone_pressure = len(board_cards) == 3 and max_suit_count == 2
    has_straight_pressure = connectedness_score >= 2

    if is_paired and (has_flush_pressure or has_straight_pressure):
        return "wet_paired"

    if has_flush_pressure and has_straight_pressure:
        return "wet"

    if has_flush_pressure or has_straight_pressure:
        return "dynamic"

    if is_paired:
        return "paired"

    if has_two_tone_pressure:
        return "dynamic"

    return "dry"


def calculate_board_connectedness(board_ranks: List[int]) -> int:
    """
    Simple board connectedness score.

    Higher means more straight interaction.
    """
    unique_ranks = sorted(set(board_ranks))

    score = 0

    for i in range(len(unique_ranks)):
        for j in range(i + 1, len(unique_ranks)):
            gap = abs(unique_ranks[j] - unique_ranks[i])

            if gap == 1:
                score += 2
            elif gap == 2:
                score += 1

    return score


def classify_hand_class(
    made_hand: str,
    draws: List[str],
    board_texture: str,
) -> str:
    """
    Produce high-level solver hand class.
    """
    strong_made_hands = {
        "straight_flush",
        "four_of_a_kind",
        "full_house",
        "flush",
        "straight",
        "set",
        "trips",
        "two_pair",
        "overpair",
    }

    medium_made_hands = {
        "top_pair",
        "middle_pair",
        "pocket_pair_below_top_card",
    }

    strong_draws = {
        "flush_draw",
        "open_ended_straight_draw",
    }

    weak_draws = {
        "gutshot_straight_draw",
        "backdoor_flush_draw",
        "two_overcards",
        "one_overcard",
    }

    draw_set = set(draws)

    if made_hand in strong_made_hands and draw_set & strong_draws:
        return "strong_made_hand_with_draw"

    if made_hand in strong_made_hands:
        return "strong_made_hand"

    if made_hand in medium_made_hands and draw_set:
        return "medium_made_hand_with_draw"

    if made_hand in medium_made_hands:
        return "medium_made_hand"

    if draw_set & strong_draws:
        return "strong_draw"

    if draw_set & weak_draws:
        return "weak_draw_or_overcards"

    if board_texture in {"wet", "dynamic", "wet_paired"}:
        return "weak_hand_on_dynamic_board"

    return "weak_made_hand_or_air"


def format_hand_features(features: Dict[str, Any]) -> str:
    """
    Convert hand features into explanation text.
    """
    made_hand = features.get("made_hand", "unknown")
    draws = features.get("draws", [])
    board_texture = features.get("board_texture", "unknown")
    hand_class = features.get("hand_class", "unknown")

    if draws:
        draws_text = ", ".join(draws)
    else:
        draws_text = "no major draws"

    return (
        f"Hand features: made hand = `{made_hand}`, "
        f"draws = `{draws_text}`, "
        f"board texture = `{board_texture}`, "
        f"hand class = `{hand_class}`."
    )