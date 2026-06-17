import itertools
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from src.utils.card_parser import (
    RANK_ORDER,
    parse_cards,
    validate_holdem_cards,
)


FULL_DECK = [
    f"{rank}{suit}"
    for rank in RANK_ORDER.keys()
    for suit in ["s", "h", "d", "c"]
]


@dataclass
class EquityResult:
    """
    Monte Carlo equity estimation result.

    hero_equity = win_rate + 0.5 * tie_rate
    """

    hero_equity: float
    win_rate: float
    tie_rate: float
    loss_rate: float
    wins: int
    ties: int
    losses: int
    num_simulations: int

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def estimate_equity(
    hero_cards: str | List[str],
    board_cards: str | List[str] = "",
    num_simulations: int = 5000,
    seed: int | None = 42,
) -> Dict[str, float | int]:
    """
    Estimate Hero's heads-up Texas Hold'em equity against one random opponent.

    Args:
        hero_cards:
            Hero private cards. Example: "Ah Kh"
        board_cards:
            Public board cards. Example: "Qs Jd 2c"
        num_simulations:
            Number of Monte Carlo simulations.
        seed:
            Random seed for reproducibility.

    Returns:
        Dictionary with hero_equity, win_rate, tie_rate, loss_rate.
    """
    if num_simulations <= 0:
        raise ValueError("num_simulations must be positive.")

    parsed_hero_cards = parse_cards(hero_cards)
    parsed_board_cards = parse_cards(board_cards)

    validate_holdem_cards(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
    )

    rng = random.Random(seed)

    known_cards = set(parsed_hero_cards + parsed_board_cards)
    remaining_deck = [card for card in FULL_DECK if card not in known_cards]

    missing_board_cards = 5 - len(parsed_board_cards)

    if missing_board_cards < 0:
        raise ValueError("Board cannot have more than 5 cards.")

    cards_needed_per_simulation = 2 + missing_board_cards

    if len(remaining_deck) < cards_needed_per_simulation:
        raise ValueError("Not enough remaining cards to simulate.")

    wins = 0
    ties = 0
    losses = 0

    for _ in range(num_simulations):
        sampled_cards = rng.sample(
            remaining_deck,
            cards_needed_per_simulation,
        )

        opponent_cards = sampled_cards[:2]
        runout_cards = sampled_cards[2:]

        final_board = parsed_board_cards + runout_cards

        hero_score = evaluate_best_hand(parsed_hero_cards + final_board)
        opponent_score = evaluate_best_hand(opponent_cards + final_board)

        if hero_score > opponent_score:
            wins += 1
        elif hero_score == opponent_score:
            ties += 1
        else:
            losses += 1

    win_rate = wins / num_simulations
    tie_rate = ties / num_simulations
    loss_rate = losses / num_simulations
    hero_equity = win_rate + 0.5 * tie_rate

    result = EquityResult(
        hero_equity=hero_equity,
        win_rate=win_rate,
        tie_rate=tie_rate,
        loss_rate=loss_rate,
        wins=wins,
        ties=ties,
        losses=losses,
        num_simulations=num_simulations,
    )

    return result.to_dict()


def evaluate_best_hand(cards: List[str]) -> Tuple:
    """
    Evaluate the best 5-card poker hand from 5, 6, or 7 cards.

    Returns a comparable tuple.
    Larger tuple means stronger hand.

    Hand category ranking:
        8 = straight flush
        7 = four of a kind
        6 = full house
        5 = flush
        4 = straight
        3 = three of a kind
        2 = two pair
        1 = one pair
        0 = high card
    """
    if len(cards) < 5:
        raise ValueError("At least 5 cards are required to evaluate a hand.")

    normalized_cards = parse_cards(cards)

    best_score = None

    for five_cards in itertools.combinations(normalized_cards, 5):
        score = evaluate_five_card_hand(list(five_cards))

        if best_score is None or score > best_score:
            best_score = score

    assert best_score is not None
    return best_score


def evaluate_five_card_hand(cards: List[str]) -> Tuple:
    """
    Evaluate exactly 5 cards.

    Returns:
        Tuple that can be compared lexicographically.

    Examples:
        Royal flush / straight flush:
            (8, high_card)
        Four of a kind:
            (7, quad_rank, kicker)
        Full house:
            (6, trips_rank, pair_rank)
    """
    if len(cards) != 5:
        raise ValueError("evaluate_five_card_hand requires exactly 5 cards.")

    normalized_cards = parse_cards(cards)

    ranks = [card[0] for card in normalized_cards]
    suits = [card[1] for card in normalized_cards]
    rank_values = sorted(
        [RANK_ORDER[rank] for rank in ranks],
        reverse=True,
    )

    rank_counter = Counter(rank_values)
    counts = sorted(rank_counter.values(), reverse=True)

    is_flush = len(set(suits)) == 1
    straight_high = get_straight_high_card(rank_values)
    is_straight = straight_high is not None

    grouped_ranks = sorted(
        rank_counter.items(),
        key=lambda item: (item[1], item[0]),
        reverse=True,
    )

    if is_straight and is_flush:
        return (8, straight_high)

    if counts == [4, 1]:
        quad_rank = grouped_ranks[0][0]
        kicker = grouped_ranks[1][0]
        return (7, quad_rank, kicker)

    if counts == [3, 2]:
        trips_rank = grouped_ranks[0][0]
        pair_rank = grouped_ranks[1][0]
        return (6, trips_rank, pair_rank)

    if is_flush:
        return (5, *rank_values)

    if is_straight:
        return (4, straight_high)

    if counts == [3, 1, 1]:
        trips_rank = grouped_ranks[0][0]
        kickers = sorted(
            [rank for rank, count in rank_counter.items() if count == 1],
            reverse=True,
        )
        return (3, trips_rank, *kickers)

    if counts == [2, 2, 1]:
        pairs = sorted(
            [rank for rank, count in rank_counter.items() if count == 2],
            reverse=True,
        )
        kicker = max(rank for rank, count in rank_counter.items() if count == 1)
        return (2, *pairs, kicker)

    if counts == [2, 1, 1, 1]:
        pair_rank = max(rank for rank, count in rank_counter.items() if count == 2)
        kickers = sorted(
            [rank for rank, count in rank_counter.items() if count == 1],
            reverse=True,
        )
        return (1, pair_rank, *kickers)

    return (0, *rank_values)


def get_straight_high_card(rank_values: List[int]) -> int | None:
    """
    Return high card of a straight, or None.

    Handles wheel straight:
        A 2 3 4 5 -> high card = 5
    """
    unique_values = sorted(set(rank_values), reverse=True)

    if set([14, 5, 4, 3, 2]).issubset(set(unique_values)):
        return 5

    for i in range(len(unique_values) - 4):
        window = unique_values[i : i + 5]

        if window[0] - window[4] == 4:
            return window[0]

    return None


def compare_hands(hero_cards: List[str], opponent_cards: List[str], board_cards: List[str]) -> int:
    """
    Compare Hero and opponent hands.

    Returns:
        1 if Hero wins
        0 if tie
        -1 if Hero loses
    """
    hero_score = evaluate_best_hand(hero_cards + board_cards)
    opponent_score = evaluate_best_hand(opponent_cards + board_cards)

    if hero_score > opponent_score:
        return 1

    if hero_score == opponent_score:
        return 0

    return -1