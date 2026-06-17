import random
from dataclasses import asdict, dataclass
from typing import Dict, List

from src.utils.card_parser import parse_cards, validate_holdem_cards
from src.utils.equity_calculator import FULL_DECK, evaluate_best_hand
from src.utils.range_parser import Combo, parse_range


@dataclass
class RangeEquityResult:
    hero_equity: float
    win_rate: float
    tie_rate: float
    loss_rate: float
    wins: int
    ties: int
    losses: int
    num_simulations: int
    villain_range: str
    villain_num_combos: int

    def to_dict(self) -> Dict[str, float | int | str]:
        return asdict(self)


def estimate_equity_vs_range(
    hero_cards: str | List[str],
    board_cards: str | List[str] = "",
    villain_range: str = "random",
    num_simulations: int = 5000,
    seed: int | None = 42,
) -> Dict[str, float | int | str]:
    """
    Estimate Hero's heads-up equity against a villain range.

    Args:
        hero_cards:
            Hero private cards, e.g. "Ah Kh"
        board_cards:
            Public board cards, e.g. "Qs Jd 2c"
        villain_range:
            Range string or preset name.
            Examples:
                "random"
                "tight"
                "bb_defend"
                "AA,KK,QQ,AKs,AQo"
        num_simulations:
            Number of Monte Carlo simulations.
        seed:
            Random seed.

    Returns:
        Dict containing equity, win/tie/loss rates, and villain combo count.
    """
    if num_simulations <= 0:
        raise ValueError("num_simulations must be positive.")

    parsed_hero_cards = parse_cards(hero_cards)
    parsed_board_cards = parse_cards(board_cards)

    validate_holdem_cards(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
    )

    dead_cards = parsed_hero_cards + parsed_board_cards

    villain_combos = parse_range(
        villain_range,
        dead_cards=dead_cards,
    )

    if not villain_combos:
        raise ValueError(
            f"Villain range `{villain_range}` has no valid combos after card removal."
        )

    rng = random.Random(seed)

    wins = 0
    ties = 0
    losses = 0

    missing_board_cards = 5 - len(parsed_board_cards)

    known_cards = set(parsed_hero_cards + parsed_board_cards)

    for _ in range(num_simulations):
        villain_cards = sample_villain_combo(
            villain_combos=villain_combos,
            rng=rng,
        )

        used_cards = set(parsed_hero_cards + parsed_board_cards + list(villain_cards))

        remaining_deck = [
            card
            for card in FULL_DECK
            if card not in used_cards and card not in known_cards
        ]

        runout_cards = rng.sample(
            remaining_deck,
            missing_board_cards,
        )

        final_board = parsed_board_cards + runout_cards

        hero_score = evaluate_best_hand(parsed_hero_cards + final_board)
        villain_score = evaluate_best_hand(list(villain_cards) + final_board)

        if hero_score > villain_score:
            wins += 1
        elif hero_score == villain_score:
            ties += 1
        else:
            losses += 1

    win_rate = wins / num_simulations
    tie_rate = ties / num_simulations
    loss_rate = losses / num_simulations
    hero_equity = win_rate + 0.5 * tie_rate

    result = RangeEquityResult(
        hero_equity=hero_equity,
        win_rate=win_rate,
        tie_rate=tie_rate,
        loss_rate=loss_rate,
        wins=wins,
        ties=ties,
        losses=losses,
        num_simulations=num_simulations,
        villain_range=villain_range,
        villain_num_combos=len(villain_combos),
    )

    return result.to_dict()


def sample_villain_combo(
    villain_combos: List[Combo],
    rng: random.Random,
) -> Combo:
    return rng.choice(villain_combos)