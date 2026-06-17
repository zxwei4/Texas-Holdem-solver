from typing import List, Tuple

import pandas as pd

from src.utils.card_parser import parse_cards
from src.utils.equity_vs_range import estimate_equity_vs_range
from src.utils.range_parser import Combo, parse_range


RANKS = ["A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2"]


def get_starting_hand_label(row_rank: str, col_rank: str) -> str:
    if row_rank == col_rank:
        return f"{row_rank}{col_rank}"

    row_index = RANKS.index(row_rank)
    col_index = RANKS.index(col_rank)

    if row_index < col_index:
        return f"{row_rank}{col_rank}s"

    return f"{col_rank}{row_rank}o"


def choose_representative_combo(
    hand_label: str,
    board_cards: str | List[str],
) -> Combo | None:
    dead_cards = parse_cards(board_cards)
    combos = parse_range(hand_label, dead_cards=dead_cards)

    if not combos:
        return None

    return combos[0]


def generate_range_equity_matrix(
    board_cards: str | List[str],
    villain_range: str,
    num_simulations_per_hand: int = 100,
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Generate 13x13 starting hand equity matrix.

    Rows/columns:
        diagonal = pairs
        upper triangle = suited hands
        lower triangle = offsuit hands
    """
    matrix = pd.DataFrame(index=RANKS, columns=RANKS, dtype=float)

    for row_rank in RANKS:
        for col_rank in RANKS:
            hand_label = get_starting_hand_label(row_rank, col_rank)
            combo = choose_representative_combo(hand_label, board_cards)

            if combo is None:
                matrix.loc[row_rank, col_rank] = None
                continue

            try:
                result = estimate_equity_vs_range(
                    hero_cards=list(combo),
                    board_cards=board_cards,
                    villain_range=villain_range,
                    num_simulations=num_simulations_per_hand,
                    seed=seed,
                )

                matrix.loc[row_rank, col_rank] = float(result["hero_equity"])

            except Exception:
                matrix.loc[row_rank, col_rank] = None

    return matrix


def format_equity_matrix_percent(matrix: pd.DataFrame) -> pd.DataFrame:
    return matrix.map(lambda x: "" if pd.isna(x) else f"{x:.1%}")