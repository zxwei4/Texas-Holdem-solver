from dataclasses import dataclass, asdict
from typing import Dict, Any, List

from src.utils.card_parser import (
    parse_cards,
    validate_holdem_cards,
    infer_street_from_board,
    pretty_cards,
)


VALID_POSITIONS = {
    "SB",
    "BB",
    "UTG",
    "MP",
    "CO",
    "BTN",
}

VALID_STREETS = {
    "preflop",
    "flop",
    "turn",
    "river",
}


class HoldemStateError(ValueError):
    """
    Raised when Hold'em state input is invalid.
    """


@dataclass
class HoldemState:
    """
    Standardized simplified Texas Hold'em state.

    This is the input format for the future solver.

    Example:
        hero_cards = ["Ah", "Kh"]
        board_cards = ["Qs", "Jd", "2c"]
        position = "BTN"
        pot_size = 100
        facing_bet = 50
        stack_size = 1000
        street = "flop"
    """

    hero_cards: List[str]
    board_cards: List[str]
    position: str
    pot_size: float
    facing_bet: float
    stack_size: float
    street: str

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert state to dictionary.
        """
        return asdict(self)

    def to_pretty_dict(self) -> Dict[str, Any]:
        """
        Convert state to display-friendly dictionary.
        """
        return {
            "hero_cards": pretty_cards(self.hero_cards),
            "board_cards": pretty_cards(self.board_cards),
            "position": self.position,
            "pot_size": self.pot_size,
            "facing_bet": self.facing_bet,
            "stack_size": self.stack_size,
            "street": self.street,
        }


def normalize_position(position: str) -> str:
    """
    Normalize table position.

    Examples:
        "btn" -> "BTN"
        "button" -> "BTN"
        "small blind" -> "SB"
    """
    if position is None:
        raise HoldemStateError("Position cannot be None.")

    raw = position.strip().upper().replace("-", " ").replace("_", " ")

    aliases = {
        "BUTTON": "BTN",
        "BTN": "BTN",
        "SMALL BLIND": "SB",
        "SB": "SB",
        "BIG BLIND": "BB",
        "BB": "BB",
        "UNDER THE GUN": "UTG",
        "UTG": "UTG",
        "MIDDLE POSITION": "MP",
        "MP": "MP",
        "CUTOFF": "CO",
        "CO": "CO",
    }

    if raw not in aliases:
        raise HoldemStateError(
            f"Invalid position `{position}`. "
            f"Valid positions are: {sorted(VALID_POSITIONS)}"
        )

    return aliases[raw]


def normalize_street(street: str | None, board_cards: List[str]) -> str:
    """
    Normalize or infer poker street.
    """
    inferred_street = infer_street_from_board(board_cards)

    if street is None or str(street).strip() == "":
        return inferred_street

    normalized = str(street).strip().lower()

    if normalized not in VALID_STREETS:
        raise HoldemStateError(
            f"Invalid street `{street}`. Valid streets are: {sorted(VALID_STREETS)}"
        )

    if normalized != inferred_street:
        raise HoldemStateError(
            f"Street `{normalized}` does not match board cards {board_cards}. "
            f"Expected street is `{inferred_street}`."
        )

    return normalized


def validate_numeric_inputs(
    pot_size: float,
    facing_bet: float,
    stack_size: float,
) -> None:
    """
    Validate pot, bet, and stack values.
    """
    if pot_size < 0:
        raise HoldemStateError("pot_size cannot be negative.")

    if facing_bet < 0:
        raise HoldemStateError("facing_bet cannot be negative.")

    if stack_size <= 0:
        raise HoldemStateError("stack_size must be positive.")

    if facing_bet > stack_size:
        raise HoldemStateError(
            f"facing_bet `{facing_bet}` cannot exceed stack_size `{stack_size}`."
        )


def create_holdem_state(
    hero_cards: str | List[str],
    board_cards: str | List[str] = "",
    position: str = "BTN",
    pot_size: float = 0.0,
    facing_bet: float = 0.0,
    stack_size: float = 100.0,
    street: str | None = None,
) -> HoldemState:
    """
    Create and validate a Hold'em state from raw user input.

    Args:
        hero_cards:
            Hero private cards. Example: "Ah Kh"
        board_cards:
            Public board cards. Example: "Qs Jd 2c"
        position:
            Hero position. Example: BTN, CO, BB
        pot_size:
            Current pot size.
        facing_bet:
            Amount hero needs to call.
        stack_size:
            Hero effective stack.
        street:
            Optional street. If None, inferred from board length.

    Returns:
        HoldemState
    """
    parsed_hero_cards = parse_cards(hero_cards)
    parsed_board_cards = parse_cards(board_cards)

    validate_holdem_cards(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
    )

    normalized_position = normalize_position(position)
    normalized_street = normalize_street(street, parsed_board_cards)

    pot_size = float(pot_size)
    facing_bet = float(facing_bet)
    stack_size = float(stack_size)

    validate_numeric_inputs(
        pot_size=pot_size,
        facing_bet=facing_bet,
        stack_size=stack_size,
    )

    return HoldemState(
        hero_cards=parsed_hero_cards,
        board_cards=parsed_board_cards,
        position=normalized_position,
        pot_size=pot_size,
        facing_bet=facing_bet,
        stack_size=stack_size,
        street=normalized_street,
    )


def describe_holdem_state(state: HoldemState) -> str:
    """
    Generate a readable description of the current Hold'em state.
    """
    board_text = pretty_cards(state.board_cards) if state.board_cards else "No board cards"

    return (
        f"Hero holds {pretty_cards(state.hero_cards)} from {state.position}. "
        f"The current street is {state.street}. "
        f"Board: {board_text}. "
        f"Pot size is {state.pot_size:.2f}, facing bet is {state.facing_bet:.2f}, "
        f"and effective stack is {state.stack_size:.2f}."
    )