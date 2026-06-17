from typing import List, Set


VALID_RANKS = {"2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"}
VALID_SUITS = {"s", "h", "d", "c"}

RANK_ORDER = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}


class CardParseError(ValueError):
    """
    Raised when card input is invalid.
    """


def normalize_card(card: str) -> str:
    """
    Normalize one card string.

    Examples:
        "ah" -> "Ah"
        "AS" -> "As"
        "td" -> "Td"

    Valid format:
        rank + suit

    Rank:
        2 3 4 5 6 7 8 9 T J Q K A

    Suit:
        s = spades
        h = hearts
        d = diamonds
        c = clubs
    """
    if card is None:
        raise CardParseError("Card cannot be None.")

    card = card.strip()

    if len(card) != 2:
        raise CardParseError(
            f"Invalid card `{card}`. Card must have exactly 2 characters, e.g. Ah, Kd, Ts."
        )

    rank = card[0].upper()
    suit = card[1].lower()

    if rank not in VALID_RANKS:
        raise CardParseError(
            f"Invalid rank `{rank}` in card `{card}`. "
            f"Valid ranks are: {sorted(VALID_RANKS)}"
        )

    if suit not in VALID_SUITS:
        raise CardParseError(
            f"Invalid suit `{suit}` in card `{card}`. "
            f"Valid suits are: {sorted(VALID_SUITS)}"
        )

    return f"{rank}{suit}"


def parse_cards(cards_input: str | List[str]) -> List[str]:
    """
    Parse cards from either a string or a list.

    Examples:
        "Ah Kh" -> ["Ah", "Kh"]
        "Ah,Kh" -> ["Ah", "Kh"]
        ["ah", "KH"] -> ["Ah", "Kh"]
    """
    if cards_input is None:
        return []

    if isinstance(cards_input, list):
        raw_cards = cards_input
    elif isinstance(cards_input, str):
        cleaned = cards_input.replace(",", " ")
        raw_cards = [x for x in cleaned.split() if x.strip()]
    else:
        raise CardParseError(
            f"Unsupported cards input type: {type(cards_input)}. "
            "Use a string or a list of strings."
        )

    cards = [normalize_card(card) for card in raw_cards]
    validate_no_duplicate_cards(cards)

    return cards


def validate_no_duplicate_cards(cards: List[str]) -> None:
    """
    Ensure there are no duplicated physical cards.
    """
    seen: Set[str] = set()

    for card in cards:
        if card in seen:
            raise CardParseError(f"Duplicate card detected: `{card}`")
        seen.add(card)


def validate_holdem_cards(hero_cards: List[str], board_cards: List[str]) -> None:
    """
    Validate Texas Hold'em card counts and duplicates.

    Hero should have exactly 2 cards.
    Board should have 0, 3, 4, or 5 cards.
    """
    if len(hero_cards) != 2:
        raise CardParseError(
            f"Hero must have exactly 2 cards, got {len(hero_cards)}: {hero_cards}"
        )

    if len(board_cards) not in {0, 3, 4, 5}:
        raise CardParseError(
            f"Board must have 0, 3, 4, or 5 cards, got {len(board_cards)}: {board_cards}"
        )

    all_cards = hero_cards + board_cards
    validate_no_duplicate_cards(all_cards)


def infer_street_from_board(board_cards: List[str]) -> str:
    """
    Infer poker street from board card count.
    """
    board_len = len(board_cards)

    if board_len == 0:
        return "preflop"

    if board_len == 3:
        return "flop"

    if board_len == 4:
        return "turn"

    if board_len == 5:
        return "river"

    raise CardParseError(
        f"Cannot infer street from {board_len} board cards. "
        "Valid board lengths are 0, 3, 4, or 5."
    )


def card_rank_value(card: str) -> int:
    """
    Return numerical rank value for a card.

    Example:
        "Ah" -> 14
        "Td" -> 10
    """
    normalized = normalize_card(card)
    return RANK_ORDER[normalized[0]]


def card_suit(card: str) -> str:
    """
    Return suit of a card.

    Example:
        "Ah" -> "h"
    """
    normalized = normalize_card(card)
    return normalized[1]


def pretty_card(card: str) -> str:
    """
    Convert a card to a display-friendly format.

    Example:
        "Ah" -> "A♥"
        "Ks" -> "K♠"
    """
    normalized = normalize_card(card)
    rank = normalized[0]
    suit = normalized[1]

    suit_symbol = {
        "s": "♠",
        "h": "♥",
        "d": "♦",
        "c": "♣",
    }[suit]

    return f"{rank}{suit_symbol}"


def pretty_cards(cards: List[str]) -> str:
    """
    Convert a list of cards into display-friendly text.
    """
    return " ".join(pretty_card(card) for card in cards)