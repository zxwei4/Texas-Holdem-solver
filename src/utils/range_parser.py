import itertools
from typing import Iterable, List, Set, Tuple

from src.utils.card_parser import (
    RANK_ORDER,
    normalize_card,
    parse_cards,
    validate_no_duplicate_cards,
)
from src.utils.range_presets import resolve_range_preset


SUITS = ["s", "h", "d", "c"]
RANKS_LOW_TO_HIGH = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
RANKS_HIGH_TO_LOW = list(reversed(RANKS_LOW_TO_HIGH))

Combo = Tuple[str, str]


class RangeParseError(ValueError):
    """
    Raised when villain range input is invalid.
    """


def all_starting_hand_combos() -> List[Combo]:
    """
    Return all 1326 possible two-card starting hand combos.
    """
    deck = [f"{rank}{suit}" for rank in RANKS_LOW_TO_HIGH for suit in SUITS]
    return [canonical_combo(c1, c2) for c1, c2 in itertools.combinations(deck, 2)]


def canonical_combo(card1: str, card2: str) -> Combo:
    """
    Return a stable two-card combo tuple.
    """
    c1 = normalize_card(card1)
    c2 = normalize_card(card2)

    if c1 == c2:
        raise RangeParseError(f"Duplicate card in combo: {c1} {c2}")

    return tuple(sorted([c1, c2]))  # type: ignore[return-value]


def combo_key(combo: Combo) -> str:
    return "-".join(combo)


def parse_range(
    range_text: str,
    dead_cards: Iterable[str] | None = None,
) -> List[Combo]:
    """
    Parse a simplified poker range string into physical card combos.

    Supported examples:
        "*"
        "random"
        "AA"
        "AKs"
        "AKo"
        "AK"
        "88+"
        "A2s+"
        "AJo+"
        "AA,KK,QQ,AKs,AQo"
        "A5s-A2s"

    Notes:
        - "s" means suited.
        - "o" means offsuit.
        - no suffix means both suited and offsuit.
        - "+" is simplified:
            88+   -> 88,99,TT,JJ,QQ,KK,AA
            A2s+  -> A2s,A3s,...,AKs
            AJo+  -> AJo,AQo,AKo
    """
    if range_text is None or str(range_text).strip() == "":
        raise RangeParseError("Range text cannot be empty.")

    resolved = resolve_range_preset(range_text)

    dead = set(parse_cards(list(dead_cards) if dead_cards else []))

    if resolved.strip() == "*":
        return filter_dead_cards(all_starting_hand_combos(), dead)

    tokens = tokenize_range(resolved)
    combos: List[Combo] = []

    for token in tokens:
        combos.extend(parse_range_token(token))

    unique = deduplicate_combos(combos)
    return filter_dead_cards(unique, dead)


def tokenize_range(range_text: str) -> List[str]:
    cleaned = range_text.replace(" ", "")
    tokens = [token for token in cleaned.split(",") if token]

    if not tokens:
        raise RangeParseError("No valid range tokens found.")

    return tokens


def parse_range_token(token: str) -> List[Combo]:
    token = token.strip()

    if token == "*":
        return all_starting_hand_combos()

    # Exact physical combo, e.g. AhKh or Ah Kh already becomes token if no comma.
    if len(token) == 4:
        try:
            c1 = normalize_card(token[:2])
            c2 = normalize_card(token[2:])
            return [canonical_combo(c1, c2)]
        except Exception:
            pass

    # Dash range, e.g. A5s-A2s
    if "-" in token:
        return parse_dash_range(token)

    # Plus range, e.g. 88+, A2s+, AJo+
    if token.endswith("+"):
        return parse_plus_range(token[:-1])

    return parse_exact_hand_class(token)


def parse_exact_hand_class(token: str) -> List[Combo]:
    token = token.upper()

    if len(token) not in {2, 3}:
        raise RangeParseError(f"Invalid range token: `{token}`")

    rank1 = token[0]
    rank2 = token[1]

    if rank1 not in RANK_ORDER or rank2 not in RANK_ORDER:
        raise RangeParseError(f"Invalid ranks in token: `{token}`")

    suitedness = ""

    if len(token) == 3:
        suitedness = token[2].lower()

        if suitedness not in {"s", "o"}:
            raise RangeParseError(
                f"Invalid suitedness in token `{token}`. Use `s` or `o`."
            )

    if rank1 == rank2:
        if suitedness:
            raise RangeParseError(f"Pairs cannot have suitedness suffix: `{token}`")
        return generate_pair_combos(rank1)

    return generate_non_pair_combos(rank1, rank2, suitedness)


def parse_plus_range(base: str) -> List[Combo]:
    base = base.upper()

    if len(base) not in {2, 3}:
        raise RangeParseError(f"Invalid plus range: `{base}+`")

    rank1 = base[0]
    rank2 = base[1]
    suitedness = base[2].lower() if len(base) == 3 else ""

    if rank1 not in RANK_ORDER or rank2 not in RANK_ORDER:
        raise RangeParseError(f"Invalid ranks in plus range: `{base}+`")

    if rank1 == rank2:
        # Example: 88+ means 88,99,TT,JJ,QQ,KK,AA
        start_idx = RANKS_LOW_TO_HIGH.index(rank1)
        combos: List[Combo] = []

        for rank in RANKS_LOW_TO_HIGH[start_idx:]:
            combos.extend(generate_pair_combos(rank))

        return combos

    if suitedness and suitedness not in {"s", "o"}:
        raise RangeParseError(f"Invalid suitedness in plus range: `{base}+`")

    high_rank, low_rank = sort_ranks_high_low(rank1, rank2)
    high_idx = RANKS_LOW_TO_HIGH.index(high_rank)
    low_idx = RANKS_LOW_TO_HIGH.index(low_rank)

    if low_idx >= high_idx:
        raise RangeParseError(f"Invalid non-pair plus range: `{base}+`")

    combos = []

    # Example:
    # A2s+ -> A2s,A3s,...,AKs
    # KTs+ -> KTs,KJs,KQs
    for kicker in RANKS_LOW_TO_HIGH[low_idx:high_idx]:
        combos.extend(generate_non_pair_combos(high_rank, kicker, suitedness))

    return combos


def parse_dash_range(token: str) -> List[Combo]:
    """
    Parse simple dash ranges like:
        A5s-A2s
        KQs-KTs
        99-77

    This is intentionally simple and mostly used for common suited wheel ace ranges.
    """
    left, right = token.split("-", maxsplit=1)

    left = left.upper()
    right = right.upper()

    if len(left) not in {2, 3} or len(right) not in {2, 3}:
        raise RangeParseError(f"Invalid dash range: `{token}`")

    if len(left) != len(right):
        raise RangeParseError(f"Dash range endpoints must have same format: `{token}`")

    left_r1, left_r2 = left[0], left[1]
    right_r1, right_r2 = right[0], right[1]
    suitedness = left[2].lower() if len(left) == 3 else ""

    if len(left) == 3 and left[2].lower() != right[2].lower():
        raise RangeParseError(f"Dash range suitedness mismatch: `{token}`")

    # Pair dash range: 99-77
    if left_r1 == left_r2 and right_r1 == right_r2:
        start = RANKS_LOW_TO_HIGH.index(right_r1)
        end = RANKS_LOW_TO_HIGH.index(left_r1)

        if start > end:
            start, end = end, start

        combos = []
        for rank in RANKS_LOW_TO_HIGH[start : end + 1]:
            combos.extend(generate_pair_combos(rank))

        return combos

    # Same high card, varying kicker: A5s-A2s
    if left_r1 != right_r1:
        raise RangeParseError(
            f"Only same first-rank dash ranges are currently supported: `{token}`"
        )

    high_rank = left_r1

    start = RANKS_LOW_TO_HIGH.index(right_r2)
    end = RANKS_LOW_TO_HIGH.index(left_r2)

    if start > end:
        start, end = end, start

    combos = []

    for kicker in RANKS_LOW_TO_HIGH[start : end + 1]:
        if kicker == high_rank:
            continue
        combos.extend(generate_non_pair_combos(high_rank, kicker, suitedness))

    return combos


def generate_pair_combos(rank: str) -> List[Combo]:
    rank = rank.upper()

    if rank not in RANK_ORDER:
        raise RangeParseError(f"Invalid pair rank: `{rank}`")

    cards = [f"{rank}{suit}" for suit in SUITS]
    return [canonical_combo(c1, c2) for c1, c2 in itertools.combinations(cards, 2)]


def generate_non_pair_combos(rank1: str, rank2: str, suitedness: str = "") -> List[Combo]:
    rank1 = rank1.upper()
    rank2 = rank2.upper()
    suitedness = suitedness.lower()

    if rank1 == rank2:
        raise RangeParseError("Use generate_pair_combos for pairs.")

    if rank1 not in RANK_ORDER or rank2 not in RANK_ORDER:
        raise RangeParseError(f"Invalid non-pair ranks: `{rank1}{rank2}`")

    if suitedness not in {"", "s", "o"}:
        raise RangeParseError(f"Invalid suitedness: `{suitedness}`")

    combos: List[Combo] = []

    for suit1 in SUITS:
        for suit2 in SUITS:
            if suitedness == "s" and suit1 != suit2:
                continue

            if suitedness == "o" and suit1 == suit2:
                continue

            card1 = f"{rank1}{suit1}"
            card2 = f"{rank2}{suit2}"

            combos.append(canonical_combo(card1, card2))

    return combos


def sort_ranks_high_low(rank1: str, rank2: str) -> Tuple[str, str]:
    if RANK_ORDER[rank1] >= RANK_ORDER[rank2]:
        return rank1, rank2

    return rank2, rank1


def deduplicate_combos(combos: Iterable[Combo]) -> List[Combo]:
    seen: Set[str] = set()
    unique: List[Combo] = []

    for combo in combos:
        key = combo_key(combo)

        if key not in seen:
            seen.add(key)
            unique.append(combo)

    return unique


def filter_dead_cards(combos: Iterable[Combo], dead_cards: Set[str]) -> List[Combo]:
    if not dead_cards:
        return list(combos)

    return [
        combo
        for combo in combos
        if combo[0] not in dead_cards and combo[1] not in dead_cards
    ]


def range_to_pretty_string(combos: List[Combo], max_combos: int = 20) -> str:
    """
    Display first N combos for debugging / Streamlit.
    """
    shown = combos[:max_combos]
    text = ", ".join(f"{c1}{c2}" for c1, c2 in shown)

    if len(combos) > max_combos:
        text += f", ... ({len(combos)} combos total)"

    return text