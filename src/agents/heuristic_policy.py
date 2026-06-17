from typing import Any, Dict


ACTION_ORDER = ["fold", "check_call", "raise_pot", "all_in"]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_strategy(scores: Dict[str, float]) -> Dict[str, float]:
    normalized = {
        action: max(0.0, float(scores.get(action, 0.0)))
        for action in ACTION_ORDER
    }

    total = sum(normalized.values())

    if total <= 0:
        return {
            "fold": 0.25,
            "check_call": 0.25,
            "raise_pot": 0.25,
            "all_in": 0.25,
        }

    return {
        action: normalized[action] / total
        for action in ACTION_ORDER
    }


def estimate_fold_probability(
    position: str,
    hand_features: Dict[str, Any],
    pot_size: float,
    facing_bet: float,
    raise_size: float,
) -> float:
    """
    Heuristic fold probability estimate for raise EV.

    This is a simplified model:
    - late position increases fold equity
    - dry boards increase fold equity
    - wet boards decrease fold equity
    - very strong made hands are less bluff-like
    """
    position = position.upper()
    board_texture = hand_features.get("board_texture", "")
    hand_class = hand_features.get("hand_class", "")
    draws = set(hand_features.get("draws", []))

    fold_prob = 0.30

    if position in {"BTN", "CO"}:
        fold_prob += 0.06
    elif position in {"SB", "BB"}:
        fold_prob -= 0.03

    if board_texture in {"dry", "paired"}:
        fold_prob += 0.06
    elif board_texture in {"dynamic", "wet", "wet_paired"}:
        fold_prob -= 0.06

    if hand_class in {"strong_made_hand", "strong_made_hand_with_draw"}:
        fold_prob -= 0.05

    if "flush_draw" in draws or "open_ended_straight_draw" in draws:
        fold_prob += 0.02

    if pot_size > 0:
        pressure = raise_size / pot_size
        if pressure >= 1.5:
            fold_prob += 0.05
        elif pressure <= 0.5:
            fold_prob -= 0.04

    if facing_bet > 0:
        fold_prob -= 0.02

    return clamp(fold_prob, 0.05, 0.75)


def build_action_strategy(
    equity: float,
    pot_odds: float,
    call_ev: float,
    equity_edge: float,
    position: str,
    hand_features: Dict[str, Any],
    raise_ev: float,
    all_in_ev: float,
    stack_size: float,
    pot_size: float,
    facing_bet: float,
) -> Dict[str, float]:
    """
    Build a mixed action strategy using:
    - equity
    - pot odds
    - call EV
    - raise EV
    - hand class
    - board texture
    - position
    - stack pressure
    """
    position = position.upper()

    made_hand = hand_features.get("made_hand", "")
    hand_class = hand_features.get("hand_class", "")
    board_texture = hand_features.get("board_texture", "")
    draws = set(hand_features.get("draws", []))

    strong_made = hand_class in {
        "strong_made_hand",
        "strong_made_hand_with_draw",
    }

    medium_made = hand_class in {
        "medium_made_hand",
        "medium_made_hand_with_draw",
    }

    strong_draw = hand_class == "strong_draw"
    weak_draw = hand_class == "weak_draw_or_overcards"

    in_position = position in {"BTN", "CO"}
    blind_position = position in {"SB", "BB"}

    spr = stack_size / max(pot_size + facing_bet, 1.0)
    short_stack = spr <= 2.0

    scores = {
        "fold": 0.0,
        "check_call": 0.0,
        "raise_pot": 0.0,
        "all_in": 0.0,
    }

    if facing_bet == 0:
        scores["fold"] = 0.0
        scores["check_call"] = 0.55
        scores["raise_pot"] = 0.20 + max(equity - 0.45, 0) * 1.5
        scores["all_in"] = 0.02

        if strong_made:
            scores["raise_pot"] += 0.45
            scores["check_call"] -= 0.15

        if medium_made:
            scores["raise_pot"] += 0.18

        if strong_draw:
            scores["raise_pot"] += 0.22

        if weak_draw:
            scores["check_call"] += 0.12

        if in_position:
            scores["raise_pot"] += 0.10

        if board_texture in {"wet", "dynamic"} and strong_made:
            scores["raise_pot"] += 0.12

        if short_stack and equity >= 0.65:
            scores["all_in"] += 0.18

    else:
        if call_ev >= 0:
            scores["check_call"] = 0.55 + min(equity_edge, 0.25)
            scores["fold"] = 0.20
        else:
            scores["fold"] = 0.55 + min(abs(equity_edge), 0.25)
            scores["check_call"] = 0.25

        scores["raise_pot"] = 0.08
        scores["all_in"] = 0.02

        if strong_made:
            scores["fold"] *= 0.15
            scores["check_call"] += 0.15
            scores["raise_pot"] += 0.45

        if medium_made:
            scores["fold"] *= 0.55
            scores["check_call"] += 0.20
            scores["raise_pot"] += 0.10

        if strong_draw:
            scores["check_call"] += 0.18
            scores["raise_pot"] += 0.18

        if weak_draw:
            scores["check_call"] += 0.10

        if raise_ev > call_ev and raise_ev > 0:
            scores["raise_pot"] += 0.30

        if all_in_ev > raise_ev and all_in_ev > call_ev and equity >= 0.60:
            scores["all_in"] += 0.25

        if in_position:
            scores["raise_pot"] += 0.07
            scores["fold"] *= 0.92

        if blind_position and call_ev >= 0:
            scores["check_call"] += 0.08

        if short_stack and equity >= 0.60:
            scores["all_in"] += 0.22

        if equity < pot_odds - 0.08 and not strong_draw and not strong_made:
            scores["fold"] += 0.30

    return normalize_strategy(scores)


def explain_policy_factors(
    position: str,
    hand_features: Dict[str, Any],
    raise_ev: float,
    all_in_ev: float,
) -> str:
    made_hand = hand_features.get("made_hand", "unknown")
    hand_class = hand_features.get("hand_class", "unknown")
    board_texture = hand_features.get("board_texture", "unknown")
    draws = hand_features.get("draws", [])

    draws_text = ", ".join(draws) if draws else "none"

    return (
        f"Heuristic policy factors: position = `{position}`, "
        f"made hand = `{made_hand}`, hand class = `{hand_class}`, "
        f"draws = `{draws_text}`, board texture = `{board_texture}`, "
        f"raise EV = {raise_ev:.2f}, all-in EV = {all_in_ev:.2f}."
    )