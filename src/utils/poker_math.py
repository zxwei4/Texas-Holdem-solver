from dataclasses import asdict, dataclass
from typing import Dict


class PokerMathError(ValueError):
    """
    Raised when poker math input is invalid.
    """


@dataclass
class PotOddsResult:
    """
    Pot odds calculation result.

    pot_odds = amount_to_call / (pot_size + amount_to_call)

    Example:
        pot_size = 100
        amount_to_call = 50
        pot_odds = 50 / 150 = 0.3333
    """

    pot_size: float
    amount_to_call: float
    final_pot_after_call: float
    pot_odds: float
    required_equity: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class CallEVResult:
    """
    Expected value of calling.

    EV(call) = equity * final_pot_after_call - amount_to_call

    This is a simplified chip EV model.
    """

    equity: float
    pot_size: float
    amount_to_call: float
    final_pot_after_call: float
    call_ev: float
    is_profitable_call: bool
    equity_edge: float

    def to_dict(self) -> Dict[str, float | bool]:
        return asdict(self)


@dataclass
class RiskRewardResult:
    """
    Simple risk-reward result for aggressive actions.

    This is not a full GTO raise model.
    It estimates how often a bluff/raise needs to work immediately.
    """

    risk_amount: float
    reward_amount: float
    break_even_fold_frequency: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def validate_non_negative(name: str, value: float) -> float:
    """
    Validate that a numeric value is non-negative.
    """
    value = float(value)

    if value < 0:
        raise PokerMathError(f"{name} cannot be negative. Got {value}.")

    return value


def validate_probability(name: str, value: float) -> float:
    """
    Validate probability in [0, 1].
    """
    value = float(value)

    if value < 0 or value > 1:
        raise PokerMathError(f"{name} must be between 0 and 1. Got {value}.")

    return value


def calculate_pot_odds(
    pot_size: float,
    amount_to_call: float,
) -> Dict[str, float]:
    """
    Calculate pot odds and required equity.

    Args:
        pot_size:
            Current pot before Hero calls.
        amount_to_call:
            Amount Hero must call.

    Returns:
        Dict with pot_odds and required_equity.

    Example:
        pot_size = 100
        amount_to_call = 50

        final_pot_after_call = 150
        pot_odds = 50 / 150 = 0.3333
    """
    pot_size = validate_non_negative("pot_size", pot_size)
    amount_to_call = validate_non_negative("amount_to_call", amount_to_call)

    final_pot_after_call = pot_size + amount_to_call

    if amount_to_call == 0:
        pot_odds = 0.0
    elif final_pot_after_call == 0:
        raise PokerMathError("Final pot cannot be zero when amount_to_call is positive.")
    else:
        pot_odds = amount_to_call / final_pot_after_call

    result = PotOddsResult(
        pot_size=pot_size,
        amount_to_call=amount_to_call,
        final_pot_after_call=final_pot_after_call,
        pot_odds=pot_odds,
        required_equity=pot_odds,
    )

    return result.to_dict()


def calculate_call_ev(
    equity: float,
    pot_size: float,
    amount_to_call: float,
) -> Dict[str, float | bool]:
    """
    Calculate simplified chip EV of calling.

    Formula:
        EV(call) = equity * (pot_size + amount_to_call) - amount_to_call

    Interpretation:
        If EV(call) > 0, calling is profitable under this simplified model.
    """
    equity = validate_probability("equity", equity)
    pot_size = validate_non_negative("pot_size", pot_size)
    amount_to_call = validate_non_negative("amount_to_call", amount_to_call)

    odds = calculate_pot_odds(
        pot_size=pot_size,
        amount_to_call=amount_to_call,
    )

    final_pot_after_call = odds["final_pot_after_call"]
    required_equity = odds["required_equity"]

    call_ev = equity * final_pot_after_call - amount_to_call
    equity_edge = equity - required_equity

    result = CallEVResult(
        equity=equity,
        pot_size=pot_size,
        amount_to_call=amount_to_call,
        final_pot_after_call=final_pot_after_call,
        call_ev=call_ev,
        is_profitable_call=call_ev >= 0,
        equity_edge=equity_edge,
    )

    return result.to_dict()


def calculate_break_even_fold_frequency(
    risk_amount: float,
    reward_amount: float,
) -> Dict[str, float]:
    """
    Calculate break-even fold frequency for a bluff or aggressive action.

    Formula:
        break_even_fold_frequency = risk / (risk + reward)

    Example:
        Pot = 100
        Bet = 50

        risk = 50
        reward = 100

        break-even fold frequency = 50 / 150 = 33.3%
    """
    risk_amount = validate_non_negative("risk_amount", risk_amount)
    reward_amount = validate_non_negative("reward_amount", reward_amount)

    denominator = risk_amount + reward_amount

    if denominator == 0:
        raise PokerMathError("risk_amount + reward_amount cannot be zero.")

    break_even_fold_frequency = risk_amount / denominator

    result = RiskRewardResult(
        risk_amount=risk_amount,
        reward_amount=reward_amount,
        break_even_fold_frequency=break_even_fold_frequency,
    )

    return result.to_dict()


def classify_equity_vs_pot_odds(
    equity: float,
    pot_odds: float,
    margin: float = 0.03,
) -> str:
    """
    Classify whether equity is good enough compared with pot odds.

    Args:
        equity:
            Hero estimated equity.
        pot_odds:
            Required equity from pot odds.
        margin:
            Small neutral zone around pot odds.

    Returns:
        One of:
            "clear_call"
            "thin_call"
            "close_decision"
            "fold"
    """
    equity = validate_probability("equity", equity)
    pot_odds = validate_probability("pot_odds", pot_odds)
    margin = validate_non_negative("margin", margin)

    edge = equity - pot_odds

    if edge >= 0.10:
        return "clear_call"

    if edge >= margin:
        return "thin_call"

    if abs(edge) < margin:
        return "close_decision"

    return "fold"


def explain_pot_odds_decision(
    equity: float,
    pot_size: float,
    amount_to_call: float,
) -> str:
    """
    Generate a natural language explanation comparing equity and pot odds.
    """
    equity = validate_probability("equity", equity)

    odds = calculate_pot_odds(
        pot_size=pot_size,
        amount_to_call=amount_to_call,
    )

    ev = calculate_call_ev(
        equity=equity,
        pot_size=pot_size,
        amount_to_call=amount_to_call,
    )

    pot_odds = odds["pot_odds"]
    call_ev = ev["call_ev"]
    equity_edge = ev["equity_edge"]

    decision_type = classify_equity_vs_pot_odds(
        equity=equity,
        pot_odds=pot_odds,
    )

    if amount_to_call == 0:
        return (
            "There is no bet to call. Pot odds are 0.00%, so the solver can consider "
            "checking or betting based on hand strength, equity, and position."
        )

    base = (
        f"Hero equity is {equity:.2%}. "
        f"Pot odds require {pot_odds:.2%} equity. "
        f"The equity edge is {equity_edge:.2%}. "
        f"The simplified call EV is {call_ev:.2f} chips. "
    )

    if decision_type == "clear_call":
        return (
            base
            + "This is a clear profitable call under the simplified equity-vs-pot-odds model."
        )

    if decision_type == "thin_call":
        return (
            base
            + "This is a thin but profitable call under the simplified model."
        )

    if decision_type == "close_decision":
        return (
            base
            + "This is a close decision. Small changes in opponent range or future betting can change the best action."
        )

    return (
        base
        + "The equity is below the required pot odds, so folding is preferred under the simplified model."
    )


def estimate_simple_action_bias(
    equity: float,
    pot_size: float,
    amount_to_call: float,
) -> Dict[str, float]:
    """
    Convert equity and pot odds into a rough action bias.

    This is not the final solver policy.
    It is a helper used by solver_agent.py later.

    Returns:
        Dict over:
            fold
            check_call
            raise_pot
            all_in
    """
    equity = validate_probability("equity", equity)
    odds = calculate_pot_odds(pot_size, amount_to_call)
    pot_odds = odds["pot_odds"]

    if amount_to_call == 0:
        if equity >= 0.75:
            return {
                "fold": 0.0,
                "check_call": 0.20,
                "raise_pot": 0.55,
                "all_in": 0.25,
            }

        if equity >= 0.55:
            return {
                "fold": 0.0,
                "check_call": 0.45,
                "raise_pot": 0.45,
                "all_in": 0.10,
            }

        if equity >= 0.35:
            return {
                "fold": 0.0,
                "check_call": 0.75,
                "raise_pot": 0.20,
                "all_in": 0.05,
            }

        return {
            "fold": 0.0,
            "check_call": 0.90,
            "raise_pot": 0.10,
            "all_in": 0.0,
        }

    decision_type = classify_equity_vs_pot_odds(equity, pot_odds)

    if decision_type == "clear_call":
        if equity >= 0.75:
            return {
                "fold": 0.02,
                "check_call": 0.28,
                "raise_pot": 0.50,
                "all_in": 0.20,
            }

        return {
            "fold": 0.05,
            "check_call": 0.60,
            "raise_pot": 0.30,
            "all_in": 0.05,
        }

    if decision_type == "thin_call":
        return {
            "fold": 0.20,
            "check_call": 0.65,
            "raise_pot": 0.12,
            "all_in": 0.03,
        }

    if decision_type == "close_decision":
        return {
            "fold": 0.45,
            "check_call": 0.45,
            "raise_pot": 0.08,
            "all_in": 0.02,
        }

    return {
        "fold": 0.75,
        "check_call": 0.20,
        "raise_pot": 0.04,
        "all_in": 0.01,
    }