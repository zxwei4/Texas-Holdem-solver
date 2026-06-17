from dataclasses import asdict, dataclass
from typing import Dict


class RaiseEVError(ValueError):
    pass


@dataclass
class RaiseEVResult:
    equity: float
    pot_size: float
    raise_size: float
    estimated_fold_probability: float
    showdown_pot_when_called: float
    showdown_ev_when_called: float
    raise_ev: float
    break_even_fold_frequency_pure_bluff: float
    break_even_fold_frequency_with_equity: float
    is_profitable_raise: bool

    def to_dict(self) -> Dict[str, float | bool]:
        return asdict(self)


def _validate_probability(name: str, value: float) -> float:
    value = float(value)
    if value < 0 or value > 1:
        raise RaiseEVError(f"{name} must be between 0 and 1. Got {value}.")
    return value


def _validate_non_negative(name: str, value: float) -> float:
    value = float(value)
    if value < 0:
        raise RaiseEVError(f"{name} cannot be negative. Got {value}.")
    return value


def suggest_pot_raise_size(
    pot_size: float,
    amount_to_call: float,
    stack_size: float,
) -> float:
    """
    Simplified pot-sized raise investment.

    If facing a bet, approximate pot raise investment as:
        pot_size + 2 * amount_to_call

    If no bet, approximate pot bet as:
        pot_size

    Capped by effective stack.
    """
    pot_size = _validate_non_negative("pot_size", pot_size)
    amount_to_call = _validate_non_negative("amount_to_call", amount_to_call)
    stack_size = float(stack_size)

    if stack_size <= 0:
        raise RaiseEVError("stack_size must be positive.")

    if amount_to_call > 0:
        raise_size = pot_size + 2 * amount_to_call
    else:
        raise_size = max(pot_size, 1.0)

    return min(stack_size, raise_size)


def calculate_raise_ev(
    equity: float,
    pot_size: float,
    raise_size: float,
    estimated_fold_probability: float,
) -> Dict[str, float | bool]:
    """
    Simplified raise EV model.

    EV(raise) =
        fold_probability * current_pot
        + (1 - fold_probability) * showdown_EV_when_called

    showdown_EV_when_called =
        equity * showdown_pot_when_called - raise_size

    showdown_pot_when_called is approximated as:
        current_pot + 2 * raise_size

    This is not a full GTO raise model. It is a practical solver heuristic.
    """
    equity = _validate_probability("equity", equity)
    pot_size = _validate_non_negative("pot_size", pot_size)
    raise_size = _validate_non_negative("raise_size", raise_size)
    estimated_fold_probability = _validate_probability(
        "estimated_fold_probability",
        estimated_fold_probability,
    )

    if raise_size == 0:
        raise RaiseEVError("raise_size must be positive.")

    showdown_pot_when_called = pot_size + 2 * raise_size
    showdown_ev_when_called = equity * showdown_pot_when_called - raise_size

    raise_ev = (
        estimated_fold_probability * pot_size
        + (1 - estimated_fold_probability) * showdown_ev_when_called
    )

    break_even_fold_frequency_pure_bluff = raise_size / (raise_size + pot_size)

    if showdown_ev_when_called >= 0:
        break_even_fold_frequency_with_equity = 0.0
    else:
        denominator = pot_size - showdown_ev_when_called
        break_even_fold_frequency_with_equity = (
            -showdown_ev_when_called / denominator if denominator > 0 else 1.0
        )

    result = RaiseEVResult(
        equity=equity,
        pot_size=pot_size,
        raise_size=raise_size,
        estimated_fold_probability=estimated_fold_probability,
        showdown_pot_when_called=showdown_pot_when_called,
        showdown_ev_when_called=showdown_ev_when_called,
        raise_ev=raise_ev,
        break_even_fold_frequency_pure_bluff=break_even_fold_frequency_pure_bluff,
        break_even_fold_frequency_with_equity=break_even_fold_frequency_with_equity,
        is_profitable_raise=raise_ev >= 0,
    )

    return result.to_dict()