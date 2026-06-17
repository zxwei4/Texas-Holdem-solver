from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from src.agents.heuristic_policy import (
    build_action_strategy,
    estimate_fold_probability,
    explain_policy_factors,
    normalize_strategy,
)
from src.utils.equity_vs_range import estimate_equity_vs_range
from src.utils.hand_features import analyze_hand_features, format_hand_features
from src.utils.holdem_state import (
    HoldemState,
    create_holdem_state,
    describe_holdem_state,
)
from src.utils.poker_math import (
    calculate_call_ev,
    calculate_pot_odds,
    explain_pot_odds_decision,
)
from src.utils.raise_ev import (
    calculate_raise_ev,
    suggest_pot_raise_size,
)


ACTION_ORDER = [
    "fold",
    "check_call",
    "raise_pot",
    "all_in",
]


@dataclass
class SolverResult:
    state: Dict[str, Any]
    hand_features: Dict[str, Any]
    recommended_action: str
    action_probabilities: Dict[str, float]

    equity: float
    win_rate: float
    tie_rate: float
    loss_rate: float

    villain_range: str
    villain_num_combos: int

    pot_odds: float
    required_equity: float
    call_ev: float
    equity_edge: float
    is_profitable_call: bool

    raise_size: float
    estimated_fold_probability: float
    raise_ev: float
    raise_break_even_fold_frequency_pure_bluff: float
    raise_break_even_fold_frequency_with_equity: float
    is_profitable_raise: bool

    all_in_ev: float
    is_profitable_all_in: bool

    policy_explanation: str
    explanation: str
    solver_type: str = "gto_inspired_range_based_heuristic_solver"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SimplifiedHoldemSolverAgent:
    def __init__(
        self,
        num_simulations: int = 5000,
        seed: int | None = 42,
    ):
        if num_simulations <= 0:
            raise ValueError("num_simulations must be positive.")

        self.num_simulations = num_simulations
        self.seed = seed

    def solve_state(
        self,
        state: HoldemState,
        villain_range: str = "random",
    ) -> Dict[str, Any]:
        hand_features = analyze_hand_features(
            hero_cards=state.hero_cards,
            board_cards=state.board_cards,
        )

        equity_result = estimate_equity_vs_range(
            hero_cards=state.hero_cards,
            board_cards=state.board_cards,
            villain_range=villain_range,
            num_simulations=self.num_simulations,
            seed=self.seed,
        )

        equity = float(equity_result["hero_equity"])

        pot_odds_result = calculate_pot_odds(
            pot_size=state.pot_size,
            amount_to_call=state.facing_bet,
        )

        call_ev_result = calculate_call_ev(
            equity=equity,
            pot_size=state.pot_size,
            amount_to_call=state.facing_bet,
        )

        raise_size = suggest_pot_raise_size(
            pot_size=state.pot_size,
            amount_to_call=state.facing_bet,
            stack_size=state.stack_size,
        )

        estimated_fold_probability = estimate_fold_probability(
            position=state.position,
            hand_features=hand_features,
            pot_size=state.pot_size,
            facing_bet=state.facing_bet,
            raise_size=raise_size,
        )

        raise_ev_result = calculate_raise_ev(
            equity=equity,
            pot_size=state.pot_size,
            raise_size=raise_size,
            estimated_fold_probability=estimated_fold_probability,
        )

        all_in_fold_probability = max(0.05, estimated_fold_probability * 0.85)

        all_in_ev_result = calculate_raise_ev(
            equity=equity,
            pot_size=state.pot_size,
            raise_size=state.stack_size,
            estimated_fold_probability=all_in_fold_probability,
        )

        action_probabilities = build_action_strategy(
            equity=equity,
            pot_odds=float(pot_odds_result["pot_odds"]),
            call_ev=float(call_ev_result["call_ev"]),
            equity_edge=float(call_ev_result["equity_edge"]),
            position=state.position,
            hand_features=hand_features,
            raise_ev=float(raise_ev_result["raise_ev"]),
            all_in_ev=float(all_in_ev_result["raise_ev"]),
            stack_size=state.stack_size,
            pot_size=state.pot_size,
            facing_bet=state.facing_bet,
        )

        action_probabilities = normalize_strategy(action_probabilities)
        recommended_action = get_recommended_action(action_probabilities)

        policy_explanation = explain_policy_factors(
            position=state.position,
            hand_features=hand_features,
            raise_ev=float(raise_ev_result["raise_ev"]),
            all_in_ev=float(all_in_ev_result["raise_ev"]),
        )

        explanation = self._build_explanation(
            state=state,
            hand_features=hand_features,
            equity_result=equity_result,
            pot_odds_result=pot_odds_result,
            call_ev_result=call_ev_result,
            raise_ev_result=raise_ev_result,
            all_in_ev_result=all_in_ev_result,
            action_probabilities=action_probabilities,
            recommended_action=recommended_action,
            policy_explanation=policy_explanation,
        )

        result = SolverResult(
            state=state.to_pretty_dict(),
            hand_features=hand_features,
            recommended_action=recommended_action,
            action_probabilities=action_probabilities,
            equity=equity,
            win_rate=float(equity_result["win_rate"]),
            tie_rate=float(equity_result["tie_rate"]),
            loss_rate=float(equity_result["loss_rate"]),
            villain_range=str(equity_result["villain_range"]),
            villain_num_combos=int(equity_result["villain_num_combos"]),
            pot_odds=float(pot_odds_result["pot_odds"]),
            required_equity=float(pot_odds_result["required_equity"]),
            call_ev=float(call_ev_result["call_ev"]),
            equity_edge=float(call_ev_result["equity_edge"]),
            is_profitable_call=bool(call_ev_result["is_profitable_call"]),
            raise_size=float(raise_ev_result["raise_size"]),
            estimated_fold_probability=float(
                raise_ev_result["estimated_fold_probability"]
            ),
            raise_ev=float(raise_ev_result["raise_ev"]),
            raise_break_even_fold_frequency_pure_bluff=float(
                raise_ev_result["break_even_fold_frequency_pure_bluff"]
            ),
            raise_break_even_fold_frequency_with_equity=float(
                raise_ev_result["break_even_fold_frequency_with_equity"]
            ),
            is_profitable_raise=bool(raise_ev_result["is_profitable_raise"]),
            all_in_ev=float(all_in_ev_result["raise_ev"]),
            is_profitable_all_in=bool(all_in_ev_result["is_profitable_raise"]),
            policy_explanation=policy_explanation,
            explanation=explanation,
        )

        return result.to_dict()

    def solve(
        self,
        hero_cards: str | List[str],
        board_cards: str | List[str] = "",
        position: str = "BTN",
        pot_size: float = 0.0,
        facing_bet: float = 0.0,
        stack_size: float = 100.0,
        street: str | None = None,
        villain_range: str = "random",
    ) -> Dict[str, Any]:
        state = create_holdem_state(
            hero_cards=hero_cards,
            board_cards=board_cards,
            position=position,
            pot_size=pot_size,
            facing_bet=facing_bet,
            stack_size=stack_size,
            street=street,
        )

        return self.solve_state(
            state=state,
            villain_range=villain_range,
        )

    def _build_explanation(
        self,
        state: HoldemState,
        hand_features: Dict[str, Any],
        equity_result: Dict[str, Any],
        pot_odds_result: Dict[str, float],
        call_ev_result: Dict[str, Any],
        raise_ev_result: Dict[str, Any],
        all_in_ev_result: Dict[str, Any],
        action_probabilities: Dict[str, float],
        recommended_action: str,
        policy_explanation: str,
    ) -> str:
        state_description = describe_holdem_state(state)
        features_text = format_hand_features(hand_features)

        equity_text = (
            f"Monte Carlo equity estimate versus villain range "
            f"`{equity_result.get('villain_range', 'random')}` "
            f"({equity_result.get('villain_num_combos', 'N/A')} valid combos): "
            f"Hero equity is {float(equity_result['hero_equity']):.2%}, "
            f"with win rate {float(equity_result['win_rate']):.2%}, "
            f"tie rate {float(equity_result['tie_rate']):.2%}, "
            f"and loss rate {float(equity_result['loss_rate']):.2%}."
        )

        odds_text = explain_pot_odds_decision(
            equity=float(equity_result["hero_equity"]),
            pot_size=state.pot_size,
            amount_to_call=state.facing_bet,
        )

        raise_text = (
            f"Raise EV analysis: suggested pot-sized raise investment is "
            f"{float(raise_ev_result['raise_size']):.2f} chips. "
            f"Estimated fold probability is "
            f"{float(raise_ev_result['estimated_fold_probability']):.2%}. "
            f"Raise EV is {float(raise_ev_result['raise_ev']):.2f} chips. "
            f"Pure bluff break-even fold frequency is "
            f"{float(raise_ev_result['break_even_fold_frequency_pure_bluff']):.2%}. "
            f"All-in EV is {float(all_in_ev_result['raise_ev']):.2f} chips."
        )

        action_text = (
            f"The solver's recommended action is `{recommended_action}`. "
            f"The mixed strategy is: {format_action_probabilities(action_probabilities)}."
        )

        disclaimer = (
            "This is a simplified solver result based on villain range equity, "
            "hand features, pot odds, raise EV, and action abstraction. "
            "It is GTO-inspired, but it is not a full no-limit Texas Hold'em equilibrium solution."
        )

        return " ".join(
            [
                state_description,
                features_text,
                equity_text,
                odds_text,
                raise_text,
                policy_explanation,
                action_text,
                disclaimer,
            ]
        )


def solve_holdem_spot(
    hero_cards: str | List[str],
    board_cards: str | List[str] = "",
    position: str = "BTN",
    pot_size: float = 0.0,
    facing_bet: float = 0.0,
    stack_size: float = 100.0,
    street: str | None = None,
    villain_range: str = "random",
    num_simulations: int = 5000,
    seed: int | None = 42,
) -> Dict[str, Any]:
    solver = SimplifiedHoldemSolverAgent(
        num_simulations=num_simulations,
        seed=seed,
    )

    return solver.solve(
        hero_cards=hero_cards,
        board_cards=board_cards,
        position=position,
        pot_size=pot_size,
        facing_bet=facing_bet,
        stack_size=stack_size,
        street=street,
        villain_range=villain_range,
    )


def get_recommended_action(action_probabilities: Dict[str, float]) -> str:
    if not action_probabilities:
        return "unknown"

    return max(action_probabilities.items(), key=lambda item: item[1])[0]


def format_action_probabilities(action_probabilities: Dict[str, float]) -> str:
    parts = []

    for action in ACTION_ORDER:
        prob = action_probabilities.get(action, 0.0)
        parts.append(f"{action}: {prob:.2%}")

    return ", ".join(parts)