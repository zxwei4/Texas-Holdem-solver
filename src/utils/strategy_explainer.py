from typing import Dict, Any


def get_dominant_action(action_probs: Dict[str, float]) -> tuple[str, float]:
    """
    Return the action with the highest probability.
    """
    if not action_probs:
        return "unknown", 0.0

    action, prob = max(action_probs.items(), key=lambda item: item[1])
    return action, float(prob)


def explain_kuhn_info_set(info_set: str, action_probs: Dict[str, float]) -> str:
    """
    Explain a learned Kuhn Poker CFR strategy at one information set.

    Example info_set:
        "J|"
        "K|p"
        "Q|pb"
    """
    card, history = parse_kuhn_info_set(info_set)
    dominant_action, dominant_prob = get_dominant_action(action_probs)

    card_strength = {
        "J": "weakest",
        "Q": "medium-strength",
        "K": "strongest",
    }.get(card, "unknown-strength")

    history_explanation = explain_kuhn_history(history)

    if dominant_prob >= 0.75:
        confidence = "The strategy strongly prefers"
    elif dominant_prob >= 0.55:
        confidence = "The strategy moderately prefers"
    else:
        confidence = "The strategy is mixed between actions, with a slight preference for"

    explanation = (
        f"At information set `{info_set}`, the player holds `{card}`, "
        f"which is the {card_strength} card in Kuhn Poker. "
        f"{history_explanation} "
        f"{confidence} `{dominant_action}` with probability {dominant_prob:.2%}. "
    )

    if card == "K":
        explanation += (
            "With the strongest card, betting or calling more often is usually reasonable "
            "because the hand has high showdown value."
        )
    elif card == "Q":
        explanation += (
            "With the middle card, the strategy often mixes actions because the hand can win "
            "against J but loses to K."
        )
    elif card == "J":
        explanation += (
            "With the weakest card, aggressive actions are usually bluffs, while passive actions "
            "avoid losing extra chips."
        )

    return explanation


def parse_kuhn_info_set(info_set: str) -> tuple[str, str]:
    """
    Parse Kuhn information set string.
    """
    if "|" not in info_set:
        return info_set, ""

    card, history = info_set.split("|", maxsplit=1)
    return card, history


def explain_kuhn_history(history: str) -> str:
    """
    Explain Kuhn Poker action history.
    """
    explanations = {
        "": "No previous action has occurred.",
        "p": "The previous player checked or passed.",
        "b": "The previous player bet.",
        "pb": "The first player checked, then the second player bet.",
        "pp": "Both players checked, leading to showdown.",
        "bb": "A bet was called, leading to a larger showdown pot.",
        "bp": "A bet was followed by a fold.",
        "pbp": "A check-bet-fold sequence occurred.",
        "pbb": "A check-bet-call sequence occurred, leading to showdown.",
    }

    return explanations.get(history, f"The previous action history is `{history}`.")


def explain_leduc_nashconv(nash_conv: float) -> str:
    """
    Explain NashConv value for Leduc Poker.
    """
    if nash_conv < 0.05:
        level = "very close to equilibrium"
    elif nash_conv < 0.2:
        level = "reasonably close to equilibrium"
    elif nash_conv < 1.0:
        level = "still improving but not yet close to equilibrium"
    else:
        level = "far from equilibrium and needs more CFR iterations"

    return (
        f"The latest NashConv is `{nash_conv:.6f}`. "
        f"This suggests the current average policy is {level}. "
        "In general, lower NashConv means the strategy is harder to exploit "
        "and closer to a Nash equilibrium."
    )


def explain_holdem_reward(avg_payoff: float) -> str:
    """
    Explain Hold'em average payoff against RandomAgent.
    """
    if avg_payoff > 0.05:
        level = "outperforming the random baseline"
    elif avg_payoff > 0:
        level = "slightly outperforming the random baseline"
    elif avg_payoff > -0.05:
        level = "roughly comparable to the random baseline"
    else:
        level = "underperforming the random baseline"

    return (
        f"The trained agent's average payoff is `{avg_payoff:.6f}`. "
        f"This means the agent is {level}. "
        "This result is an empirical benchmark, not a proof of full GTO optimality."
    )


def explain_action_abstraction() -> str:
    """
    Explain simplified Hold'em action abstraction.
    """
    return (
        "The simplified Hold'em environment uses action abstraction. "
        "Instead of allowing arbitrary bet sizes, the agent chooses from a small discrete set "
        "such as fold, check/call, raise half pot, raise pot, and all-in. "
        "This makes no-limit Hold'em more tractable for reinforcement learning."
    )


def summarize_experiment_result(result: Dict[str, Any]) -> str:
    """
    Produce a short explanation for an evaluation result JSON.
    """
    payoff = result.get("trained_agent_avg_payoff")

    if payoff is None:
        return "No trained agent payoff is available in this result."

    return explain_holdem_reward(float(payoff))