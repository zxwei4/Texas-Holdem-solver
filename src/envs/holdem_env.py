from dataclasses import dataclass
from typing import Any, Dict, List

import rlcard
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed


ACTION_ID_TO_NAME = {
    0: "fold",
    1: "check_call",
    2: "raise_half_pot",
    3: "raise_pot",
    4: "all_in",
}


@dataclass
class SimplifiedHoldemConfig:
    """
    Simplified Hold'em config.

    We use RLCard's no-limit-holdem environment as the base environment.
    The simplification mainly comes from action abstraction:
        0: fold
        1: check
        2: call
        3: raise half pot
        4: raise full pot
        5: all in
    """

    seed: int = 42


def make_simplified_holdem_env(seed: int = 42):
    """
    Create a two-player simplified no-limit Texas Hold'em environment.
    """
    set_seed(seed)

    env = rlcard.make(
        "no-limit-holdem",
        config={
            "seed": seed,
        },
    )

    return env


def make_random_agents(env):
    """
    Create random agents for all players.
    Useful for smoke tests and baseline evaluation.
    """
    return [RandomAgent(num_actions=env.num_actions) for _ in range(env.num_players)]


def decode_legal_actions(state: Dict[str, Any]) -> List[str]:
    """
    Convert legal action IDs into readable action names.
    """
    legal_action_ids = list(state.get("legal_actions", {}).keys())
    return [ACTION_ID_TO_NAME.get(action_id, str(action_id)) for action_id in legal_action_ids]


def summarize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return a readable summary of an RLCard state.
    """
    obs = state.get("obs")
    raw_obs = state.get("raw_obs", {})
    legal_action_ids = list(state.get("legal_actions", {}).keys())

    return {
        "obs_shape": list(obs.shape) if hasattr(obs, "shape") else None,
        "legal_action_ids": legal_action_ids,
        "legal_actions": decode_legal_actions(state),
        "raw_legal_actions": state.get("raw_legal_actions"),
        "raw_obs": raw_obs,
    }