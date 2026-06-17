import json
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


CARDS = ["J", "Q", "K"]
CARD_RANK = {"J": 0, "Q": 1, "K": 2}

ACTIONS = ["p", "b"]
ACTION_NAMES = {
    "p": "pass/check/fold",
    "b": "bet/call",
}


@dataclass
class KuhnNode:
    """
    One information set in Kuhn Poker.

    info_set example:
        "J|"   means player holds J at root
        "K|p"  means player holds K after previous player checked
        "Q|pb" means player holds Q after check-bet sequence
    """

    info_set: str
    regret_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(ACTIONS)))
    strategy_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(ACTIONS)))

    def get_strategy(self, realization_weight: float) -> np.ndarray:
        """
        Regret matching:
        Use positive cumulative regrets to form current mixed strategy.
        """
        positive_regrets = np.maximum(self.regret_sum, 0)
        normalizing_sum = positive_regrets.sum()

        if normalizing_sum > 0:
            strategy = positive_regrets / normalizing_sum
        else:
            strategy = np.ones(len(ACTIONS)) / len(ACTIONS)

        self.strategy_sum += realization_weight * strategy
        return strategy

    def get_average_strategy(self) -> np.ndarray:
        """
        Average strategy over training.
        This is the policy CFR usually returns.
        """
        normalizing_sum = self.strategy_sum.sum()

        if normalizing_sum > 0:
            return self.strategy_sum / normalizing_sum

        return np.ones(len(ACTIONS)) / len(ACTIONS)


class KuhnCFRTrainer:
    """
    Counterfactual Regret Minimization solver for Kuhn Poker.

    Kuhn Poker rules:
    - Deck has 3 cards: J, Q, K.
    - Each player antes 1 chip.
    - Each player receives 1 private card.
    - One betting round.
    - Available actions are:
        p = pass/check/fold depending on history
        b = bet/call depending on history
    """

    def __init__(self):
        self.node_map: Dict[str, KuhnNode] = {}
        self.training_log: List[Dict[str, float]] = []

    def train(self, iterations: int = 10000, log_every: int = 100) -> float:
        """
        Train CFR for a given number of iterations.

        Returns:
            Average game value for player 0.
        """
        all_deals = list(itertools.permutations(CARDS, 2))
        cumulative_utility = 0.0

        for i in range(1, iterations + 1):
            iteration_utility = 0.0

            for cards in all_deals:
                iteration_utility += self._cfr(cards=cards, history="", p0=1.0, p1=1.0)

            iteration_utility /= len(all_deals)
            cumulative_utility += iteration_utility

            if i % log_every == 0 or i == 1:
                avg_game_value = cumulative_utility / i
                self.training_log.append(
                    {
                        "iteration": i,
                        "avg_game_value_player0": avg_game_value,
                    }
                )

        return cumulative_utility / iterations

    def _cfr(
        self,
        cards: Tuple[str, str],
        history: str,
        p0: float,
        p1: float,
    ) -> float:
        """
        Recursive CFR.

        Args:
            cards: tuple like ("J", "K")
            history: betting history string
            p0: reach probability of player 0
            p1: reach probability of player 1

        Returns:
            Utility for the current player at this node.
        """
        plays = len(history)
        player = plays % 2
        opponent = 1 - player

        if self._is_terminal(history):
            return self._terminal_utility(cards, history)

        info_set = f"{cards[player]}|{history}"

        if info_set not in self.node_map:
            self.node_map[info_set] = KuhnNode(info_set=info_set)

        node = self.node_map[info_set]

        realization_weight = p0 if player == 0 else p1
        strategy = node.get_strategy(realization_weight)

        action_utils = np.zeros(len(ACTIONS))
        node_utility = 0.0

        for action_idx, action in enumerate(ACTIONS):
            next_history = history + action

            if player == 0:
                action_utils[action_idx] = -self._cfr(
                    cards=cards,
                    history=next_history,
                    p0=p0 * strategy[action_idx],
                    p1=p1,
                )
            else:
                action_utils[action_idx] = -self._cfr(
                    cards=cards,
                    history=next_history,
                    p0=p0,
                    p1=p1 * strategy[action_idx],
                )

            node_utility += strategy[action_idx] * action_utils[action_idx]

        regrets = action_utils - node_utility

        for action_idx in range(len(ACTIONS)):
            if player == 0:
                node.regret_sum[action_idx] += p1 * regrets[action_idx]
            else:
                node.regret_sum[action_idx] += p0 * regrets[action_idx]

        return node_utility

    def _is_terminal(self, history: str) -> bool:
        """
        Terminal histories:
            pp   = check-check, showdown
            bp   = bet-fold
            bb   = bet-call, showdown
            pbp  = check-bet-fold
            pbb  = check-bet-call, showdown
        """
        return history in {"pp", "bp", "bb", "pbp", "pbb"}

    def _terminal_utility(self, cards: Tuple[str, str], history: str) -> float:
        """
        Utility is returned from the perspective of the current player,
        where current player = len(history) % 2.
        """
        plays = len(history)
        player = plays % 2
        opponent = 1 - player

        player_card = cards[player]
        opponent_card = cards[opponent]

        # check-check showdown
        if history == "pp":
            return 1.0 if CARD_RANK[player_card] > CARD_RANK[opponent_card] else -1.0

        # bet-fold
        if history in {"bp", "pbp"}:
            return 1.0

        # bet-call showdown
        if history in {"bb", "pbb"}:
            return 2.0 if CARD_RANK[player_card] > CARD_RANK[opponent_card] else -2.0

        raise ValueError(f"Unknown terminal history: {history}")

    def get_average_strategy_table(self) -> Dict[str, Dict[str, float]]:
        """
        Return readable average strategy table.
        """
        strategy_table = {}

        for info_set, node in sorted(self.node_map.items()):
            avg_strategy = node.get_average_strategy()
            strategy_table[info_set] = {
                ACTION_NAMES[ACTIONS[i]]: round(float(avg_strategy[i]), 4)
                for i in range(len(ACTIONS))
            }

        return strategy_table

    def save_strategy(self, path: str) -> None:
        """
        Save average strategy to JSON.
        """
        strategy_table = self.get_average_strategy_table()

        with open(path, "w", encoding="utf-8") as f:
            json.dump(strategy_table, f, indent=2, ensure_ascii=False)