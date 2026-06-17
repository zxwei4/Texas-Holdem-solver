import json
from typing import Dict, Any, List, Set

import pyspiel
from open_spiel.python.algorithms import cfr
from open_spiel.python.algorithms import exploitability


class LeducOpenSpielCFRTrainer:
    """
    CFR trainer for Leduc Poker using OpenSpiel.

    Why OpenSpiel?
    - Leduc Poker has public cards and multiple betting rounds.
    - It is much closer to Texas Hold'em than Kuhn Poker.
    - OpenSpiel already provides a correct game implementation.
    """

    def __init__(self, game_name: str = "leduc_poker"):
        self.game_name = game_name
        self.game = pyspiel.load_game(game_name)
        self.solver = cfr.CFRSolver(self.game)
        self.training_log: List[Dict[str, float]] = []

    def train(self, iterations: int = 1000, log_every: int = 10) -> None:
        """
        Train CFR on Leduc Poker.

        Args:
            iterations: number of CFR iterations
            log_every: evaluate exploitability every N iterations
        """
        for i in range(1, iterations + 1):
            self.solver.evaluate_and_update_policy()

            if i % log_every == 0 or i == 1:
                avg_policy = self.solver.average_policy()
                nash_conv = exploitability.nash_conv(self.game, avg_policy)

                self.training_log.append(
                    {
                        "iteration": i,
                        "nash_conv": float(nash_conv),
                    }
                )

                print(
                    f"Iteration {i:>6} | "
                    f"NashConv: {nash_conv:.6f}"
                )

    def get_average_policy(self):
        """
        Return OpenSpiel average policy.
        """
        return self.solver.average_policy()

    def export_average_policy(self, max_states: int | None = None) -> Dict[str, Any]:
        """
        Export average policy into a readable JSON format.

        The key is an information state string.
        The value is action probabilities at that information state.

        Args:
            max_states:
                If None, export all information states.
                If an integer, only export the first N information states.
        """
        avg_policy = self.get_average_policy()
        result: Dict[str, Any] = {}
        visited_states: Set[str] = set()

        root_state = self.game.new_initial_state()
        self._traverse_and_collect_policy(
            state=root_state,
            policy=avg_policy,
            result=result,
            visited_states=visited_states,
            max_states=max_states,
        )

        return result

    def _traverse_and_collect_policy(
        self,
        state,
        policy,
        result: Dict[str, Any],
        visited_states: Set[str],
        max_states: int | None,
    ) -> None:
        """
        Traverse the game tree and collect average policy at each information state.
        """
        if max_states is not None and len(result) >= max_states:
            return

        if state.is_terminal():
            return

        if state.is_chance_node():
            for action, _prob in state.chance_outcomes():
                child = state.child(action)
                self._traverse_and_collect_policy(
                    state=child,
                    policy=policy,
                    result=result,
                    visited_states=visited_states,
                    max_states=max_states,
                )
            return

        current_player = state.current_player()

        # Leduc Poker is turn-based, not simultaneous.
        info_state = state.information_state_string(current_player)

        if info_state not in visited_states:
            visited_states.add(info_state)

            action_probs = policy.action_probabilities(state, current_player)

            readable_action_probs = {}
            for action, prob in action_probs.items():
                action_name = self.game.action_to_string(current_player, action)
                readable_action_probs[action_name] = round(float(prob), 6)

            result[info_state] = {
                "player": int(current_player),
                "action_probabilities": readable_action_probs,
            }

        for action in state.legal_actions(current_player):
            child = state.child(action)
            self._traverse_and_collect_policy(
                state=child,
                policy=policy,
                result=result,
                visited_states=visited_states,
                max_states=max_states,
            )

    def save_policy_json(self, path: str, max_states: int | None = None) -> None:
        """
        Save average policy to JSON.
        """
        policy_dict = self.export_average_policy(max_states=max_states)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(policy_dict, f, indent=2, ensure_ascii=False)

    def save_training_log_json(self, path: str) -> None:
        """
        Save training log to JSON.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.training_log, f, indent=2, ensure_ascii=False)