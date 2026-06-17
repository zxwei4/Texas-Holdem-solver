import argparse
import json
import os
from datetime import datetime

import torch

import rlcard
from rlcard.agents import RandomAgent
from rlcard.utils import (
    get_device,
    set_seed,
    tournament,
)


def load_agent(model_path: str, device):
    """
    Load a saved RLCard agent.

    PyTorch newer versions may default to weights_only=True,
    so we explicitly use weights_only=False when available.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train the NFSP agent first."
        )

    try:
        agent = torch.load(
            model_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        agent = torch.load(
            model_path,
            map_location=device,
        )

    return agent


def evaluate_agent_vs_random(
    model_path: str,
    num_games: int,
    seed: int,
    agent_seat: int,
):
    """
    Evaluate a trained agent against RandomAgent.

    Args:
        model_path:
            Path to saved NFSP model.
        num_games:
            Number of evaluation games.
        seed:
            Random seed.
        agent_seat:
            0 means trained agent plays as Player 0.
            1 means trained agent plays as Player 1.
    """
    set_seed(seed)
    device = get_device()

    env = rlcard.make(
        "no-limit-holdem",
        config={
            "seed": seed,
        },
    )

    trained_agent = load_agent(model_path, device)
    random_agent = RandomAgent(num_actions=env.num_actions)

    if agent_seat == 0:
        agents = [trained_agent, random_agent]
    elif agent_seat == 1:
        agents = [random_agent, trained_agent]
    else:
        raise ValueError("agent_seat must be 0 or 1.")

    env.set_agents(agents)

    print("Evaluation environment loaded.")
    print(f"Game: no-limit-holdem")
    print(f"Number of players: {env.num_players}")
    print(f"Number of actions: {env.num_actions}")
    print(f"Agent seat: Player {agent_seat}")
    print(f"Number of evaluation games: {num_games}")

    avg_payoffs = tournament(
        env,
        num_games,
    )

    avg_payoffs = [float(x) for x in avg_payoffs]
    trained_agent_avg_payoff = avg_payoffs[agent_seat]

    result = {
        "timestamp": datetime.now().isoformat(),
        "game": "no-limit-holdem",
        "model_path": model_path,
        "num_games": num_games,
        "seed": seed,
        "agent_seat": agent_seat,
        "avg_payoffs": {
            "player_0": avg_payoffs[0],
            "player_1": avg_payoffs[1],
        },
        "trained_agent_avg_payoff": trained_agent_avg_payoff,
        "opponent": "RandomAgent",
    }

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        default="experiments/simplified_holdem_nfsp/nfsp_player0_model.pth",
    )
    parser.add_argument(
        "--num_games",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--agent_seat",
        type=int,
        default=0,
        choices=[0, 1],
        help="0 means trained agent plays as Player 0, 1 means Player 1.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results",
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    result = evaluate_agent_vs_random(
        model_path=args.model_path,
        num_games=args.num_games,
        seed=args.seed,
        agent_seat=args.agent_seat,
    )

    out_path = os.path.join(
        args.out_dir,
        f"holdem_eval_vs_random_seat{args.agent_seat}.json",
    )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nEvaluation finished.")
    print(f"Average payoffs: {result['avg_payoffs']}")
    print(
        f"Trained agent average payoff: "
        f"{result['trained_agent_avg_payoff']:.6f}"
    )
    print(f"Saved result to: {out_path}")


if __name__ == "__main__":
    main()