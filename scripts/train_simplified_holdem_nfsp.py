import argparse
import csv
import os

import matplotlib.pyplot as plt
import torch

import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents import NFSPAgent
from rlcard.utils import (
    get_device,
    reorganize,
    set_seed,
    tournament,
)


def plot_curve(log_rows, out_dir: str):
    episodes = [row["episode"] for row in log_rows]
    rewards = [row["eval_reward_vs_random"] for row in log_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(episodes, rewards, label="NFSP Agent vs Random")
    plt.xlabel("Training Episodes")
    plt.ylabel("Average Payoff")
    plt.title("Simplified Hold'em NFSP Training")
    plt.legend()
    plt.grid(True, alpha=0.3)

    path = os.path.join(out_dir, "simplified_holdem_nfsp_curve.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved training curve to: {path}")


def save_log_csv(log_rows, out_dir: str):
    path = os.path.join(out_dir, "simplified_holdem_nfsp_log.csv")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode",
                "eval_reward_vs_random",
            ],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"Saved training log to: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--evaluate_every", type=int, default=100)
    parser.add_argument("--num_eval_games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="experiments/simplified_holdem_nfsp",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    set_seed(args.seed)
    device = get_device()

    print(f"Using device: {device}")

    env = rlcard.make(
        "no-limit-holdem",
        config={
            "seed": args.seed,
        },
    )

    eval_env = rlcard.make(
        "no-limit-holdem",
        config={
            "seed": args.seed + 1,
        },
    )

    print("Environment loaded.")
    print(f"Players: {env.num_players}")
    print(f"Actions: {env.num_actions}")
    print(f"State shape: {env.state_shape}")

    agents = []

    for player_id in range(env.num_players):
        agent = NFSPAgent(
            num_actions=env.num_actions,
            state_shape=env.state_shape[0],
            hidden_layers_sizes=[args.hidden_size, args.hidden_size],
            q_mlp_layers=[args.hidden_size, args.hidden_size],
            device=device,
        )
        agents.append(agent)

    env.set_agents(agents)

    # Evaluate player 0 against a random agent.
    eval_env.set_agents(
        [
            agents[0],
            RandomAgent(num_actions=eval_env.num_actions),
        ]
    )

    log_rows = []

    print("\nStart NFSP self-play training...")

    for episode in range(1, args.num_episodes + 1):
        for agent in agents:
            agent.sample_episode_policy()

        trajectories, payoffs = env.run(is_training=True)
        trajectories = reorganize(trajectories, payoffs)

        for player_id in range(env.num_players):
            for transition in trajectories[player_id]:
                agents[player_id].feed(transition)

        if episode == 1 or episode % args.evaluate_every == 0:
            eval_reward = tournament(
                eval_env,
                args.num_eval_games,
            )[0]

            row = {
                "episode": episode,
                "eval_reward_vs_random": float(eval_reward),
            }
            log_rows.append(row)

            print(
                f"Episode {episode:>6} | "
                f"Eval reward vs random: {eval_reward:.6f}"
            )

    save_log_csv(log_rows, args.out_dir)
    plot_curve(log_rows, args.out_dir)

    model_path = os.path.join(args.out_dir, "nfsp_player0_model.pth")
    torch.save(agents[0], model_path)

    print("\nTraining finished.")
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()