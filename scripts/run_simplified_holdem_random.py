import argparse
import json
import os
import pprint

from src.envs.holdem_env import (
    make_simplified_holdem_env,
    make_random_agents,
    summarize_state,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_hands", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    env = make_simplified_holdem_env(seed=args.seed)

    print("Simplified Hold'em environment loaded.")
    print(f"Number of players: {env.num_players}")
    print(f"Number of actions: {env.num_actions}")

    state, player_id = env.reset()

    print("\nSample initial state summary:")
    pprint.pprint(summarize_state(state))

    agents = make_random_agents(env)
    env.set_agents(agents)

    total_payoffs = [0.0 for _ in range(env.num_players)]
    hand_logs = []

    for hand_id in range(1, args.num_hands + 1):
        trajectories, payoffs = env.run(is_training=False)

        payoffs = [float(x) for x in payoffs]
        total_payoffs = [
            total_payoffs[i] + payoffs[i]
            for i in range(env.num_players)
        ]

        if hand_id <= 5:
            hand_logs.append(
                {
                    "hand_id": hand_id,
                    "payoffs": payoffs,
                    "perfect_information": env.get_perfect_information(),
                }
            )

    avg_payoffs = [
        total_payoffs[i] / args.num_hands
        for i in range(env.num_players)
    ]

    result = {
        "num_hands": args.num_hands,
        "total_payoffs": total_payoffs,
        "avg_payoffs": avg_payoffs,
        "sample_hands": hand_logs,
    }

    out_path = os.path.join(args.out_dir, "simplified_holdem_random_baseline.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print("\nRandom baseline finished.")
    print(f"Average payoffs: {avg_payoffs}")
    print(f"Saved result to: {out_path}")


if __name__ == "__main__":
    main()