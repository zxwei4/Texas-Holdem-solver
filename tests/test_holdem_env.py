from src.envs.holdem_env import (
    make_simplified_holdem_env,
    make_random_agents,
    summarize_state,
)


def test_holdem_env_reset():
    env = make_simplified_holdem_env(seed=42)

    state, player_id = env.reset()
    summary = summarize_state(state)

    assert env.num_players == 2
    assert env.num_actions in [5, 6]
    assert player_id in [0, 1]
    assert "legal_action_ids" in summary
    assert len(summary["legal_action_ids"]) > 0


def test_holdem_random_agents_can_play_one_hand():
    env = make_simplified_holdem_env(seed=42)
    agents = make_random_agents(env)

    env.set_agents(agents)

    trajectories, payoffs = env.run(is_training=False)

    assert len(payoffs) == env.num_players
    assert len(trajectories) == env.num_players

    for payoff in payoffs:
        assert isinstance(float(payoff), float)