from src.solvers.kuhn_cfr import KuhnCFRTrainer


def test_kuhn_cfr_training_runs():
    trainer = KuhnCFRTrainer()

    avg_game_value = trainer.train(
        iterations=100,
        log_every=50,
    )

    assert isinstance(avg_game_value, float)
    assert len(trainer.node_map) > 0
    assert len(trainer.training_log) > 0


def test_kuhn_average_strategy_is_valid():
    trainer = KuhnCFRTrainer()
    trainer.train(iterations=100, log_every=50)

    strategy_table = trainer.get_average_strategy_table()

    assert len(strategy_table) > 0

    for _info_set, action_probs in strategy_table.items():
        total_prob = sum(action_probs.values())

        assert abs(total_prob - 1.0) < 1e-3

        for prob in action_probs.values():
            assert 0.0 <= prob <= 1.0