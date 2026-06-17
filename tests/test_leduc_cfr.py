import pytest


def test_leduc_openspiel_cfr_smoke_test():
    pytest.importorskip("pyspiel")
    pytest.importorskip("open_spiel")

    from src.solvers.leduc_cfr import LeducOpenSpielCFRTrainer

    trainer = LeducOpenSpielCFRTrainer(game_name="leduc_poker")

    trainer.train(
        iterations=2,
        log_every=1,
    )

    assert len(trainer.training_log) == 2

    latest = trainer.training_log[-1]

    assert "iteration" in latest
    assert "nash_conv" in latest
    assert latest["nash_conv"] >= 0