import pytest

torch = pytest.importorskip("torch")
from torch import nn

from src.evaluation.cyclegan_preservation import CycleGANPreservationHooks
from src.models.cyclegan import CycleGAN
from src.training.checkpoint_manager import CheckpointManager
from src.training.cyclegan_trainer import CycleGANTrainer
from src.training.losses import (
    AdversarialLoss,
    cycle_consistency_loss,
    identity_loss,
)


def _small_model():
    model = CycleGAN(
        generator_filters=4,
        discriminator_filters=4,
        residual_blocks=1,
        discriminator_layers=1,
    )
    model.initialize_weights()
    return model


def test_cyclegan_forward_shapes_and_patchgan_outputs():
    model = _small_model()
    real_a = torch.randn(2, 3, 64, 64)
    real_b = torch.randn(2, 3, 64, 64)

    translated = model(real_a, real_b)
    patch_scores = model.D_A(real_a)

    assert translated["fake_B"].shape == real_a.shape
    assert translated["rec_A"].shape == real_a.shape
    assert translated["fake_A"].shape == real_b.shape
    assert translated["rec_B"].shape == real_b.shape
    assert patch_scores.shape[1] == 1
    assert patch_scores.shape[-2] < real_a.shape[-2]
    assert patch_scores.shape[-1] < real_a.shape[-1]
    assert any(isinstance(layer, nn.InstanceNorm2d) for layer in model.G_A2B.modules())
    assert any(isinstance(layer, nn.InstanceNorm2d) for layer in model.D_A.modules())


def test_cycle_and_identity_losses_and_adversarial_modes():
    real = torch.ones(2, 3, 8, 8)
    same = real.clone()
    different = torch.zeros_like(real)

    assert cycle_consistency_loss(same, real).item() == 0
    assert identity_loss(different, real).item() == 1
    assert AdversarialLoss("lsgan")(torch.ones(1), True).item() == 0
    assert AdversarialLoss("lsgan")(torch.zeros(1), True).item() == 1
    assert torch.isfinite(AdversarialLoss("vanilla")(torch.zeros(1), True))
    with pytest.raises(ValueError, match="GAN mode"):
        AdversarialLoss("unsupported")


def test_preservation_hooks_report_unconfigured_metrics_and_identity_l1():
    model = _small_model()
    real_a = torch.zeros(1, 3, 32, 32)
    real_b = torch.zeros(1, 3, 32, 32)

    metrics = CycleGANPreservationHooks().evaluate(model, real_a, real_b)

    assert metrics["geometry_preservation"]["status"] == "not_configured"
    assert metrics["geometry_preservation"]["metrics"] is None
    assert metrics["perceptual_similarity"]["status"] == "not_configured"
    assert metrics["identity_consistency"]["mean_l1"] >= 0


def test_preservation_hooks_accept_external_geometry_and_perceptual_metrics():
    model = _small_model()
    inputs = torch.zeros(1, 3, 32, 32)
    hooks = CycleGANPreservationHooks(
        geometry_metric=lambda source, generated: 0.75,
        perceptual_metric=lambda source, generated: torch.tensor(0.9),
    )

    metrics = hooks.evaluate(model, inputs, inputs)

    assert metrics["geometry_preservation"]["metrics"]["day_to_night"] == 0.75
    assert metrics["perceptual_similarity"]["metrics"]["night_to_day"] == pytest.approx(
        0.9
    )


def test_one_batch_training_saves_samples_and_resumable_checkpoint(tmp_path):
    torch.manual_seed(4)
    model = _small_model()
    initial_weight = model.G_A2B.model[1].weight.detach().clone()
    checkpoint_manager = CheckpointManager(tmp_path / "checkpoints")
    trainer = CycleGANTrainer(
        model,
        device="cpu",
        learning_rate=1e-4,
        lambda_cycle=2.0,
        lambda_identity=1.0,
        epochs=1,
        scheduler="constant",
        checkpoint_manager=checkpoint_manager,
        checkpoint_every_epochs=1,
        sample_dir=tmp_path / "samples",
        checkpoint_metadata={
            "model": {"generator_filters": 4, "residual_blocks": 1}
        },
    )
    train_batch = [
        {
            "A": torch.rand(1, 32, 32, 3) * 2 - 1,
            "B": torch.rand(1, 32, 32, 3) * 2 - 1,
        }
    ]

    history = trainer.fit(train_batch, validation_loader=train_batch)

    assert len(history) == 1
    assert history[0]["generator"] > 0
    assert history[0]["evaluation"]["status"] == "measured"
    assert (
        history[0]["evaluation"]["geometry_preservation"]["status"]
        == "not_configured"
    )
    assert (
        history[0]["evaluation"]["identity_consistency"]["metrics"]["mean_l1"]
        >= 0
    )
    assert trainer.global_step == 1
    assert not torch.equal(initial_weight, model.G_A2B.model[1].weight)
    assert checkpoint_manager.latest_path.is_file()
    assert (tmp_path / "checkpoints" / "epoch_0001.pt").is_file()
    assert (tmp_path / "samples" / "epoch_0001.png").is_file()
    assert (tmp_path / "samples" / "evaluation_0001.json").is_file()
    checkpoint = checkpoint_manager.load(restore_rng=False)
    assert checkpoint["config"]["model"]["generator_filters"] == 4


def test_checkpoint_save_load_restores_model_optimizer_and_rng(tmp_path):
    torch.manual_seed(13)
    model = _small_model()
    manager = CheckpointManager(tmp_path / "checkpoints")
    trainer = CycleGANTrainer(
        model,
        device="cpu",
        epochs=1,
        scheduler="constant",
        checkpoint_manager=manager,
    )
    state = trainer._checkpoint_state(epoch=1, epoch_complete=True)
    manager.save(state)
    expected_weight = model.G_A2B.model[1].weight.detach().clone()
    with torch.no_grad():
        model.G_A2B.model[1].weight.add_(1)
    trainer.fit([], resume=True)

    assert torch.equal(expected_weight, model.G_A2B.model[1].weight)


def test_checkpoint_manager_round_trips_payload(tmp_path):
    manager = CheckpointManager(tmp_path / "state")
    manager.save({"epoch": 3, "weights": torch.tensor([1.0, 2.0])})

    state = manager.load(map_location="cpu", restore_rng=False)

    assert state["epoch"] == 3
    assert torch.equal(state["weights"], torch.tensor([1.0, 2.0]))


def test_incomplete_checkpoint_restarts_the_interrupted_epoch(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoints")
    interrupted_trainer = CycleGANTrainer(
        _small_model(),
        device="cpu",
        epochs=2,
        scheduler="constant",
        checkpoint_manager=manager,
    )
    manager.save(interrupted_trainer._checkpoint_state(epoch=2, epoch_complete=False))
    resumed_trainer = CycleGANTrainer(
        _small_model(),
        device="cpu",
        epochs=2,
        scheduler="constant",
        checkpoint_manager=manager,
    )

    start_epoch = resumed_trainer._restore_checkpoint()

    assert start_epoch == 1
