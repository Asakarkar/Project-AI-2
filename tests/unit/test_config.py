from pathlib import Path

import pytest

from src.utils.config import ConfigError, _expand_environment, load_config, validate_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("profile", "expected_batch", "expected_image_size"),
    [("local", 2, 128), ("dgx", 32, 512)],
)
def test_profiles_load_and_validate(profile, expected_batch, expected_image_size):
    config = load_config(profile, ROOT / "configs")

    assert config["runtime"]["profile"] == profile
    assert config["data"]["batch_size"] == expected_batch
    assert config["data"]["image_size"] == expected_image_size
    assert config["paths"]["checkpoints"]
    expected_root = "datasets/sample" if profile == "local" else "datasets"
    assert config["data"]["root"] == expected_root


def test_environment_values_override_defaults(monkeypatch):
    monkeypatch.setenv("WILDLIFE_DATA_ROOT", "D:/wildlife-data")
    config = load_config("local", ROOT / "configs")

    assert config["data"]["root"] == "D:/wildlife-data"


def test_missing_required_environment_variable_is_explicit(monkeypatch):
    monkeypatch.delenv("REQUIRED_TEST_PATH", raising=False)

    with pytest.raises(ConfigError, match="REQUIRED_TEST_PATH"):
        _expand_environment("${REQUIRED_TEST_PATH}")


def test_invalid_batch_size_is_rejected():
    config = load_config("local", ROOT / "configs")
    config["data"]["batch_size"] = 0

    with pytest.raises(ConfigError, match="data.batch_size"):
        validate_config(config)


def test_invalid_split_fractions_are_rejected():
    config = load_config("local", ROOT / "configs")
    config["data"]["split"]["test"] = 0.4

    with pytest.raises(ConfigError, match="fractions must sum to 1"):
        validate_config(config)


def test_invalid_cyclegan_architecture_settings_are_rejected():
    config = load_config("local", ROOT / "configs")
    config["cyclegan"]["model"]["generator_filters"] = 0

    with pytest.raises(ConfigError, match="cyclegan.model.generator_filters"):
        validate_config(config)
