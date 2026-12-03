"""Public configuration factories accept application-defined constructors."""

from dataclasses import dataclass

import pytest

from nerfstudio.configs.base_config import InstantiateConfig


@dataclass
class BatchConfig(InstantiateConfig):
    label: str = "scene"
    count: int = 2


@dataclass
class Batch:
    config: BatchConfig
    offset: int = 0

    def values(self):
        return [(self.config.label, self.offset + index) for index in range(self.config.count)]


@pytest.mark.parametrize(
    ("label", "count", "offset", "expected"),
    [
        ("scene", 2, 0, [("scene", 0), ("scene", 1)]),
        ("", 0, 3, []),
        ("a", 1, -2, [("a", -2)]),
        ("café", 3, 1000000, [("café", 1000000), ("café", 1000001), ("café", 1000002)]),
    ],
)
def test_setup_passes_config_and_keyword_arguments(label, count, offset, expected):
    config = BatchConfig(Batch, label=label, count=count)
    batch = config.setup(offset=offset)
    assert isinstance(batch, Batch)
    assert batch.values() == expected


def test_setup_uses_constructor_defaults_and_can_be_called_again():
    config = BatchConfig(Batch)
    assert config.setup().values() == [("scene", 0), ("scene", 1)]
    assert config.setup(offset=8).values() == [("scene", 8), ("scene", 9)]
    assert config.setup().values() == [("scene", 0), ("scene", 1)]


def test_constructor_argument_failure_does_not_poison_config():
    config = BatchConfig(Batch, label="retry", count=1)
    with pytest.raises(TypeError):
        config.setup(unknown_option=True)
    assert config.setup(offset=4).values() == [("retry", 4)]


def test_setup_preserves_callable_results_and_exceptions():
    def build(config, *, count=0):
        if count < 0:
            raise ValueError("count must be nonnegative")
        return [config.label] * count

    config = BatchConfig(build, label="tile")
    first = config.setup(count=2)
    assert first == ["tile", "tile"]
    first.append("changed by caller")
    with pytest.raises(ValueError, match="^count must be nonnegative$"):
        config.setup(count=-1)
    assert config.setup() == []
    assert config.setup(count=1) == ["tile"]
    assert config.setup(count=2) == ["tile", "tile"]
