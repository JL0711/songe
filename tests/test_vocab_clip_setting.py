"""vocab_clip is checked when config.toml is read, not at the first training step."""

import pytest

from songe.config import Config


def load(tmp_path, line):
    (tmp_path / "config.toml").write_text(line + "\n")
    return Config.load(tmp_path)


@pytest.mark.parametrize("line,value", [
    ("vocab_clip = 0", 0), ("vocab_clip = 0.0", 0.0), ("vocab_clip = 1.0", 1.0),
    ("vocab_clip = 0.25", 0.25), ("vocab_clip = -1", -1), ("vocab_clip = 1e30", 1e30),
])
def test_numbers_are_taken(tmp_path, line, value):
    assert load(tmp_path, line).vocab_clip == value


@pytest.mark.parametrize("line", [
    'vocab_clip = "0"', "vocab_clip = true", "vocab_clip = inf", "vocab_clip = -inf",
    "vocab_clip = nan", "vocab_clip = 1e39", "vocab_clip = [1]",
])
def test_anything_else_is_refused_with_its_name(tmp_path, line):
    with pytest.raises(ValueError, match="vocab_clip"):
        load(tmp_path, line)


def test_what_cannot_be_written_back_is_never_saved(config, tmp_path):
    config.vocab_clip = float("inf")
    with pytest.raises(ValueError, match="vocab_clip"):
        config.save(tmp_path)
    assert not (tmp_path / "config.toml").exists()
