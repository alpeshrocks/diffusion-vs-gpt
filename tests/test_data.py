from pathlib import Path

import pytest
import torch

from dvg.cli import build_parser
from dvg.data import (
    DEV_TOKENS,
    dev_starts,
    frozen_starts,
    load_streams,
    read_eval_set,
    story_starts,
    tokenizer_path,
    write_eval_set,
)
from dvg.model import diffusion_config, gpt_config
from dvg.tokenizer import BPETokenizer


def test_story_starts_follow_end_tokens() -> None:
    stream = torch.tensor([5, 9, 5, 5, 9, 5, 5, 5, 5])
    assert story_starts(stream, 9, 0, 3) == [2, 5]
    assert story_starts(stream, 9, 3, 3) == [5]


def test_frozen_set_avoids_the_development_region(use_sibling: Path, tmp_path: Path) -> None:
    val = load_streams().val
    end = BPETokenizer.load(tokenizer_path()).special_id("<|endoftext|>")
    starts = frozen_starts(val, end, 50, 257, 2026)
    assert len(starts) == 50 and min(starts) >= DEV_TOKENS
    assert all(val[s - 1] == end for s in starts)
    assert starts == frozen_starts(val, end, 50, 257, 2026)
    development = dev_starts(val, end, 10, 257)
    assert len(development) == 10 and all(s + 257 <= DEV_TOKENS for s in development)
    write_eval_set(tmp_path / "e.json", starts, 257, 2026)
    assert read_eval_set(tmp_path / "e.json") == starts


def test_the_two_models_differ_only_in_two_switches() -> None:
    gpt, diffusion = gpt_config().to_dict(), diffusion_config().to_dict()
    assert {k for k in gpt if gpt[k] != diffusion[k]} == {"causal", "mask_token"}


def test_cli_parses_every_command() -> None:
    parser = build_parser()
    assert parser.parse_args(["work", "--budget", "10"]).budget == 10
    assert parser.parse_args(["train", "--kind", "diffusion", "--seed", "1"]).stage == "pretrain"
    assert parser.parse_args(["demo", "--no-write"]).no_write
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--kind", "bert", "--seed", "0"])


def test_toy_streams_share_words_but_not_order() -> None:
    from dvg.toy import WORD_LENGTH, toy_stream, train_toy

    train, test = toy_stream(1), toy_stream(1, held_out=True)
    words = {
        tuple(train[i : i + WORD_LENGTH].tolist()) for i in range(0, train.numel(), WORD_LENGTH)
    }
    assert {tuple(test[i : i + WORD_LENGTH].tolist()) for i in range(0, 400, WORD_LENGTH)} <= words
    assert not torch.equal(train, test)
    assert train_toy("diffusion-unweighted", 0, 2) > 0
