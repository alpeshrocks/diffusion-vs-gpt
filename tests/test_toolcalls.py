import json
from pathlib import Path

import pytest

from dvg.data import tokenizer_path
from dvg.tokenizer import BPETokenizer
from dvg.toolcalls import ITEMS_PER_CONDITION, build_items, finetune_streams, serialize, split


def test_split_keeps_test_requests_out_of_training() -> None:
    train, test = split()
    assert not {e.request for e in train} & {e.request for e in test}
    call = json.loads(serialize(test[0]))
    assert set(call) == {"name", "arguments"}


@pytest.mark.parametrize("condition", ["value_gap", "name_gap"])
def test_items_are_clean_token_spans(use_sibling: Path, condition: str) -> None:
    tokenizer = BPETokenizer.load(tokenizer_path())
    items, skipped = build_items(tokenizer, condition)  # type: ignore[arg-type]
    assert len(items) == ITEMS_PER_CONDITION and skipped == 0
    end = tokenizer.special_id("<|endoftext|>")
    for item in items[:50]:
        assert len(item.sequence) == 256
        assert tokenizer.decode(item.gap) == item.gap_text
        assert item.context[-1] == end and item.suffix[-1] == end
        text = tokenizer.decode(item.prefix + item.gap + item.suffix[:-1])
        if condition == "name_gap":
            assert text.startswith('{"name":"') and "\n" not in text
        else:
            assert "\n" in text
        json.loads(text.split("\n")[-1])


def test_finetune_streams_hold_both_formats(use_sibling: Path) -> None:
    tokenizer = BPETokenizer.load(tokenizer_path())
    train, val = finetune_streams(tokenizer)
    text = tokenizer.decode(train[:3000].tolist())
    calls = text.split("<|endoftext|>")[:-1]
    with_request = sum("\n" in c for c in calls)
    assert 0 < with_request < len(calls)
    assert val.numel() > 0
