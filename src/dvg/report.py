"""Turn raw rows into tables. Needs no model and no GPU; every number traces to `results/raw`."""

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dvg.evaluate import GAP, PROMPT, WINDOW, read_rows
from dvg.metrics import bootstrap_mean, distinct, js_divergence, mean, repetition, wilson
from dvg.synth import generate_split
from dvg.toolcalls import CONDITIONS, SPLIT_SEED, TEST_POOL

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
LABELS = {
    "gpt": "GPT",
    "diffusion": "Diffusion",
    "gpt-long": "GPT, 2,500 steps",
    "diffusion-long": "Diffusion, 2,500 steps",
    "trigram": "Trigram baseline",
}


def _load(results: Path, task: str) -> dict[tuple[str, str], dict[int, list[dict[str, Any]]]]:
    """Rows grouped as {(kind, config): {seed: rows}}."""
    grouped: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = {}
    for path in sorted((results / "raw" / task).glob("*.jsonl")):
        rows = read_rows(path)
        if not rows:
            continue
        key = (rows[0]["kind"], rows[0]["config"])
        grouped.setdefault(key, {})[rows[0]["seed"]] = rows
    return grouped


def _scores(results: Path, name: str, field: str) -> list[float]:
    return [r[field] for r in read_rows(results / "raw" / "scores" / f"{name}.jsonl")]


def _stat(groups: Sequence[Sequence[float]]) -> dict[str, Any]:
    per_seed = [mean(g) for g in groups]
    low, high = bootstrap_mean(groups)
    return {
        "mean": mean(per_seed),
        "per_seed": per_seed,
        "ci95": [low, high],
        "n_per_seed": [len(g) for g in groups],
    }


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _ci(stat: dict[str, Any], digits: int = 2) -> str:
    low, high = stat["ci95"]
    return f"{_fmt(stat['mean'], digits)} ({_fmt(low, digits)} to {_fmt(high, digits)})"


def _label(kind: str, config: str) -> str:
    return f"{LABELS.get(kind, kind)}, {config}"


def likelihood(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (kind, config), seeds in _load(results, "likelihood").items():
        stat = _stat([[r["nll"] for r in rows] for _, rows in sorted(seeds.items())])
        stat["perplexity"] = math.exp(stat["mean"])
        out[f"{kind}/{config}"] = stat
    trigram = _scores(results, "likelihood-trigram", "nll")
    out["trigram/exact"] = {**_stat([trigram]), "perplexity": math.exp(mean(trigram))}
    return out


def _windows(results: Path) -> list[list[int]]:
    from dvg.data import load_streams, read_eval_set, windows_at

    starts = read_eval_set(results / "eval_set.json")
    return windows_at(load_streams().val, starts, WINDOW).tolist()


def infill(results: Path, windows: list[list[int]]) -> dict[str, Any]:
    lo, hi = GAP
    out: dict[str, Any] = {}
    for (kind, config), seeds in _load(results, "infill").items():
        accuracy, seam = [], []
        for seed, rows in sorted(seeds.items()):
            accuracy.append(
                [
                    sum(a == b for a, b in zip(r["fill"], windows[r["window"]][lo:hi], strict=True))
                    / (hi - lo)
                    for r in rows
                ]
            )
            seam.append(_scores(results, f"infill-{kind}-s{seed}-{config}", "seam_nll"))
        passes = mean([rows[0]["passes"] / rows[0]["filled_tokens"] for rows in seeds.values()])
        out[f"{kind}/{config}"] = {
            "token_accuracy": _stat(accuracy),
            "seam_nll": _stat(seam),
            "passes_per_token": passes,
        }
    for name in ("truth", "other-story"):
        out[f"reference/{name}"] = {
            "seam_nll": _stat([_scores(results, f"infill-reference-{name}", "seam_nll")])
        }
    return out


def continuation(results: Path, windows: list[list[int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    reference = [w[PROMPT:WINDOW] for w in windows]
    for (kind, config), seeds in _load(results, "continue").items():
        rep, ngram, distinct2, distinct3, js = [], [], [], [], []
        for seed, rows in sorted(seeds.items()):
            samples = [r["tokens"] for r in rows]
            truth = [reference[r["window"]] for r in rows]
            rep.append([repetition(s) for s in samples])
            ngram.append(_scores(results, f"continue-{kind}-s{seed}-{config}", "ngram_nll"))
            distinct2.append(distinct(samples, 2))
            distinct3.append(distinct(samples, 3))
            js.append(
                js_divergence(
                    Counter(t for s in samples for t in s), Counter(t for s in truth for t in s)
                )
            )
        first = next(iter(seeds.values()))[0]
        out[f"{kind}/{config}"] = {
            "rep4": _stat(rep),
            "ngram_nll": _stat(ngram),
            "distinct2": {"mean": mean(distinct2), "per_seed": distinct2},
            "distinct3": {"mean": mean(distinct3), "per_seed": distinct3},
            "unigram_js_bits": {"mean": mean(js), "per_seed": js},
            "passes_per_token": first["passes"] / first["new_tokens"]
            if "passes" in first
            else None,
        }
    count = len(next(iter(next(iter(_load(results, "continue").values())).values())))
    truth = reference[:count]
    other = reference[count : 2 * count]
    out["reference/held-out"] = {
        "rep4": _stat([[repetition(s) for s in truth]]),
        "ngram_nll": _stat([_scores(results, "continue-reference-truth", "ngram_nll")]),
        "distinct2": {"mean": distinct(truth, 2)},
        "distinct3": {"mean": distinct(truth, 3)},
        # Another equal-sized set of real continuations against the same references:
        # the value a perfect model would get on this measure, up to sampling noise.
        "unigram_js_bits": {
            "mean": js_divergence(
                Counter(t for s in other for t in s), Counter(t for s in truth for t in s)
            )
        },
    }
    return out


def _baselines() -> dict[str, Any]:
    """Rules that use no network: a lookup from argument names, and the most common value."""
    train, test = generate_split(train_count=6000, test_count=TEST_POOL, seed=SPLIT_SEED)
    by_keys: dict[frozenset[str], Counter[str]] = {}
    values: dict[str, Counter[str]] = {}
    names = Counter(e.call.name for e in train)
    for e in train:
        by_keys.setdefault(frozenset(e.call.arguments), Counter())[e.call.name] += 1
        first = next(iter(e.call.arguments.values()))
        values.setdefault(e.call.name, Counter())[json.dumps(first)] += 1
    name_items = test[:200]
    lookup = sum(
        (by_keys.get(frozenset(e.call.arguments), names).most_common(1)[0][0] == e.call.name)
        for e in name_items
    )
    majority = sum(names.most_common(1)[0][0] == e.call.name for e in name_items)
    value_items = [e for e in test if len(e.call.arguments) >= 2][:200]
    common = sum(
        values[e.call.name].most_common(1)[0][0]
        == json.dumps(next(iter(e.call.arguments.values())))
        for e in value_items
    )
    return {
        "name_gap/lookup-from-argument-names": [lookup, len(name_items)],
        "name_gap/most-common-tool": [majority, len(name_items)],
        "value_gap/most-common-value-for-the-tool": [common, len(value_items)],
    }


def toolcall(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (kind, config), seeds in _load(results, "toolcall").items():
        per_seed = [
            sum(r["correct"] for r in rows) / len(rows) for _, rows in sorted(seeds.items())
        ]
        hits = sum(sum(r["correct"] for r in rows) for rows in seeds.values())
        trials = sum(len(rows) for rows in seeds.values())
        out[f"{kind}/{config}"] = {
            "correct": hits,
            "trials": trials,
            "rate": hits / trials,
            "wilson95": list(wilson(hits, trials)),
            "per_seed": per_seed,
        }
    for name, (hits, trials) in _baselines().items():
        out[f"rule/{name}"] = {
            "correct": hits,
            "trials": trials,
            "rate": hits / trials,
            "wilson95": list(wilson(hits, trials)),
            "per_seed": [],
        }
    return out


def training(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted((results / "train").glob("*/*/summary.json")):
        summary = json.loads(path.read_text())
        out[f"{path.parent.parent.name}/{path.parent.name}"] = {
            key: summary[key]
            for key in (
                "parameters",
                "steps",
                "tokens_seen",
                "final_val_loss",
                "val_loss_kind",
                "train_seconds_on_shared_machine",
                "load_average_1m_at_end",
            )
        }
    return out


def toy(results: Path) -> dict[str, Any]:
    """The CPU check of the loss weight, if it has been run: mean over seeds per variant."""
    files = sorted((results / "toy").glob("seed-*.json"))
    if not files:
        return {}
    payloads = [json.loads(path.read_text()) for path in files]
    grouped: dict[str, list[float]] = {}
    for payload in payloads:
        for row in payload["rows"]:
            grouped.setdefault(f"{row['variant']}/{row['steps']}", []).append(row["nats_per_token"])
    return {
        "perfect_model": payloads[0]["perfect_model"],
        "context_free_model": payloads[0]["context_free_model"],
        "seeds": len(payloads),
        "variants": {key: {"mean": mean(v), "per_seed": v} for key, v in grouped.items()},
    }


def build_summary(results: Path) -> dict[str, Any]:
    windows = _windows(results)
    return {
        "training": training(results),
        "likelihood": likelihood(results),
        "infill": infill(results, windows),
        "continuation": continuation(results, windows),
        "toolcall": toolcall(results),
        "toy": toy(results),
    }


def _pct(rate: float) -> str:
    return f"{100 * rate:.0f}%"


def _row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _header(*names: str) -> list[str]:
    return [_row(*names), _row(*(["---"] * len(names)))]


LIKELIHOOD_WHAT = {
    "gpt/exact": "exact NLL",
    "diffusion/bound": "upper bound on NLL (32-sample Monte Carlo)",
    "gpt-long/exact": "exact NLL, 2,500 steps, seed 0 only",
    "diffusion-long/bound": "upper bound on NLL, 2,500 steps, seed 0 only",
    "trigram/exact": "exact NLL, two tokens of context",
}


def render(summary: dict[str, Any]) -> tuple[str, str]:
    """Return (RESULTS.md text, README block)."""
    lines = [
        "# Results",
        "",
        "Generated by `dvg report` from the raw rows in `results/raw/`. Intervals are 95%",
        "bootstraps that resample seeds and then items within each seed.",
        "",
        "## Training",
        "",
        *_header("Run", "Parameters", "Tokens seen", "Final validation loss", "Kind of loss"),
    ]
    for name, run in summary["training"].items():
        loss = _fmt(run["final_val_loss"], 3)
        lines.append(
            _row(
                name,
                f"{run['parameters']:,}",
                f"{run['tokens_seen']:,}",
                loss,
                run["val_loss_kind"],
            )
        )
    lines += ["", "## Likelihood on 128 held-out windows (nats per token)", ""]
    lines += _header("Model", "Mean", "Interval", "Per seed", "What it is")
    for key, stat in summary["likelihood"].items():
        seeds = ", ".join(_fmt(v, 3) for v in stat["per_seed"])
        low, high = (_fmt(v, 3) for v in stat["ci95"])
        lines.append(
            _row(
                key, _fmt(stat["mean"], 3), f"{low} to {high}", seeds, LIKELIHOOD_WHAT.get(key, "")
            )
        )
    lines += [
        "",
        "## Filling a 32-token gap in the middle of a story (200 windows per seed)",
        "",
        "Token accuracy is the share of filled tokens equal to the original. Seam NLL is the",
        "trigram scorer's mean NLL over the gap and the 8 tokens after it (lower is smoother).",
        "Greedy fills score better than the original text on this measure because the trigram",
        "model rewards common phrases; it shows how well a fill joins its neighbours, not truth.",
        "",
        *_header("Method", "Token accuracy", "Seam NLL (trigram)", "Passes per token"),
    ]
    for key, stat in summary["infill"].items():
        accuracy = _ci(stat["token_accuracy"], 3) if "token_accuracy" in stat else "n/a"
        passes = _fmt(stat["passes_per_token"], 3) if "passes_per_token" in stat else "n/a"
        lines.append(_row(key, accuracy, _ci(stat["seam_nll"]), passes))
    lines += [
        "",
        "## Continuing a story: 128 new tokens after a 128-token prompt (64 prompts per seed)",
        "",
        *_header(
            "Method",
            "Trigram NLL",
            "Repeated 4-grams",
            "Distinct 2-grams",
            "Distinct 3-grams",
            "Unigram JS to held-out (bits)",
            "Passes per token",
        ),
    ]
    lines.insert(
        len(lines) - 2,
        "The trigram scorer gives its own samples (trigram/t1) an unfair advantage, and it "
        "rewards repetition, so read the NLL column with the repetition and diversity "
        "columns. The held-out JS row compares 64 other real continuations with the same "
        "references. The GPT here has no key-value cache; with one, each GPT pass would "
        "process one new position, while every diffusion pass processes the whole window.\n",
    )
    for key, stat in summary["continuation"].items():
        passes = stat.get("passes_per_token")
        lines.append(
            _row(
                key,
                _ci(stat["ngram_nll"]),
                _ci(stat["rep4"], 3),
                _fmt(stat["distinct2"]["mean"], 3),
                _fmt(stat["distinct3"]["mean"], 3),
                _fmt(stat["unigram_js_bits"]["mean"], 3),
                _fmt(passes, 3) if passes else "n/a",
            )
        )
    lines += [
        "",
        "## Completing a JSON tool call with a missing middle field (200 items per seed)",
        "",
    ]
    lines += _header("Condition / method", "Correct", "Rate", "Wilson 95%", "Per seed")
    for key, stat in sorted(summary["toolcall"].items(), key=lambda kv: kv[0].split("/", 1)[1]):
        seeds = ", ".join(_pct(v) for v in stat["per_seed"]) or "rule"
        low, high = stat["wilson95"]
        count = f"{stat['correct']} of {stat['trials']}"
        lines.append(_row(key, count, _pct(stat["rate"]), f"{_pct(low)} to {_pct(high)}", seeds))
    if summary["toy"]:
        check = summary["toy"]
        lines += [
            "",
            "## Toy check of the diffusion loss weight (CPU, "
            f"{check['seeds']} seeds, nats per token on a held-out stream)",
            "",
            f"A perfect model scores {_fmt(check['perfect_model'], 3)}; one that ignores context "
            f"scores {_fmt(check['context_free_model'], 3)}. Diffusion rows are upper bounds.",
            "",
            *_header("Variant / steps", "Mean", "Per seed"),
        ]
        for key, stat in check["variants"].items():
            seeds = ", ".join(_fmt(v, 3) for v in stat["per_seed"])
            lines.append(_row(key, _fmt(stat["mean"], 3), seeds))
    return "\n".join(lines) + "\n", _readme_block(summary)


TOOL_LABELS = {
    "value_gap": "Tool call, missing first value (request shown)",
    "name_gap": "Tool call, missing tool name (request hidden)",
}


def _pct1(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def _with_ci(stat: dict[str, Any], digits: int = 2, percent: bool = False) -> str:
    show = _pct1 if percent else (lambda v: _fmt(v, digits))
    low, high = stat["ci95"]
    return f"{show(stat['mean'])} ({show(low)} to {show(high)})"


def _readme_block(summary: dict[str, Any]) -> str:
    like, fill, cont, tool = (
        summary[k] for k in ("likelihood", "infill", "continuation", "toolcall")
    )
    gpt_fill, diff_fill = fill["gpt/prefix-greedy"], fill["diffusion/confidence-32"]
    gpt_cont, held = cont["gpt/t1"], cont["reference/held-out"]
    rand, conf = cont["diffusion/random-t1-128"], cont["diffusion/confidence-t1-128"]
    rows = _header("Measure (3 seeds, 95% interval)", "GPT", "Diffusion", "Reference")
    rows.append(
        _row(
            "Held-out loss, nats per token (GPT exact; diffusion an upper bound)",
            _with_ci(like["gpt/exact"], 3),
            _with_ci(like["diffusion/bound"], 3),
            f"trigram {_fmt(like['trigram/exact']['mean'], 3)}",
        )
    )
    rows.append(
        _row(
            "Gap of 32 tokens: share of tokens matching the original",
            _with_ci(gpt_fill["token_accuracy"], percent=True),
            _with_ci(diff_fill["token_accuracy"], percent=True) + ", most confident first",
            "",
        )
    )
    rows.append(
        _row(
            "Gap of 32 tokens: trigram NLL where the fill meets its neighbours",
            _with_ci(gpt_fill["seam_nll"]),
            _with_ci(diff_fill["seam_nll"]),
            f"original {_fmt(fill['reference/truth']['seam_nll']['mean'])}, "
            f"another story {_fmt(fill['reference/other-story']['seam_nll']['mean'])}",
        )
    )
    rows.append(
        _row(
            "Continuation of 128 tokens: trigram NLL",
            _with_ci(gpt_cont["ngram_nll"]),
            f"{_with_ci(rand['ngram_nll'])} random order; "
            f"{_with_ci(conf['ngram_nll'])} most confident first",
            f"held-out text {_fmt(held['ngram_nll']['mean'])}",
        )
    )
    rows.append(
        _row(
            "Continuation: repeated 4-grams",
            _pct1(gpt_cont["rep4"]["mean"]),
            f"{_pct1(rand['rep4']['mean'])} random order; "
            f"{_pct1(conf['rep4']['mean'])} most confident first",
            f"held-out text {_pct1(held['rep4']['mean'])}",
        )
    )
    rows.append(
        _row(
            "Continuation: network passes per new token",
            "1 (no key-value cache)",
            f"{_fmt(cont['diffusion/random-t1-16']['passes_per_token'], 3)} to "
            f"{_fmt(rand['passes_per_token'], 0)} (16 to 128 steps); "
            f"trigram NLL {_fmt(cont['diffusion/random-t1-16']['ngram_nll']['mean'])} to "
            f"{_fmt(rand['ngram_nll']['mean'])}",
            "",
        )
    )
    for condition in CONDITIONS:
        gpt, rerank = tool[f"gpt/{condition}/prefix-greedy"], tool[f"gpt/{condition}/suffix-rerank"]
        diff = tool[f"diffusion/{condition}/confidence"]
        if condition == "name_gap":
            lookup = tool["rule/name_gap/lookup-from-argument-names"]["rate"]
            names = tool["gpt/name_gap/all-names"]["rate"]
            rule = f"lookup from argument names {_pct(lookup)}"
            extra = f"; {_pct(names)} scoring all 12 names"
        else:
            common = tool["rule/value_gap/most-common-value-for-the-tool"]["rate"]
            rule = f"most common value {_pct(common)}"
            extra = ""
        rows.append(
            _row(
                TOOL_LABELS[condition] + ", 600 tries",
                f"{_pct1(gpt['rate'])} left to right; {_pct1(rerank['rate'])} reranked{extra}",
                f"{_pct1(diff['rate'])} (told the gap length)",
                rule,
            )
        )
    if "gpt-long/exact" in like and "diffusion-long/bound" in like:
        long_gpt, long_diff = cont["gpt-long/t1"], cont["diffusion-long/random-t1-128"]
        rows.append(
            _row(
                "2,500 steps, seed 0 only: held-out loss / continuation trigram NLL",
                f"{_fmt(like['gpt-long/exact']['mean'], 3)} / "
                f"{_fmt(long_gpt['ngram_nll']['mean'])}",
                f"{_fmt(like['diffusion-long/bound']['mean'], 3)} / "
                f"{_fmt(long_diff['ngram_nll']['mean'])} random order",
                "",
            )
        )
    return "\n".join(rows)


def build_report(results: Path, readme: Path) -> list[Path]:
    summary = build_summary(results)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    text, block = render(summary)
    (results / "RESULTS.md").write_text(text)
    written = [results / "summary.json", results / "RESULTS.md"]
    if readme.exists():
        current = readme.read_text()
        if BEGIN in current and END in current:
            head, rest = current.split(BEGIN, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{BEGIN}\n{block}\n{END}{tail}")
            written.append(readme)
    return written
