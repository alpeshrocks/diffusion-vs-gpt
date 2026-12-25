# diffusion-vs-gpt

Trains a masked diffusion language model and a GPT that share one 3.4M-parameter network, tokenizer and training data, then compares how each fills a gap in a story, continues a story and completes a JSON tool call.

## What I found

At this size and budget the masked diffusion model did worse than the GPT on every quality measure. That includes filling gaps, where it can see the text on both sides and the GPT cannot. Its one advantage is that it can use fewer network passes than tokens. These results are for 3.4 million parameters and 3.3 million training tokens, and they may not carry over to large models: LLaDA reports a diffusion model competitive with an 8-billion-parameter GPT, and other work finds that diffusion pulls ahead when data is repeated for many epochs.

<!-- results:begin -->
| Measure (3 seeds, 95% interval) | GPT | Diffusion | Reference |
| --- | --- | --- | --- |
| Held-out loss, nats per token (GPT exact; diffusion an upper bound) | 2.524 (2.492 to 2.557) | 5.185 (4.799 to 5.542) | trigram 2.925 |
| Gap of 32 tokens: share of tokens matching the original | 5.1% (4.5% to 5.7%) | 3.3% (2.8% to 3.7%), most confident first |  |
| Gap of 32 tokens: trigram NLL where the fill meets its neighbours | 2.28 (2.25 to 2.32) | 5.03 (3.72 to 6.36) | original 2.99, another story 3.40 |
| Continuation of 128 tokens: trigram NLL | 4.08 (3.97 to 4.20) | 7.52 (6.93 to 8.07) random order; 5.53 (4.15 to 7.18) most confident first | held-out text 2.80 |
| Continuation: repeated 4-grams | 0.3% | 0.0% random order; 14.5% most confident first | held-out text 1.0% |
| Continuation: network passes per new token | 1 (no key-value cache) | 0.125 to 1 (16 to 128 steps); trigram NLL 7.55 to 7.52 |  |
| Tool call, missing first value (request shown), 600 tries | 25.0% left to right; 24.5% reranked | 0.2% (told the gap length) | most common value 4% |
| Tool call, missing tool name (request hidden), 600 tries | 7.8% left to right; 32.7% reranked; 100% scoring all 12 names | 0.0% (told the gap length) | lookup from argument names 100% |
| 2,500 steps, seed 0 only: held-out loss / continuation trigram NLL | 1.985 / 3.50 | 3.938 / 5.93 random order |  |
<!-- results:end -->

- The likelihoods cannot be compared directly. The GPT's 2.52 nats per token is an exact likelihood. The diffusion model's 5.19 is an upper bound; its true value is lower by an unknown amount and cannot be computed. A bound this far above the GPT's value does not prove the model is worse by that much, but the samples agree that it is worse.
- Seeing both sides of a gap did not help. Over 600 gaps of 32 tokens, the GPT, writing left to right from the text before the gap, matched 5.1% (4.5% to 5.7%) of the original tokens. The diffusion model matched 3.3% at 32 passes. Its best setting, 4 passes, matched 4.5% (4.2% to 4.8%), an interval that overlaps the GPT's. The diffusion fills joined their neighbours worse (trigram NLL 5.03) than pasting the same span from another story (3.40).
- Filling in any order did not help with JSON either. Fine-tuned for the same 250 steps, the diffusion model filled 1 of 600 missing values and 0 of 600 missing tool names, mostly with JSON punctuation such as `":"`. The GPT filled 25.0% of values left to right. For tool names, the GPT reached 7.8% left to right (the most common tool alone gets 9%), 32.7% by reranking five guesses with the text after the gap, and 600 of 600 by scoring all twelve names with that text. A lookup table from argument names gets 100%, so the task is easy for anything that reads the text after the gap.
- More diffusion steps did not help. Continuation quality was flat from 16 to 128 passes (trigram NLL 7.55 to 7.52), and gap filling was no better at 32 passes (3.3%) than at 4 (4.5%). The model is too weak for the order of revealing to matter. In random order it writes word salad (distinct 2-grams 0.81 against 0.49 for real text). Revealing the most confident tokens first gives a lower trigram NLL (5.53), but only by repeating itself (14.5% repeated 4-grams).
- Diffusion can use fewer network passes than tokens (0.125 at 16 steps), but the GPT here has no key-value cache, so each of its passes reprocesses the whole context. With a cache, each GPT pass would process one new position, while each diffusion pass processes all 256. The pass counts flatter diffusion.
- Three times the training (seed 0 only) did not change the order. At 2,500 steps the GPT's loss fell to 1.99 and the diffusion bound to 3.94. Diffusion fills now score as smoothly at the seams as the original text (2.79 against 2.99), but its confident-first continuations still repeat (13.8%).
- The diffusion seeds disagree more. Its bound ranged from 4.79 to 5.55 across seeds, and the GPT's from 2.520 to 2.526. At 800 steps the diffusion model was still leaving the plateau where it predicts word frequencies.

Conditions: both models were trained from scratch here on the sibling repository's TinyStories slice, for 800 steps of 16 windows of 256 tokens (3,276,800 tokens) at seeds 0, 1 and 2, then 250 steps on tool calls. Evaluation used frozen held-out windows: 128 for likelihood, 200 gaps and 64 continuations per seed, and 200 tool calls per condition per seed. Gap filling and tool calls use the most likely token, and continuations sample at temperature 1. Training ran on an Apple M3 GPU shared with other builds. Every number above is in [results/RESULTS.md](results/RESULTS.md), built by `dvg report` from the raw rows in `results/raw/`.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The demo and the tests need nothing else.

```bash
make setup
make check          # ruff, format, mypy strict, pytest (CPU only, about a minute)
make demo           # replays saved samples: docs/demo.txt and docs/animation.html
open docs/animation.html
```

`make results` retrains and re-evaluates everything. It reads the tokens and tokenizer of the sibling repository `../gpt-from-scratch-toolcalling` (set `DVG_SIBLING` to move it), works in resumable jobs of about six minutes, and skips work that is already done. If a shared job queue is set with `DVG_QUEUE`, each job waits its turn there. Delete `runs/`, `results/raw/` and `results/train/` first to start from zero.

## How it works

```mermaid
flowchart LR
    D[Same token windows<br/>per seed] --> T[One Transformer class]
    T -->|causal attention| G[GPT<br/>next-token loss]
    T -->|full attention + MASK row| M[Diffusion<br/>masked loss, weight 1/t]
    G --> E[Frozen held-out windows]
    M --> E
    E --> S[Trigram scorer<br/>fitted on training tokens]
    E --> R[results/raw rows]
    S --> R
    R --> P[dvg report]
```

`dvg.model.Transformer` is the sibling's GPT, block for block. The diffusion model switches on full attention and adds one embedding row for `[MASK]`, with no time input. A test checks that the parameter counts differ by 192 out of 3,443,136. At each seed both models draw the same 16 windows of 256 tokens at every step, with the same optimiser and schedule.

The diffusion loss masks each token with probability t, predicts the masked ones, and weights the loss by 1/t (LLaDA equation 3, with MDLM's low-discrepancy draw of t).

The GPT writes one token per network pass. The diffusion sampler predicts every masked position at each pass and keeps some of them: a random subset (the exact reverse process), the most confident ones (LLaDA's default), or the leftmost ones. Steps and temperature are arguments.

For gap filling, the GPT also gets suffix reranking: it makes five guesses and keeps the one that makes the text after the gap most likely. For the tool task it may also score all twelve tool names. A Kneser-Ney trigram model fitted on the training tokens scores both models' text. It is neither model, but it only sees two tokens of context.

`dvg toy` trains small models on random four-token words on the CPU, to see whether the 1/t weight in the diffusion loss slows learning. `dvg work` trains and evaluates inside a time budget and resumes from checkpoints, because the machine ran one heavy job at a time for every build.

## How it was tested

- `make check` runs ruff, ruff format, mypy strict over `src/`, and pytest.
- Unit tests prove the parameter match, that the GPT cannot see future tokens and the diffusion model can, that the mask is never predicted, the exact losses of a uniform model under both objectives, that every sampler fills every mask and keeps the rest, that the trigram model's distributions sum to one, and that a paused and resumed training run is bit-identical to an uninterrupted one.
- An end-to-end test trains tiny versions of all fourteen runs on synthetic stories with a freshly trained tokenizer, evaluates them, scores them, builds the report and replays the demo, all on the CPU. Other tests cover the tool-call items (every gap is a clean token span), the frozen windows, the command line and the toy streams.
- The evaluation windows were drawn once with a fixed seed and written to `results/eval_set.json` before any model was trained. The first 20,000 validation tokens were the development region, and no reported number uses them.

## Limits and failures seen

- Training was short: 800 steps instead of the sibling's 2,500, to fit three seeds per model in the budget. Prior work puts the compute a diffusion model needs to match a GPT at about 16 times more, so a short, equal budget favours the GPT. The 2,500-step check has one seed.
- There was one learning rate and a small batch. Both models used the sibling's settings (2e-3, batch 16). The 1/t weight makes the diffusion loss noisy at batch 16, and I did not run a sweep per model.
- The suffix reranking baseline was weak. It scored the guess and the suffix together, so the greedy guess won in 593 of 600 story gaps and 564 of 600 value gaps, and it only helped for tool names. Scoring the suffix alone was not run.
- Diffusion was told the gap length, because it fills a fixed number of slots. It still scored near zero on the tool task.
- The neutral scorer is crude. The trigram model sees two tokens, rewards common phrases and repetition, and scores its own samples best. Greedy GPT fills beat the original text on it (2.28 against 2.99), so read it beside the repetition and diversity columns. The unigram JS measure has no clean floor, because the reference row continues different stories from the models' prompts.
- There is no key-value cache and no timing comparison. Speed is reported as network passes; generation seconds were not compared because the machine was shared.
- There is no LLM judge. A Llama 3.2 3B judge was planned as a second neutral scorer, but it was not run because the shared job queue was more than twenty jobs deep.
- The run went over budget: about 80 minutes of heavy compute against 60, mostly because of the 2,500-step check. DESIGN.md has the breakdown.
- The training text is not synthetic. It is a TinyStories slice already on disk in the sibling repository, read in place and not copied, and the saved demo samples contain short held-out excerpts.
- Failures seen during the build:
  - The first end-to-end test crashed when a long reranking guess pushed a sequence past the 256-token context. Rows are now trimmed from the left, as the sampler does.
  - One queued job was stopped at the 8-minute limit while reranking and lost about 2.5 minutes of work. Jobs now keep a 150-second reserve.
  - The first toy-check run scored the models on their own training stream, so the GPT scored better than a perfect model could. I discarded it and reran it on a held-out word order.
  - The toy check itself is mixed. Without the 1/t weight the diffusion model was not clearly better after 300 steps (3.36 against 3.40 nats, three seeds), but it was lower in every seed after 1,200 (1.43 against 1.76). By then the GPT had overfitted the toy stream (0.93 at 300 steps, 1.39 at 1,200).

## Credits

- Nie et al., [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), 2025: the training loss, the Monte Carlo likelihood bound (its equation 6), low-confidence remasking and the case for dropping the time input.
- The masked diffusion work LLaDA builds on: Austin et al., [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) (D3PM), 2021; Lou et al., [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834) (SEDD), 2023; Shi et al., [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) (MD4), 2024; Sahoo et al., [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (MDLM), 2024, including the low-discrepancy sampler; Ou et al., [Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data](https://arxiv.org/abs/2406.03736) (RADD), 2024.
- Earlier comparisons of the two approaches, which this small study does not claim to extend: Nie et al., [Scaling up Masked Diffusion Models on Text](https://arxiv.org/abs/2410.18514), 2024, who report that a diffusion model needs about 16 times the pre-training time to match a GPT that uses a key-value cache on text generation; Prabhudesai et al., [Diffusion Beats Autoregressive in Data-Constrained Settings](https://arxiv.org/abs/2507.15857), 2025, who find that diffusion pulls ahead when data is repeated for many epochs.
- Repetition and diversity measures: Welleck et al., 2019 (repeated n-grams) and Li et al., 2016 (distinct n-grams). Smoothing: Kneser and Ney, 1995, as described by Chen and Goodman, 1999.
- The network, tokenizer (`src/dvg/tokenizer.py`) and synthetic tool-call data (`src/dvg/synth.py`) are copied from my own [gpt-from-scratch-toolcalling](https://github.com/alpeshrocks/gpt-from-scratch-toolcalling) repository (MIT), whose GPT follows the nanoGPT lineage by Andrej Karpathy.
- Training text: a slice of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan and Li, 2023, CDLA-Sharing-1.0), already tokenized by the sibling repository and read in place. It is not copied here; the saved samples in `results/raw/samples/` contain short excerpts of held-out stories as prompts.
