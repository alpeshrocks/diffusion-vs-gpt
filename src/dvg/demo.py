"""Replay real saved samples: text appearing out of masks beside left-to-right text.

Reads only `results/raw/samples/`, which the evaluation wrote from the trained
models at seed 0, so it works offline on a fresh clone with no weights. Writes a
plain-text version to `docs/demo.txt` and a static page to `docs/animation.html`.
"""

import json
from pathlib import Path
from typing import Any

from dvg.evaluate import read_rows

MASK = "_"
FRAMES = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def load_samples(results: Path) -> dict[str, list[dict[str, Any]]]:
    folder = results / "raw" / "samples"
    out: dict[str, list[dict[str, Any]]] = {}
    for kind in ("diffusion", "gpt"):
        path = folder / f"{kind}-s0-trajectories.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run the evaluation first")
        out[kind] = read_rows(path)
    return out


def frame(row: dict[str, Any], passes: int) -> str:
    """The text after `passes` network passes, masks drawn as underscores."""
    lo, hi = row["gap"]
    pieces = list(row["prompt"])
    pieces[lo:hi] = [MASK] * (hi - lo)
    for step in row["reveals"][:passes]:
        for position, text in step:
            pieces[position] = text
    start = max(0, lo - 24)
    return "".join(pieces[start:hi]).replace("\n", " ")


def _pair(samples: dict[str, list[dict[str, Any]]], mode: str, window: int) -> list[dict[str, Any]]:
    return [
        next(r for r in samples[kind] if r["mode"] == mode and r["window"] == window)
        for kind in ("diffusion", "gpt")
    ]


def render_text(samples: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "diffusion-vs-gpt demo: real samples saved by the evaluation (seed 0 models).",
        "Masked positions are shown as _. Each line is the text after that many network passes.",
        "",
    ]
    for mode, title in (("continue", "Continuing a story"), ("infill", "Filling a 32-token gap")):
        for window in sorted({r["window"] for r in samples["gpt"] if r["mode"] == mode})[:2]:
            lines.append(f"== {title}, held-out window {window} ==")
            for row, name in zip(_pair(samples, mode, window), ("Diffusion", "GPT"), strict=True):
                total = len(row["reveals"])
                order = "most confident first" if name == "Diffusion" else "left to right"
                lines.append(f"-- {name} ({order}, {total} passes) --")
                for share in FRAMES:
                    passes = round(share * total)
                    lines.append(f"[{passes:>3} passes] {frame(row, passes)}")
                lines.append("")
    return "\n".join(lines)


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Masked diffusion beside a GPT: real samples</title>
<style>
  :root { color-scheme: light dark; --bg: #fbfaf7; --fg: #1f1f1c; --muted: #77756e;
          --mask: #d9d6cc; --new: #b4471f; --gen: #1c5d8f; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #161614; --fg: #e9e7e0; --muted: #9a978e; --mask: #3b3a35;
            --new: #f08a5d; --gen: #7fb6e6; } }
  body { background: var(--bg); color: var(--fg); margin: 0;
         font: 16px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 2rem 1.25rem 3rem; }
  h1 { font-size: 1.5rem; margin: 0 0 .25rem; }
  p.lead { color: var(--muted); margin: 0 0 1.5rem; max-width: 70ch; }
  .controls { display: flex; flex-wrap: wrap; gap: .75rem 1.25rem; align-items: center;
              margin-bottom: 1rem; }
  .controls label { color: var(--muted); font-size: .9rem; }
  select, button { font: inherit; padding: .3rem .7rem; border-radius: 6px;
                   border: 1px solid var(--muted); background: transparent; color: inherit; }
  button { cursor: pointer; min-width: 5.5rem; }
  input[type=range] { width: min(420px, 100%); }
  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; }
  @media (max-width: 760px) { .panels { grid-template-columns: 1fr; } }
  section { border: 1px solid var(--mask); border-radius: 10px; padding: 1rem 1.1rem; }
  section h2 { font-size: 1rem; margin: 0; }
  .meta { color: var(--muted); font-size: .85rem; margin: .15rem 0 .75rem;
          font-variant-numeric: tabular-nums; }
  .text { font: 14px/1.65 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap;
          word-break: break-word; }
  .prompt { color: var(--muted); }
  .gen { color: var(--gen); }
  .fresh { color: var(--new); font-weight: 600; }
  .mask { background: var(--mask); color: transparent; border-radius: 2px;
          box-shadow: inset -2px 0 var(--bg); }
  footer { color: var(--muted); font-size: .85rem; margin-top: 1.5rem; max-width: 80ch; }
</style>
</head>
<body>
<main>
<h1>Text out of masks, beside text from left to right</h1>
<p class="lead">Real samples from the seed-0 models of this repository: a 3.4M-parameter masked
diffusion model and a GPT of the same size, tokenizer and data. Grey blocks are masked tokens.
Orange tokens appeared in the latest pass. The slider runs both from start to finish; the pass
counters show how many network passes each has used.</p>
<div class="controls">
  <label>Task <select id="mode"><option value="continue">Continue a story</option>
    <option value="infill">Fill a gap in the middle</option></select></label>
  <label>Sample <select id="window"></select></label>
  <button id="play" type="button">Play</button>
  <input id="time" type="range" min="0" max="1000" value="0" aria-label="Progress">
</div>
<div class="panels">
  <section><h2>Masked diffusion</h2><div class="meta" id="dmeta"></div>
    <div class="text" id="dtext"></div></section>
  <section><h2>GPT, left to right</h2><div class="meta" id="gmeta"></div>
    <div class="text" id="gtext"></div></section>
</div>
<footer>Diffusion reveals the predictions it is most confident about at each pass
(the low-confidence remasking of the LLaDA paper). Continuation samples use temperature 1;
gap filling uses the most likely token. Plain-text version: docs/demo.txt.</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const $ = (id) => document.getElementById(id);
const modeSel = $("mode"), winSel = $("window"), slider = $("time"), play = $("play");
let timer = null;
function rows() {
  const match = (r) => r.mode === modeSel.value && r.window === +winSel.value;
  const pick = (kind) => data[kind].find(match);
  return [pick("diffusion"), pick("gpt")];
}
function fillWindows() {
  const ids = [...new Set(data.gpt.filter(r => r.mode === modeSel.value).map(r => r.window))];
  winSel.innerHTML = ids.map(w => `<option value="${w}">held-out window ${w}</option>`).join("");
}
function draw(row, share, textEl, metaEl, label) {
  const total = row.reveals.length, passes = Math.round(share * total);
  const pieces = row.prompt.slice();
  const [lo, hi] = row.gap;
  const state = new Array(hi).fill("prompt");
  for (let i = lo; i < hi; i++) { pieces[i] = "\u2007\u2007"; state[i] = "mask"; }
  row.reveals.slice(0, passes).forEach((step, k) => step.forEach(([pos, text]) => {
    pieces[pos] = text; state[pos] = k === passes - 1 ? "fresh" : "gen"; }));
  const start = Math.max(0, lo - 48), end = row.gap ? Math.min(pieces.length, hi + 48) : hi;
  textEl.replaceChildren(...pieces.slice(start, end).map((t, i) => {
    const span = document.createElement("span");
    span.textContent = t; span.className = state[start + i] || "prompt"; return span; }));
  metaEl.textContent = `${label}: pass ${passes} of ${total}`;
}
function render() {
  const [d, g] = rows(), share = slider.value / 1000;
  draw(d, share, $("dtext"), $("dmeta"), "most confident first");
  draw(g, share, $("gtext"), $("gmeta"), "one token per pass");
}
function stop() { clearInterval(timer); timer = null; play.textContent = "Play"; }
play.addEventListener("click", () => {
  if (timer) return stop();
  if (+slider.value >= 1000) slider.value = 0;
  play.textContent = "Pause";
  timer = setInterval(() => { slider.value = Math.min(1000, +slider.value + 4); render();
    if (+slider.value >= 1000) stop(); }, 30);
});
slider.addEventListener("input", () => { stop(); render(); });
modeSel.addEventListener("change", () => { stop(); fillWindows(); render(); });
winSel.addEventListener("change", () => { stop(); render(); });
fillWindows(); render();
</script>
</body>
</html>
"""


def render_html(samples: dict[str, list[dict[str, Any]]]) -> str:
    payload = json.dumps(samples, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__DATA__", payload)


def run_demo(results: Path, docs: Path, write: bool = True) -> str:
    samples = load_samples(results)
    text = render_text(samples) + "\n"
    if write:
        docs.mkdir(parents=True, exist_ok=True)
        (docs / "demo.txt").write_text(text, encoding="utf-8")
        (docs / "animation.html").write_text(render_html(samples), encoding="utf-8")
    return text
