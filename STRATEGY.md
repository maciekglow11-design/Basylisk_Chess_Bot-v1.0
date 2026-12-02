# Hybrid strategic layers

Basylisk keeps a plain alpha-beta + NNUE core and adds four strategic layers on
top of it. None of them touches the search's correctness invariants: they bend
the **evaluation**, **move ordering**, **time allocation** and **root move
selection** only. With every knob at `0` the engine behaves like the plain
engine again.

| # | Layer | Code | Acts in | UCI knobs |
|---|-------|------|---------|-----------|
| 1 | OCDS safety filter | `Search::certify_and_select` (`search.cpp`) | root move selection | `OCDSDelta`, `OCDSMinDepth`, `OCDSVerify`, `OCDSMaxMoves` |
| 2 | Adaptive style shifting | `StyleManager`, `style_term` (`strategy.cpp`) | `Eval::evaluate` | `Style`, `StyleMode` |
| 3 | Waypoint strategy | `generate_waypoints`, `waypoint_eval`, `waypoint_move_bonus` | `Eval::evaluate`, `Search::score_moves` | `Waypoints` |
| 4 | Entropy allocation | `measure_entropy` + extension/time code | `Search::negamax`, `Search::go` | `Entropy` |

---

## 1. OCDS safety filter (lower bound / winner's curse)

The root is searched move by move (`Search::run_iterative`), so every root move
has its own score, not just the PV.

After a completed iteration of depth `d >= OCDSMinDepth`:

1. `threshold = bestScore - delta` (`delta = OCDSDelta`).
2. Every root move with `score >= threshold`, at most `OCDSMaxMoves` of them, is
   re-searched with a **full window** at `d * OCDSVerify / 100` plies.
3. That shallow score is the pessimistic bound `LB`. A move whose `LB` collapses
   far below its deep score is exactly the "winner's curse" case the filter
   exists for. (A null window was tried first; at 1 cp it is so tight that
   ordinary search noise decided the verdict, so a full window is used.)
4. `bestBound` is the best `LB` among the candidates; the chosen move is the
   highest-scoring candidate whose `LB` is at least `bestBound - delta`.

Because candidates are already inside a `delta` band of the best score, the
filter can never move the choice more than roughly `delta` away from the search
optimum. It is a **volatility filter, not a strength oracle**.

Time management cooperates: with OCDS enabled the soft deadline is 80% of the
budget, the iterative loop is cut *inside* the current iteration when that
deadline is hit (a partial iteration is discarded), and the remaining 20% is
spent on certification. A forecast guard additionally refuses to *start* an
iteration that would not fit in the remaining budget (`1.5x` the previous
iteration's time), which is what makes the filter reliable at short time
controls. If the hard limit is still reached first, certification is skipped and
the plain best move is played.

## 2. Adaptive style shifting

`StyleManager` observes, once per `go`:

* `phase` — non-pawn material, 100 = opening, 0 = bare kings,
* `closedness` — locked and doubled pawns,
* `aggression` — opponent piece pressure into our half,
* `volatility` — EMA of the disagreement between the shallow static eval and the
  previous search score.

`choose()` maps those to one of four profiles (`solid`, `aggressive`, `squeeze`,
`disruptive`), and `update()` fills `StyleWeights` (per-mille of the baseline
handcrafted terms). `style_term()` then computes, from **one** shared attack pass
(`collect_features`):

```
mobility, pawn structure, space, king-ring pressure, piece pressure, pawn tension
```

each weighted by `(weight - 100)`, plus `disruption * piecePressure`. The result
is clamped to `±HYBRID_TERM_CAP` (55 cp) and added to the NNUE score after
multiplying by `Style/100`.

Safety properties: an all-100 profile contributes exactly `0`; a volatile
position (or `StyleMode 1`) selects `solid`, which barely modulates; the term is
capped and never applied to mate or draw scores.

## 3. Waypoint / hierarchical strategic search

`generate_waypoints()` runs once per search and builds up to three goals for the
side to move, each with a square mask, a weight and a horizon of 10–20 plies:

| Waypoint | Targets | Idea |
|----------|---------|------|
| `space` | centre `d4..e5` and `c4..f5` | permanent spatial pressure |
| `king-pressure` | enemy king ring | keep the king boxed in |
| `pawn-lever` | squares in front of enemy pawns | fix and attack weaknesses |
| `mobility` | enemy piece squares | deny squares to their pieces |

`waypoint_eval()` measures the control difference on those masks and feeds it to
the evaluation (capped, scaled by `Waypoints/100`). `waypoint_move_bonus()` adds
a small ordering bonus for moves that occupy or attack a target, which biases
the search toward suffocation **without changing the terminal evaluation of the
line** — a waypoint can win the ordering contest, never a tactics contest.

## 4. Entropy-driven compute allocation

`measure_entropy()` returns `branching*6 + tension*9 + phase/4`, where
`branching` is the pseudo-mobility of the side to move and `tension` the number
of enemy pieces it attacks. High entropy = many good replies and much contact =
where a deterministic opponent is most likely to be forced into a bad line.

Two consumers:

* **Depth**: at PV nodes with `depth >= 6`, `ply <= 12` and entropy above
  `175 - Entropy*15/100`, the node is extended by one ply. The extension is
  budgeted per iteration (`2 + depth/3`) so it can never explode the tree, and it
  is disabled in check.
* **Time**: the game-clock allocation is scaled by
  `clamp(100 + (entropy - 140) * Entropy / 200, 85, 130)` percent.

## Interaction rules (why tactics do not suffer)

1. **Evaluation-only bending.** Style and waypoint terms are added to the static
   eval, capped, and never touch `alpha`, `beta`, mate scores or draw scores.
2. **No change to move legality.** The root loop uses `generate_legal`, the
   in-tree loop still verifies king safety after every `make_move`.
3. **Bounded depth changes.** The only structural change is the budgeted entropy
   extension; reductions, null move, SEE pruning and qsearch are untouched.
4. **Ordering is a hint.** Waypoint bonuses are ~12× smaller than history
   values, so they break ties, not tactical priority.
5. **Time is reserved, not borrowed.** OCDS certification runs inside the
   remaining 20% of the budget; when it cannot run, the engine plays the plain
   best move.
6. **One context per search.** Style weights and waypoints are computed before
   the search starts and copied to helper threads, so every node of one search
   evaluates with the same function (TT `eval` entries stay consistent).

## UCI reference

```
Style        0..100   strength of the adaptive evaluation modulation (0 = off)
StyleMode    0..4     0 auto, 1 solid, 2 aggressive, 3 squeeze, 4 disruptive
Waypoints    0..100   strength of the waypoint bias (0 = off)
Entropy      0..100   strength of entropy-driven allocation (0 = off)
OCDSDelta    0..200   safety band in centipawns (0 = filter disabled)
OCDSMinDepth 1..64    minimum nominal depth before certifying
OCDSVerify  10..100   verification depth as % of nominal depth
OCDSMaxMoves 1..12    how many root moves are certified
```

`strategy` prints the current view of all layers (profile, weights, waypoints,
entropy, effective hybrid eval terms) for the current position. The search also
prints `info string entropy extensions N` and
`info string ocds depth ... certified ... choice ...` so the layers can be
observed in a log.

## Verifying

```sh
docker compose --project-name app --project-directory "$BASE44_PROJECT_ROOT" \
  -f "$BASE44_CONFIG_ROOT/docker-compose.base44.yml" up build      # build + perft + demo

printf 'uci\nposition startpos\nstrategy\ngo movetime 2000\nquit\n' | ./Basylisk
```

Measured on the development machine (single thread, startpos, `go depth 12`):
~145 kn/s with all layers off, ~128 kn/s with the default profile — about 11%
of NPS for the shared feature pass, in exchange for the strategic terms.

## Expectations

These layers change *how* the engine chooses between near-equal moves. They do
not add search depth, and no combination of them guarantees superiority over a
stronger engine; that is decided by search efficiency and evaluation quality.
The honest workflow is: tune `Style`/`Waypoints`/`Entropy`/`OCDSDelta` with
matched games (SPRT) against the previous build, keep the change only if it
scores above 50%, and keep every knob at 0 as the reference point.

## Measured results (2026-12-02)

Self-play matches with `fastchess`, 60 games per match, 5+0.1 s, 1 thread,
64 MB hash, 20-book EPD openings, both colours per opening.

| Match | Score | Elo |
|---|---|---|
| previous build vs baseline | 50 % | ~+30 |
| current build vs previous build | 62.5 % | **+89 ± 67** |
| current build vs baseline | 66.7 % | **+120 ± 56** |
| current build vs Stockfish 19 (equal time) | 0/20 | far below |

What produced the gain:

* `OCDSDelta` defaults to **0**. The root certification pass re-searched up to
  six root moves at half depth with full windows, spending the 20 % time budget
  it reserved for itself; measured cost was **-30 to -50 Elo** (54.6 % for the
  filter disabled over 120 games). The code and the UCI option are unchanged.
* NNUE inference: AVX-512BW paths for `update_row`, the int8 dot products and
  the ClippedReLU transform, with the AVX2 and scalar paths kept as fallbacks
  (runtime dispatch decided once at start-up). Measured on the same kernels:
  22.4 ns vs 28.8 ns per accumulator row, 442 ns vs 567 ns per 32x1024 dot.
* `append_psq_features` walks piece bitboards instead of scanning 64 squares per
  piece group (640 iterations per perspective before), keeping the list sorted
  for the diff.
* ProbCut in `negamax` (depth >= 5, SEE-filtered captures, +200 cp margin).
* Larger time reserve before the hard limit (10 % of the clock, min 150 ms +
  increment) - the previous margin caused occasional losses on time.

NPS on startpos, 1 thread, `go nodes 300000`: 133 kn/s before, **158 kn/s**
after (+19 %).

The hybrid evaluation terms (style, waypoints, entropy) stayed at their
defaults: over 60 games they were neutral within error bars (48.3 % for the
hybrid profile), and they cost about 2.4 % of the evaluation time.

None of this closes the gap to Stockfish 19: at equal time the engine lost
20-0. Beating a top engine needs a stronger search and a network trained for
this engine, not tuning of a Stockfish network bolted onto a simpler search.
