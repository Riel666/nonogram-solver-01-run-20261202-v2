# Nonogram Solver

A nonogram (paint-by-numbers) solver in a single `main.ts` (Node 22, no
dependencies). Reads every instance of a set from `/input/<id>/puzzle.txt`
and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per
row).

## Method

- **Exact line solving.** Each row/column is solved exactly by dynamic
  programming over block placements (forward/backward feasibility tables),
  which yields every cell forced by that line alone. Verified against
  brute-force enumeration on 5,000 random lines.
- **Constraint propagation.** A work queue re-solves only the lines crossed
  by a newly forced cell, to a fixed point.
- **Depth-first search.** When propagation stalls, the solver branches on
  the most constrained line: its whole placements when few enough, else a
  single cell. The search budget is counted in line solves (deterministic,
  never the wall clock), so two runs produce byte-identical output.
- **Cavity belief propagation (BP).** When the exact search stalls on the
  large random puzzles, the solver computes per-cell fill beliefs from
  exact line marginals (log-domain forward-backward, verified against
  brute-force enumeration on 500 random lines). The most extreme beliefs
  match the planted grid 95–98% of the time, so a second DFS phase tries
  whole-line placements best-first by belief likelihood. Beliefs only
  guide the search order — they are never trusted as facts.
- **Fair-share budget.** The work budget is shared fairly across the
  set's puzzles, so one hard puzzle can no longer starve the rest, and
  placement enumeration is counted too, so the 60-second wall is budgeted
  by work, never by the clock.

On the practice set this scores 500,000 (5 of 10 puzzles solved; the house
baseline scores 200,000), in about 22 seconds of the 60-second wall budget.
The exact search alone scores 400,000; the BP-guided phase adds the
fifth puzzle. On two freshly drawn validation sets the solver matches the
exact search (400,000, same four puzzles) — no regression.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see `LICENSE`.
