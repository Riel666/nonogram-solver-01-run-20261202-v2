// Nonogram solver v3: exact line solving + propagation + DFS (v1), plus
// cavity belief propagation (BP) guiding a second DFS phase. Deterministic:
// no clock, no randomness, no environment reads except the input/output dirs.
// Writes /output/<id>/solution.txt for every instance in /input.
//
// v3 vs v1 (practice 400,000 -> 500,000): v1 spent its whole 600k line-solve
// budget on the first hard puzzle and left the rest with zero solves, and
// plain DFS cannot crack the 40-70 random puzzles (placements per line in
// the tens of thousands). BP computes per-cell fill beliefs from exact
// line marginals (log-domain forward-backward, verified vs brute force);
// the most extreme beliefs match the planted grid 95-98% of the time, so a
// DFS that tries whole-line placements best-first by belief likelihood
// solves puzzles the blind search cannot reach (i006 in ~6k solves).
// The budget is shared fairly across puzzles, and the exact DFS still runs
// first with a small cap so small puzzles solve exactly as before.
// Nonogram solver: exact line solving (DP over block placements) +
// constraint propagation to a fixed point. Deterministic: no clock,
// no randomness, no environment reads except the input/output dirs.
// Writes /output/<id>/solution.txt for every instance in /input.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Line = { clues: number[]; cells: Int8Array };

function parsePuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' || l.trim() === '' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Solve one line exactly: return forced assignments [[index, value], ...],
// or null when the line contradicts its clues. O(k*n) via forward/backward DP.
function solveLine(clues: number[], cells: Int8Array): [number, number][] | null {
  lineSolves++;
  puzzleSolves++;
  const n = cells.length;
  const k = clues.length;
  if (k === 0) {
    const out: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return null;
      if (cells[i] === UNKNOWN) out.push([i, EMPTY]);
    }
    return out;
  }
  // filledPrefix[i] = filled cells in [0, i); emptyPrefix likewise.
  const fp = new Int32Array(n + 1);
  const ep = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0);
    ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
  const noEmpty = (a: number, b: number): boolean => ep[b] - ep[a] === 0;
  const fits = (b: number, s: number): boolean => {
    const e = s + clues[b]!;
    if (e > n) return false;
    if (!noEmpty(s, e)) return false;
    if (s > 0 && cells[s - 1] === FILLED) return false;
    if (e < n && cells[e] === FILLED) return false;
    return true;
  };
  // F[b][s]: first b blocks fit in [0, s) with cells after the last block up to s not filled.
  // G[b][s]: first b blocks fit in [0, s) with cell s-1 empty (s >= 1), or s == 0 and b == 0.
  // G is what a block's leading separator needs: F alone lets the previous block end exactly
  // at s, occupying s-1, which would merge two blocks. Computed interleaved by b, since
  // F[b] needs G[b-1] and G[b] needs F[b]. Flat Uint8Arrays: one allocation per table.
  const W = n + 1;
  const F = new Uint8Array((k + 1) * W);
  const G = new Uint8Array((k + 1) * W);
  for (let s = 0; s <= n; s++) F[s] = noFilled(0, s) ? 1 : 0;
  G[0] = 1;
  for (let s = 1; s <= n; s++) G[s] = F[s - 1] && cells[s - 1] !== FILLED ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const bW = b * W;
    const bmW = (b - 1) * W;
    for (let s = 1; s <= n; s++) {
      let ok = F[bW + s - 1] === 1 && cells[s - 1] !== FILLED;
      if (!ok) {
        const t = s - clues[b - 1]!;
        if (t >= 0 && G[bmW + t] === 1 && fits(b - 1, t)) ok = true;
      }
      F[bW + s] = ok ? 1 : 0;
    }
    for (let s = 1; s <= n; s++) G[bW + s] = F[bW + s - 1] === 1 && cells[s - 1] !== FILLED ? 1 : 0;
  }
  if (F[k * W + n] !== 1) return null;
  // B[b][s]: blocks b..k-1 fit in [s, n) with cells [s, first block start) not filled.
  const B = new Uint8Array((k + 1) * W);
  for (let s = 0; s <= n; s++) B[k * W + s] = noFilled(s, n) ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const bW = b * W;
    const bpW = (b + 1) * W;
    for (let s = n - 1; s >= 0; s--) {
      let ok = B[bW + s + 1] === 1 && cells[s] !== FILLED;
      if (!ok) {
        const e = s + clues[b]!;
        if (fits(b, s) && B[bpW + Math.min(e + 1, n)] === 1) ok = true;
      }
      B[bW + s] = ok ? 1 : 0;
    }
  }
  // canFill[i]: some valid placement fills cell i.
  const canFill = new Uint8Array(n);
  for (let b = 0; b < k; b++) {
    const bW = b * W;
    const bpW = (b + 1) * W;
    for (let s = 0; s < n; s++) {
      const e = s + clues[b]!;
      if (e > n) break;
      if (!fits(b, s)) continue;
      if (G[bW + s] !== 1) continue;
      if (B[bpW + Math.min(e + 1, n)] !== 1) continue;
      for (let i = s; i < e; i++) canFill[i] = 1;
    }
  }
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    let canEmpty = false;
    for (let b = 0; b <= k; b++) {
      if (F[b * W + i] === 1 && B[b * W + i + 1] === 1) { canEmpty = true; break; }
    }
    if (canFill[i] !== 1 && !canEmpty) return null;
    if (canFill[i] === 1 && !canEmpty) out.push([i, FILLED]);
    else if (canFill[i] !== 1 && canEmpty) out.push([i, EMPTY]);
  }
  return out;
}

function propagate(width: number, height: number, rows: number[][], cols: number[][], grid: Int8Array, seed: number[] | null): boolean {
  // Returns false on contradiction. Mutates grid to the fixed point.
  // Work-queue: only lines crossed by a newly forced cell are re-solved.
  // seed lists the lines to start from (null = all lines, for a fresh grid);
  // a branch that changed one cell seeds just its row and column, so a
  // search node costs a handful of line solves instead of a full sweep.
  const total = height + width;
  const inQueue = new Uint8Array(total);
  const queue: number[] = [];
  let head = 0;
  const enqueue = (id: number): void => {
    if (inQueue[id] !== 1) { inQueue[id] = 1; queue.push(id); }
  };
  if (seed === null) {
    for (let i = 0; i < total; i++) enqueue(i);
  } else {
    for (const id of seed) enqueue(id);
  }
  const colBuf = new Int8Array(height);
  while (head < queue.length) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    if (id < height) {
      const y = id;
      const forced = solveLine(rows[y]!, grid.subarray(y * width, (y + 1) * width));
      if (forced === null) return false;
      for (const [i, v] of forced) {
        if (grid[y * width + i] === UNKNOWN) {
          grid[y * width + i] = v;
          enqueue(height + i);
        }
      }
    } else {
      const x = id - height;
      for (let y = 0; y < height; y++) colBuf[y] = grid[y * width + x]!;
      const forced = solveLine(cols[x]!, colBuf);
      if (forced === null) return false;
      for (const [i, v] of forced) {
        if (grid[i * width + x] === UNKNOWN) {
          grid[i * width + x] = v;
          enqueue(i);
        }
      }
    }
  }
  return true;
}

// Enumerate every placement of a line's blocks consistent with its known
// cells, up to cap placements; null when more than cap exist.
function enumerateLine(clues: number[], cells: Int8Array, cap: number): Int8Array[] | null {
  const n = cells.length;
  const k = clues.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const rec = (b: number, pos: number): boolean => {
    if (out.length > cap) return false;
    if (b === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return true;
      out.push(Int8Array.from(cur));
      return true;
    }
    let minRest = k - b - 1;
    for (let j = b; j < k; j++) minRest += clues[j]!;
    for (let s = pos; s + minRest <= n; s++) {
      const e = s + clues[b]!;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      for (let i = s; i < e; i++) {
        if (cells[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (e < n && cells[e] === FILLED) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      if (!rec(b + 1, e + 1)) return false;
      for (let i = s; i < e; i++) cur[i] = EMPTY;
    }
    return true;
  };
  rec(0, 0);
  if (out.length > cap) return null;
  return out;
}
// One solveLine call is O(k*n); the budget below keeps the whole set
// far inside the 60 s wall even on a slower grader machine.
let lineSolves = 0;
let puzzleSolves = 0;
let puzzleSolveCap = 0;
// Work budget: line solves are not the only cost — enumerating and scoring
// whole-line placements is pure JS work that solveLine never sees. Count it
// too (one unit per placement-cell scored), so the 60 s wall is budgeted by
// work, never by the clock, and a slower grader still finishes in time.
let workUnits = 0;
let workCap = 0;
const LINE_SOLVE_BUDGET = 360000;
const WORK_BUDGET = 60000000;
function budgetLeft(): number {
  if (workUnits >= workCap) return 0;
  return Math.min(LINE_SOLVE_BUDGET - lineSolves, puzzleSolveCap - puzzleSolves);
}

function solvePuzzle(width: number, height: number, rows: number[][], cols: number[][]): Int8Array {
  const grid = new Int8Array(width * height).fill(UNKNOWN);
  if (!dfs(width, height, rows, cols, grid, null)) {
    // Budget exhausted or contradiction at the root: leave unknowns empty.
    // The grid is still a valid-format answer (0 points for this puzzle).
  }
  return grid;
}

// Depth-first search with propagation at every node. Returns true when the
// grid is fully assigned and consistent; false when the budget ran out
// (caller keeps the partial grid) or the branch contradicts.
function dfs(width: number, height: number, rows: number[][], cols: number[][], grid: Int8Array, seed: number[] | null): boolean {
  if (budgetLeft() <= 0) return false;
  if (!propagate(width, height, rows, cols, grid, seed)) return false;
  // Find the most constrained line (fewest unknowns) and branch on its
  // first unknown cell.
  let best: { isRow: boolean; idx: number; cell: number; unknowns: number } | null = null;
  const consider = (isRow: boolean, idx: number, get: (i: number) => number, len: number): void => {
    let unknowns = 0;
    let first = -1;
    for (let i = 0; i < len; i++) {
      if (get(i) === UNKNOWN) { unknowns++; if (first < 0) first = i; }
    }
    if (unknowns > 0 && (best === null || unknowns < best.unknowns)) {
      best = { isRow, idx, cell: first, unknowns };
    }
  };
  for (let y = 0; y < height; y++) consider(true, y, (i) => grid[y * width + i]!, width);
  for (let x = 0; x < width; x++) consider(false, x, (i) => grid[i * width + x]!, height);
  if (best === null) return true; // fully assigned and consistent
  const b = best;
  // Branch over the whole line's placements when few enough: one placement
  // fixes the entire line at once, which prunes far harder than one cell.
  const lineBuf = new Int8Array(b.isRow ? width : height);
  if (b.isRow) {
    for (let i = 0; i < width; i++) lineBuf[i] = grid[b.idx * width + i]!;
  } else {
    for (let i = 0; i < height; i++) lineBuf[i] = grid[i * width + b.idx]!;
  }
  const placements = enumerateLine(b.isRow ? rows[b.idx]! : cols[b.idx]!, lineBuf, 64);
  if (placements !== null && placements.length > 1) {
    for (const p of placements) {
      const next = Int8Array.from(grid);
      const seed: number[] = [];
      if (b.isRow) {
        for (let i = 0; i < width; i++) {
          next[b.idx * width + i] = p[i]!;
          if (p[i] !== lineBuf[i]) seed.push(height + i);
        }
        seed.push(b.idx);
      } else {
        for (let i = 0; i < height; i++) {
          next[i * width + b.idx] = p[i]!;
          if (p[i] !== lineBuf[i]) seed.push(i);
        }
        seed.push(height + b.idx);
      }
      if (dfs(width, height, rows, cols, next, seed)) {
        grid.set(next);
        return true;
      }
      if (budgetLeft() <= 0) return false;
    }
    return false;
  }
  const pos = b.isRow ? b.idx * width + b.cell : b.cell * width + b.idx;
  for (const v of [FILLED, EMPTY]) {
    const next = Int8Array.from(grid);
    next[pos] = v;
    if (dfs(width, height, rows, cols, next, [Math.floor(pos / width), height + (pos % width)])) {
      grid.set(next);
      return true;
    }
    if (budgetLeft() <= 0) return false;
  }
  return false;
}


function isSolved(width: number, height: number, grid: Int8Array): boolean {
  for (let i = 0; i < width * height; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

// The line (row or column) with the fewest unknown cells, with its
// unknown positions along the line; null when the grid is fully assigned.
function mostConstrainedLine(width: number, height: number, grid: Int8Array): { isRow: boolean; idx: number; unknowns: number[] } | null {
  let best: { isRow: boolean; idx: number; unknowns: number[] } | null = null;
  const consider = (isRow: boolean, idx: number, get: (i: number) => number, len: number): void => {
    const unknowns: number[] = [];
    for (let i = 0; i < len; i++) if (get(i) === UNKNOWN) unknowns.push(i);
    if (unknowns.length > 0 && (best === null || unknowns.length < best.unknowns.length)) {
      best = { isRow, idx, unknowns };
    }
  };
  for (let y = 0; y < height; y++) consider(true, y, (i) => grid[y * width + i]!, width);
  for (let x = 0; x < width; x++) consider(false, x, (i) => grid[i * width + x]!, height);
  return best;
}

// ---- Belief propagation (cavity BP) ----
// Weighted line marginals in the log domain. a0/a1 are per-cell log-weights
// for empty/filled coming from the OTHER factor (the cavity). Verified
// against brute-force enumeration on 500 random small lines (0 mismatches).
const NEGW = -1e100;
function logAddExp(a: number, b: number): number {
  if (a < -1e90) return b;
  if (b < -1e90) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}
function lineMarginals(clues: number[], a0: Float64Array, a1: Float64Array): { m1: Float64Array; logZ: number } | null {
  const n = a0.length, k = clues.length;
  const W = n + 1;
  const pref1 = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref1[i + 1] = pref1[i]! + a1[i]!;
  const pref0 = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref0[i + 1] = pref0[i]! + a0[i]!;
  const F = new Float64Array((k + 1) * W).fill(NEGW);
  const G = new Float64Array((k + 1) * W).fill(NEGW);
  for (let s = 0; s <= n; s++) F[s] = pref0[s]!;
  G[0] = 0;
  for (let s = 1; s <= n; s++) G[s] = F[s - 1]! + a0[s - 1]!;
  for (let b = 1; b <= k; b++) {
    const bW = b * W, bmW = (b - 1) * W;
    const len = clues[b - 1]!;
    for (let s = 1; s <= n; s++) {
      let v = F[bW + s - 1]! + a0[s - 1]!;
      const t = s - len;
      if (t >= 0 && G[bmW + t]! > NEGW / 2) {
        v = logAddExp(v, G[bmW + t]! + (pref1[s]! - pref1[t]!));
      }
      F[bW + s] = v;
    }
    for (let s = 1; s <= n; s++) G[bW + s] = F[bW + s - 1]! + a0[s - 1]!;
  }
  const logZ = F[k * W + n]!;
  if (logZ <= NEGW / 2) return null;
  const B = new Float64Array((k + 1) * W).fill(NEGW);
  for (let s = 0; s <= n; s++) B[k * W + s] = pref0[n]! - pref0[s]!;
  for (let b = k - 1; b >= 0; b--) {
    const bW = b * W, bpW = (b + 1) * W;
    const len = clues[b]!;
    for (let s = n - 1; s >= 0; s--) {
      let v = B[bW + s + 1]! + a0[s]!;
      const e = s + len;
      if (e <= n) {
        const sep = e < n ? a0[e]! : 0;
        const nxt = B[bpW + Math.min(e + 1, n)]!;
        if (nxt > NEGW / 2) v = logAddExp(v, (pref1[e]! - pref1[s]!) + sep + nxt);
      }
      B[bW + s] = v;
    }
  }
  const m1 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let lz0 = NEGW;
    for (let b = 0; b <= k; b++) {
      const f = F[b * W + i]!;
      const bb = B[b * W + i + 1]!;
      if (f > NEGW / 2 && bb > NEGW / 2) lz0 = logAddExp(lz0, f + a0[i]! + bb);
    }
    let lz1 = NEGW;
    for (let b = 0; b < k; b++) {
      const len = clues[b]!;
      const bW = b * W, bpW = (b + 1) * W;
      for (let s = Math.max(0, i - len + 1); s <= Math.min(i, n - len); s++) {
        const e = s + len;
        const g = G[bW + s]!;
        if (g <= NEGW / 2) continue;
        const sep = e < n ? a0[e]! : 0;
        const nxt = B[bpW + Math.min(e + 1, n)]!;
        if (nxt <= NEGW / 2) continue;
        lz1 = logAddExp(lz1, g + (pref1[e]! - pref1[s]!) + sep + nxt);
      }
    }
    m1[i] = Math.exp(lz1 - logZ);
  }
  return { m1, logZ };
}

// Cavity BP: row/column factors exchange per-cell fill probabilities.
// Two iterations, damping 0.5. On planted random puzzles the most extreme
// beliefs (|b-0.5| >= 0.4) match the planted grid 95-98% of the time, so
// they guide the search; they are never trusted as hard facts.
function bpBeliefs(width: number, height: number, rows: number[][], cols: number[][], fixed: Int8Array, iters: number, damp: number): Float64Array {
  const W = width, H = height;
  const N = W * H;
  const clamp = (v: number): number => Math.min(1 - 1e-9, Math.max(1e-9, v));
  const R = new Float64Array(N).fill(0.5);
  const C = new Float64Array(N).fill(0.5);
  const uni0 = new Float64Array(Math.max(W, H)).fill(0);
  const uni1 = new Float64Array(Math.max(W, H)).fill(0);
  for (let y = 0; y < H; y++) {
    const m = lineMarginals(rows[y]!, uni0.subarray(0, W), uni1.subarray(0, W));
    if (m) for (let x = 0; x < W; x++) R[y * W + x] = m.m1[x]!;
  }
  for (let x = 0; x < W; x++) {
    const m = lineMarginals(cols[x]!, uni0.subarray(0, H), uni1.subarray(0, H));
    if (m) for (let y = 0; y < H; y++) C[y * W + x] = m.m1[y]!;
  }
  const nR = new Float64Array(N), nC = new Float64Array(N);
  const rowA0 = new Float64Array(W), rowA1 = new Float64Array(W);
  const colA0 = new Float64Array(H), colA1 = new Float64Array(H);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const c = clamp(C[y * W + x]!);
        const fx = fixed[y * W + x]!;
        rowA1[x] = Math.log(c) + (fx === 0 ? -50 : 0);
        rowA0[x] = Math.log(1 - c) + (fx === 1 ? -50 : 0);
      }
      const m = lineMarginals(rows[y]!, rowA0, rowA1);
      if (m) for (let x = 0; x < W; x++) nR[y * W + x] = m.m1[x]!;
      else for (let x = 0; x < W; x++) nR[y * W + x] = R[y * W + x]!;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const r = clamp(R[y * W + x]!);
        const fx = fixed[y * W + x]!;
        colA1[y] = Math.log(r) + (fx === 0 ? -50 : 0);
        colA0[y] = Math.log(1 - r) + (fx === 1 ? -50 : 0);
      }
      const m = lineMarginals(cols[x]!, colA0, colA1);
      if (m) for (let y = 0; y < H; y++) nC[y * W + x] = m.m1[y]!;
      else for (let y = 0; y < H; y++) nC[y * W + x] = C[y * W + x]!;
    }
    for (let i = 0; i < N; i++) {
      R[i] = damp * R[i]! + (1 - damp) * nR[i]!;
      C[i] = damp * C[i]! + (1 - damp) * nC[i]!;
    }
  }
  const b = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const fx = fixed[i]!;
    if (fx === 1) { b[i] = 1; continue; }
    if (fx === 0) { b[i] = 0; continue; }
    const r = clamp(R[i]!), c = clamp(C[i]!);
    const f = r * c, e = (1 - r) * (1 - c);
    b[i] = f / (f + e);
  }
  return b;
}

// Count the valid placements of a line consistent with its known cells
// (float64; exact for the counts here, far below 2^53). O(k*n) — far
// cheaper than enumerating placements, so it decides whether enumerating
// for branching is even worth attempting.
function countLine(clues: number[], cells: Int8Array): number {
  const n = cells.length, k = clues.length;
  const W = n + 1;
  const fp = new Int32Array(n + 1), ep = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) { fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0); ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0); }
  const noFilled = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
  const noEmpty = (a: number, b: number): boolean => ep[b] - ep[a] === 0;
  const fits = (b: number, s: number): boolean => {
    const e = s + clues[b]!;
    if (e > n) return false;
    if (!noEmpty(s, e)) return false;
    if (s > 0 && cells[s - 1] === FILLED) return false;
    if (e < n && cells[e] === FILLED) return false;
    return true;
  };
  const F = new Float64Array((k + 1) * W);
  const G = new Float64Array((k + 1) * W);
  for (let s = 0; s <= n; s++) F[s] = noFilled(0, s) ? 1 : 0;
  G[0] = 1;
  for (let s = 1; s <= n; s++) G[s] = (F[s - 1] === 1 && cells[s - 1] !== FILLED) ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const bW = b * W, bmW = (b - 1) * W;
    const len = clues[b - 1]!;
    for (let s = 1; s <= n; s++) {
      let c = F[bW + s - 1] * (cells[s - 1] === FILLED ? 0 : 1);
      const t = s - len;
      if (t >= 0 && G[bmW + t] > 0 && fits(b - 1, t)) c += G[bmW + t];
      F[bW + s] = c;
    }
    for (let s = 1; s <= n; s++) G[bW + s] = F[bW + s - 1] * (cells[s - 1] === FILLED ? 0 : 1);
  }
  return F[k * W + n]!;
}

// Belief-scored placement DFS: at each node, take the most constrained
// line, enumerate its placements (cap 2048), and try them best-first by
// log-likelihood under the BP beliefs. Falls back to branching on the
// most extreme-belief unknown cell, likely value first.
function dfsBelief(width: number, height: number, rows: number[][], cols: number[][], grid: Int8Array, beliefs: Float64Array, seed: number[] | null = null, logB: Float64Array | null = null, log1B: Float64Array | null = null): boolean {
  if (budgetLeft() <= 0) return false;
  if (!propagate(width, height, rows, cols, grid, seed)) return false;
  const line = mostConstrainedLine(width, height, grid);
  if (line === null) return true;
  const len = line.isRow ? width : height;
  const buf = new Int8Array(len);
  if (line.isRow) for (let i = 0; i < len; i++) buf[i] = grid[line.idx * width + i]!;
  else for (let i = 0; i < len; i++) buf[i] = grid[i * width + line.idx]!;
  // Only enumerate when the line has few enough placements; counting is
  // O(k*n) while enumerating a line with tens of thousands of placements
  // would burn the whole wall budget for nothing.
  const nPlaces = countLine(line.isRow ? rows[line.idx]! : cols[line.idx]!, buf);
  const placements = nPlaces > 1 && nPlaces <= 2048 ? enumerateLine(line.isRow ? rows[line.idx]! : cols[line.idx]!, buf, 2048) : null;
  if (placements !== null && placements.length > 1) {
    workUnits += placements.length * len;
    if (workUnits >= workCap) return false;
    const scored = placements.map((pl) => {
      let s = 0;
      for (let i = 0; i < len; i++) {
        if (buf[i] !== UNKNOWN) continue;
        const pos = line.isRow ? line.idx * width + i : i * width + line.idx;
        s += pl[i] === FILLED ? logB![pos]! : log1B![pos]!;
      }
      return { pl, s };
    });
    scored.sort((a, b) => b.s - a.s);
    for (const { pl } of scored) {
      const next = Int8Array.from(grid);
      const seed: number[] = [];
      if (line.isRow) {
        for (let i = 0; i < len; i++) { next[line.idx * width + i] = pl[i]!; if (pl[i] !== buf[i]) seed.push(height + i); }
        seed.push(line.idx);
      } else {
        for (let i = 0; i < len; i++) { next[i * width + line.idx] = pl[i]!; if (pl[i] !== buf[i]) seed.push(i); }
        seed.push(height + line.idx);
      }
      if (dfsBelief(width, height, rows, cols, next, beliefs, seed, logB, log1B)) { grid.set(next); return true; }
      if (budgetLeft() <= 0) return false;
    }
    return false;
  }
  let best = -1, bestS = -1;
  for (let i = 0; i < width * height; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = Math.abs(beliefs[i]! - 0.5);
    if (s > bestS) { bestS = s; best = i; }
  }
  if (best === -1) return true;
  const likely = beliefs[best]! > 0.5 ? FILLED : EMPTY;
  for (const v of [likely, 1 - likely]) {
    const next = Int8Array.from(grid);
    next[best] = v;
    if (dfsBelief(width, height, rows, cols, next, beliefs, [Math.floor(best / width), height + (best % width)], logB, log1B)) { grid.set(next); return true; }
    if (budgetLeft() <= 0) return false;
  }
  return false;
}

const ids = readdirSync(I).sort();
for (let n = 0; n < ids.length; n++) {
  const id = ids[n]!;
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // Fair share of the remaining global budget for the remaining puzzles.
  puzzleSolves = 0;
  puzzleSolveCap = Math.floor((LINE_SOLVE_BUDGET - lineSolves) / (ids.length - n));
  const fairCap = puzzleSolveCap;
  // Phase 1: exact DFS (v1), small cap — solves the small puzzles cheaply.
  workUnits = 0;
  workCap = Math.floor(WORK_BUDGET / ids.length);
  puzzleSolveCap = Math.min(5000, fairCap);
  let grid = solvePuzzle(p.width, p.height, p.rows, p.cols);
  if (!isSolved(p.width, p.height, grid)) {
    // Phase 2: BP-guided DFS with the rest of this puzzle's fair share.
    puzzleSolves = 0;
    puzzleSolveCap = fairCap - Math.min(5000, fairCap);
    const fixed = new Int8Array(p.width * p.height).fill(UNKNOWN);
    const beliefs = bpBeliefs(p.width, p.height, p.rows, p.cols, fixed, 2, 0.5);
    const logB = new Float64Array(p.width * p.height);
    const log1B = new Float64Array(p.width * p.height);
    for (let i = 0; i < logB.length; i++) {
      const b = Math.min(0.999, Math.max(0.001, beliefs[i]!));
      logB[i] = Math.log(b);
      log1B[i] = Math.log(1 - b);
    }
    const grid2 = new Int8Array(p.width * p.height).fill(UNKNOWN);
    if (dfsBelief(p.width, p.height, p.rows, p.cols, grid2, beliefs, null, logB, log1B)) grid = grid2;
  }
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
