// Nonogram solver: exact line solving (forward/backward DP) to a fixed point,
// then depth-first search branching on whole line placements (the line with the
// fewest consistent placements first). Deterministic: every budget is counted
// in work (line solves / search nodes), never in wall-clock time.
//
// Usage (local): MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
// In the sandbox: node /bot/main.ts reads /input and writes /output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------
// Scratch buffers, reused by every line solve (max line length is 70 here,
// sized with headroom). Single-threaded, calls are sequential, so sharing is safe.
const MAXL = 128;
const MAXK = 64;
const F = new Int32Array((MAXK + 1) * (MAXL + 1));
const B = new Int32Array((MAXK + 1) * (MAXL + 1));
const CNT = new Float64Array((MAXK + 1) * (MAXL + 1));
const lineBuf = new Int8Array(MAXL);
const outBuf = new Int8Array(MAXL);
const fillDiff = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY for L cells,
 * `clue` the block lengths. Writes the forced cells into `out` (same length)
 * and returns true, or false when no arrangement fits the clue.
 */
function solveLine(line, L, clue, out) {
  return solveLineInner(line, L, clue, out);
}

// prefix arrays (reused)
const preE = new Int32Array(MAXL + 1);
const preF = new Int32Array(MAXL + 1);

function solveLineInner(line, L, clue, out) {
  const k = clue.length;
  const W1 = L + 1;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  // F[j][i]
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) F[j * W1] = 0; // no room for blocks in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = F[row + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = F[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && F[prev + s - 1] === 1;
      }
      F[row + i] = ok ? 1 : 0;
    }
  }
  if (F[k * W1 + L] !== 1) return false;
  // B[j][i]: blocks j..k-1 fit in [i, L). B[k][i] = no filled in [i, L).
  for (let i = 0; i <= L; i++) B[k * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) B[j * W1 + L] = 0; // no room for blocks past the end
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W1;
    const next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      // skip cell i (it is empty): blocks j.. still fit in [i+1, L)
      let ok = line[i] !== FILLED && B[row + i + 1] === 1;
      const en = i + len;
      if (!ok && en <= L && noEmpty(i, en)) {
        if (j === k - 1) ok = B[k * W1 + en] === 1;
        else ok = en < L && line[en] !== FILLED && B[next + en + 1] === 1;
      }
      B[row + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some j with F[j][c] and B[j][c+1]
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (F[j * W1 + c] === 1 && B[j * W1 + c + 1] === 1) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  // fill marks: for every block j and every feasible start s, mark [s, s+len)
  for (let i = 0; i <= L; i++) fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = F[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && F[j * W1 + s - 1] === 1;
      if (!left) continue;
      const en = s + len;
      let right;
      if (j === k - 1) right = B[k * W1 + en] === 1;
      else right = en < L && line[en] !== FILLED && B[(j + 1) * W1 + en + 1] === 1;
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[en]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    const cf = run > 0;
    const ce = canEmpty[c] === 1;
    if (!cf && !ce) return false;
    out[c] = cf && ce ? UNKNOWN : cf ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Count the placements of `clue` consistent with `line`, capped at `cap`.
 * Returns the count (<= cap).
 */
function countPlacements(line, L, clue, cap) {
  const k = clue.length;
  const W1 = L + 1;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  for (let i = 0; i <= L; i++) CNT[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) CNT[j * W1] = 0; // no room for blocks in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? CNT[row + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = CNT[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = CNT[prev + s - 1];
        v += add;
        if (v > cap) v = cap;
      }
      CNT[row + i] = v > cap ? cap : v;
    }
  }
  return CNT[k * W1 + L];
}

/**
 * Enumerate all placements of `clue` consistent with `line` (placements are
 * arrays of block start positions, in deterministic order). Stops after
 * `limit` placements; returns the list found.
 */
function enumPlacements(line, L, clue, limit) {
  const k = clue.length;
  const out = [];
  const starts = new Int32Array(k);
  // suffix minimum start for block j given previous end
  function rec(j, minStart) {
    if (out.length >= limit) return;
    if (j === k) {
      // Every cell from the end of the last block on must be empty: the
      // first trailing cell is minStart - 1 (the would-be separator).
      const from = k === 0 ? 0 : minStart - 1;
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    // latest start: leave room for remaining blocks (len + 1 each) after this one
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const maxStart = L - len - rem;
    for (let s = minStart; s <= maxStart; s++) {
      if (out.length >= limit) return;
      // block cells must not be EMPTY
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      // the gap between the previous block's end (minStart - 1) and s must
      // hold no FILLED cell (it is all separator / leading empties)
      const gapFrom = j === 0 ? 0 : minStart - 1;
      for (let i = gapFrom; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------
let work = 0; // line solves spent (deterministic budget unit)

function propagate(puzzle, grid, rowDirtyInit, colDirtyInit) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = rowDirtyInit ?? new Uint8Array(H).fill(1);
  const colDirty = colDirtyInit ?? new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (lineBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      work++;
      if (!solveLine(lineBuf, W, rows[y], outBuf)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (outBuf[x] !== lineBuf[x]) {
          grid[y * W + x] = outBuf[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      work++;
      if (!solveLine(lineBuf, H, cols[x], outBuf)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (outBuf[y] !== lineBuf[y]) {
          grid[y * W + x] = outBuf[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  // A full grid was never re-checked line by line (full lines are skipped
  // above), so verify every clue before calling it solved.
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

// Whether a full grid satisfies every clue.
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const line = [];
    for (let x = 0; x < W; x++) line.push(grid[y * W + x]);
    if (!same(lineClue(line), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const line = [];
    for (let y = 0; y < H; y++) line.push(grid[y * W + x]);
    if (!same(lineClue(line), cols[x])) return false;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
// Pick the branching line: the row or column with the fewest consistent
// placements (> 1). Returns {isRow, index, placements} or null when the grid
// is already determined. Only the lines with the fewest unknown cells are
// counted (placement count tracks unknown count closely), to keep the pick
// itself cheap.
function pickBranch(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  // gather candidate lines: (unknown count, isRow, index)
  const cands = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push([unk, true, y]);
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push([unk, false, x]);
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a[0] - b[0]);
  let best = null;
  let bestCount = Infinity;
  const TOP = Math.min(cands.length, 8);
  for (let i = 0; i < TOP; i++) {
    const [, isRow, idx] = cands[i];
    const L = isRow ? W : H;
    const clue = isRow ? rows[idx] : cols[idx];
    if (isRow) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[idx * W + x];
    } else {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + idx];
    }
    const c = countPlacements(lineBuf, L, clue, 65);
    if (c > 1 && c < bestCount) {
      bestCount = c;
      best = { isRow, index: idx, count: c };
      if (c === 2) break;
    }
  }
  if (!best) return null;
  const L = best.isRow ? W : H;
  const clue = best.isRow ? rows[best.index] : cols[best.index];
  if (best.isRow) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[best.index * W + x];
  } else {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + best.index];
  }
  const placements = enumPlacements(lineBuf, L, clue, 64);
  best.placements = placements;
  return best;
}

// Full probing (kit's probe(), reimplemented): line solving, then every
// unknown cell tried both ways; a value that contradicts is ruled out, and
// the cells both trials agree on are set. Repeats passes until nothing moves.
// Trials propagate locally from the tried cell's row and column only (the
// grid is already at a fixed point), which keeps each trial cheap.
// Returns 'solved', 'stuck' or 'contradiction'. Grid changed in place.
function fullProbe(puzzle, grid, budget) {
  const { width: W, height: H } = puzzle;
  let r = propagate(puzzle, grid);
  if (r !== 'stuck') return r;
  const trial = (cell, value) => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const st = propagate(puzzle, g, dr, dc);
    return { grid: g, status: st };
  };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > budget) return 'stuck';
      const a = trial(cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (work > budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        // the trial grid is already at a fixed point: take it whole
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid);
          if (rr !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells (rows and columns both considered).
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// DFS with pass-based probing at every node: settle the grid with fullProbe
// (line solving + probing passes), then branch on one cell. Each node's probe
// re-tries every unknown cell, but a trial on an already-settled grid is cheap
// (local propagation only), so a node costs a few thousand line solves and the
// probing cascade collapses the tree that plain placement DFS thrashes in.
function dfs4(puzzle, grid, budget, depth) {
  const st = fullProbe(puzzle, grid, budget);
  if (st === 'contradiction') return null;
  if (st === 'solved') return grid;
  if (work > budget) return null;
  const cell = branchCell(puzzle, grid);
  if (cell < 0) return null;
  for (const value of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = value;
    const r = dfs4(puzzle, g, budget, depth + 1);
    if (r) return r;
    if (work > budget) return null;
  }
  return null;
}

function applyPlacement(grid, puzzle, branch, starts) {
  const { width: W } = puzzle;
  const clue = branch.isRow ? puzzle.rows[branch.index] : puzzle.cols[branch.index];
  const L = branch.isRow ? W : puzzle.height;
  // build the full line for this placement
  const line = new Int8Array(L).fill(EMPTY);
  for (let j = 0; j < clue.length; j++) {
    for (let i = 0; i < clue[j]; i++) line[starts[j] + i] = FILLED;
  }
  if (branch.isRow) {
    for (let x = 0; x < W; x++) grid[branch.index * W + x] = line[x];
  } else {
    for (let y = 0; y < puzzle.height; y++) grid[y * W + branch.index] = line[y];
  }
}

// DFS with a node budget. Returns the solved grid or null.
function dfs(puzzle, grid, budget, depth) {
  if (work > budget) return null;
  const st = propagate(puzzle, grid);
  if (st === 'contradiction') return null;
  if (st === 'solved') return grid;
  if (work > budget) return null;
  const branch = pickBranch(puzzle, grid);
  if (!branch) return null; // determined but propagate said stuck: should not happen
  if (branch.placements.length === 0) return null;
  // If the line has many placements, fall back to branching on a single cell
  // of that line: the first unknown cell, FILLED first (density ~0.5, and
  // filled-first matched the reference solver's order).
  if (branch.count > 64) {
    const { width: W } = puzzle;
    let cell = -1;
    if (branch.isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[branch.index * W + x] === UNKNOWN) { cell = branch.index * W + x; break; }
      }
    } else {
      for (let y = 0; y < puzzle.height; y++) {
        if (grid[y * W + branch.index] === UNKNOWN) { cell = y * W + branch.index; break; }
      }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = dfs(puzzle, g, budget, depth + 1);
      if (r) return r;
      if (work > budget) return null;
    }
    return null;
  }
  for (const starts of branch.placements) {
    const g = grid.slice();
    applyPlacement(g, puzzle, branch, starts);
    const r = dfs(puzzle, g, budget, depth + 1);
    if (r) return r;
    if (work > budget) return null;
  }
  return null;
}

function solvePuzzle(puzzle, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  if (puzzle.width * puzzle.height <= 2500) {
    // Mediums and smalls: DFS with probing at every node. The first dfs4
    // call settles the root (line solving + probing passes), so no separate
    // root probe is needed.
    const solved = dfs4(puzzle, grid, budget, 0);
    return solved ?? grid;
  }
  // Big puzzles (60-70 a side): probing moves almost nothing, so the whole
  // budget goes to placement DFS (unchanged from v1).
  const solved = dfs(puzzle, grid, budget, 0);
  return solved ?? grid;
}

// ---------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Work budgets, in line solves: work-based (never the wall clock), so two
// runs agree byte for byte. Sized by puzzle so the whole set stays near
// 600k line solves worst case: small puzzles solve in <2k, mediums get
// room for a full probe, big ones get a bounded DFS that cannot eat the
// wall on a slow 1-CPU grader (60 s wall).
function puzzleBudget(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return 10000;
  if (cells <= 2500) return 250000;
  return 25000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const startWork = work;
  const grid = solvePuzzle(puzzle, startWork + puzzleBudget(puzzle));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
