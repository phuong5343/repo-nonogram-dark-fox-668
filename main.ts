// Nonogram solver: line DP + failed-literal probing + placement DFS.
//
// Design (written from scratch for this entry):
//  - Every line (row/column) is solved exactly by a forward/backward DP over
//    its block clues: a cell is forced when it takes the same value in every
//    placement consistent with the cells already known. Lines are re-solved
//    from a work queue until a fixed point.
//  - Failed-literal probing: try each unknown cell both ways; a value that
//    contradicts fixes the cell to the other value. Probing repeats until no
//    cell can be fixed that way.
//  - Depth-first search branches on the line with the fewest feasible
//    placements, propagating after every guess, with a node budget that
//    scales with puzzle size. If the budget runs out, the best partial grid
//    found so far is answered (unknown cells written as '.') so every puzzle
//    is always answered in the stated format.
//  - Deterministic: no clock reads, no environment-based variation, no
//    randomness. All work budgets are counts of operations, never time, so
//    two runs write the same bytes.
//
// I/O: reads $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input), writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output). puzzle.txt line 0
// is "W H", then H row-clue lines, then W column-clue lines; an empty clue
// is written "0". The answer is one line per row, '#' filled, '.' empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- tuning ---
// Work budgets, in operations, scaled by puzzle size (never by wall clock).
const PROBE_BUDGET_PER_CELL = 2; // failed-literal attempts per puzzle cell
const DFS_NODES_SMALL = 4000; // puzzles under 1500 cells
const DFS_NODES_MEDIUM = 40; // 40..50-a-side: a guess cascade re-solves lines
const DFS_NODES_LARGE = 10; // dozens of times per node, so nodes are dear;
// the set's 60 s wall is shared by all 10 puzzles, and a run past it
// earns nothing, so hard puzzles fail fast and keep their 0.
const PLACEMENT_CAP = 512; // a line with more placements is a poor branch
// A line with more unknowns than this is not worth enumerating: its
// placements are too many to branch on, so the search falls back to
// branching on a single cell instead.
const PLACEMENT_BRANCH_MAX_UNKNOWN = 30;

// ---------------------------------------------------------------- parsing --
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c] ?? '0'));
  return { W, H, rows, cols };
}

// ------------------------------------------------------------- line solver -
// Solve one line of length n with block clues `blocks` against `known`
// (-1 unknown, 0 empty, 1 filled). Returns null on contradiction, otherwise
// a list of [index, value] forced cells (possibly empty).
//
// Forward table pref[i][j]: the first i cells can be satisfied with the
// first j blocks and cell i-1 empty (or i == 0). Backward table suff[i][j]:
// cells i..n-1 can be satisfied with blocks j..k-1 from a block boundary at
// i. A cell is fillable when some block covering it fits between a true
// pref and a true suff entry; it is emptiable when a pref/suff pair meets
// across it. A cell with exactly one option is forced.
function solveLine(n, blocks, known) {
  const k = blocks.length;
  const W = k + 1;
  const idx = (i, j) => i * W + j;
  const pref = new Uint8Array((n + 1) * W);
  pref[idx(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!pref[idx(i, j)]) continue;
      if (known[i] !== 1) pref[idx(i + 1, j)] = 1; // cell i empty
      if (j < k) {
        const len = blocks[j];
        if (i + len <= n) {
          let ok = true;
          for (let t = 0; t < len; t++) {
            if (known[i + t] === 0) { ok = false; break; }
          }
          if (ok) {
            if (i + len === n) pref[idx(n, j + 1)] = 1;
            else if (known[i + len] !== 1) pref[idx(i + len + 1, j + 1)] = 1;
          }
        }
      }
    }
  }
  if (!pref[idx(n, k)]) return null;
  // blockEnd[i][j]: the first i cells are satisfied with the first j blocks
  // and block j ends exactly at cell i-1. pref alone misses this state: it
  // only records a boundary once the separator after a block is consumed,
  // so a cell that is itself the separator after a block would look
  // unfillable-as-empty. Both tables are needed for the can-be-empty test.
  const blockEnd = new Uint8Array((n + 1) * W);
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1];
    for (let i = len; i <= n; i++) {
      if (!pref[idx(i - len, j - 1)]) continue;
      let ok = true;
      for (let t = 0; t < len; t++) {
        if (known[i - len + t] === 0) { ok = false; break; }
      }
      if (ok) blockEnd[idx(i, j)] = 1;
    }
  }
  const suff = new Uint8Array((n + 1) * W);
  suff[idx(n, k)] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      if (i < n && known[i] !== 1 && suff[idx(i + 1, j)]) suff[idx(i, j)] = 1;
      if (j < k && i < n) {
        const len = blocks[j];
        if (i + len <= n) {
          let ok = true;
          for (let t = 0; t < len; t++) {
            if (known[i + t] === 0) { ok = false; break; }
          }
          if (ok) {
            if (i + len === n) {
              if (suff[idx(n, j + 1)]) suff[idx(i, j)] = 1;
            } else if (known[i + len] !== 1 && suff[idx(i + len + 1, j + 1)]) {
              suff[idx(i, j)] = 1;
            }
          }
        }
      }
    }
  }
  // Whether block j can start at s (cells free, separator free).
  const blockOk = [];
  for (let j = 0; j < k; j++) {
    const row = new Uint8Array(n + 1);
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      let ok = true;
      for (let t = 0; t < len; t++) {
        if (known[s + t] === 0) { ok = false; break; }
      }
      if (ok && s + len < n && known[s + len] === 1) ok = false;
      row[s] = ok ? 1 : 0;
    }
    blockOk.push(row);
  }
  const forced = [];
  for (let p = 0; p < n; p++) {
    if (known[p] !== -1) continue;
    let canEmpty = false;
    let canFill = false;
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        // Cell p empty: either the prefix ends cleanly before p, or block j
        // ends exactly at p-1 and p is its separator.
        if ((pref[idx(p, j)] || blockEnd[idx(p, j)]) && suff[idx(p + 1, j)]) { canEmpty = true; break; }
      }
    }
    if (known[p] !== 0) {
      outer: for (let j = 0; j < k; j++) {
        const len = blocks[j];
        const sMin = Math.max(0, p - len + 1);
        const sMax = Math.min(p, n - len);
        for (let s = sMin; s <= sMax; s++) {
          if (!blockOk[j][s]) continue;
          if (!pref[idx(s, j)]) continue;
          const after = s + len === n ? suff[idx(n, j + 1)] : suff[idx(s + len + 1, j + 1)];
          if (after) { canFill = true; break outer; }
        }
      }
    }
    if (!canEmpty && !canFill) return null;
    if (canFill && !canEmpty) forced.push([p, 1]);
    else if (canEmpty && !canFill) forced.push([p, 0]);
  }
  return forced;
}

// ------------------------------------------------------------------ solver --
class Solver {
  constructor(puzzle) {
    this.W = puzzle.W;
    this.H = puzzle.H;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.lineScratch = new Int8Array(Math.max(puzzle.W, puzzle.H));
  }

  // Extract a line's known cells into the scratch buffer.
  readLine(grid, id, scratch) {
    const { W, H } = this;
    if (id < H) {
      const base = id * W;
      for (let c = 0; c < W; c++) scratch[c] = grid[base + c];
      return W;
    }
    const col = id - H;
    for (let r = 0; r < H; r++) scratch[r] = grid[r * W + col];
    return H;
  }

  // Write forced cells of a line back into the grid; returns the changed
  // cell positions as [row, col] pairs, or null on contradiction.
  applyLine(grid, id, forced) {
    const { W, H } = this;
    const changed = [];
    for (const [p, v] of forced) {
      let r, c;
      if (id < H) { r = id; c = p; } else { r = p; c = id - H; }
      const at = r * W + c;
      if (grid[at] === -1) {
        grid[at] = v;
        changed.push([r, c]);
      } else if (grid[at] !== v) {
        return null;
      }
    }
    return changed;
  }

  // Propagate to a fixed point. `seeds` is a list of line ids to start
  // from (null = every line). Returns false on contradiction.
  //
  // Scheduling is by rounds, not by a queue: each round solves every dirty
  // line once, then repeats with the lines the round's changes touched.
  // A queue re-solves a line once per cell change that lands on it after
  // it was last solved, so one deep cascade re-solves the same lines
  // dozens of times; rounds batch those changes and cut the line solves
  // per propagation several-fold. Both schedules reach the same fixed
  // point (line solving is monotone), so the result is identical.
  propagate(grid, seeds) {
    const { W, H } = this;
    const total = W + H;
    const dirty = new Uint8Array(total);
    let dirtyList = [];
    const mark = (id) => {
      if (!dirty[id]) { dirty[id] = 1; dirtyList.push(id); }
    };
    if (seeds) {
      for (const id of seeds) mark(id);
    } else {
      for (let id = 0; id < total; id++) mark(id);
    }
    while (dirtyList.length > 0) {
      const round = dirtyList;
      dirtyList = [];
      for (const id of round) dirty[id] = 0;
      for (const id of round) {
        const isRow = id < H;
        const n = this.readLine(grid, id, this.lineScratch);
        const clues = isRow ? this.rows[id] : this.cols[id - H];
        const forced = solveLine(n, clues, this.lineScratch);
        if (forced === null) return false;
        if (forced.length === 0) continue;
        const changed = this.applyLine(grid, id, forced);
        if (changed === null) return false;
        for (const [r, c] of changed) mark(isRow ? H + c : r);
      }
    }
    return true;
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
    return true;
  }

  countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) n++;
    return n;
  }

  // Failed-literal probing: for each unknown cell, try both values with
  // propagation; a value that contradicts fixes the cell the other way.
  // Returns false only if the grid itself is contradictory.
  probe(grid, budget) {
    const { W, H } = this;
    let attempts = 0;
    for (;;) {
      if (!this.propagate(grid, null)) return false;
      if (this.isSolved(grid)) return true;
      // Candidate cells, most-constrained lines first: a cell whose row or
      // column has few unknowns is the most likely to fail a literal.
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] === -1) { rowU[r]++; colU[c]++; }
        }
      }
      const cands = [];
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] === -1) cands.push([Math.min(rowU[r], colU[c]), r, c]);
        }
      }
      cands.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]));
      let fixed = false;
      for (const [, r, c] of cands) {
        if (grid[r * W + c] !== -1) continue;
        for (const val of [0, 1]) {
          if (attempts >= budget) return true;
          attempts++;
          const trial = grid.slice();
          trial[r * W + c] = val;
          if (!this.propagate(trial, [r, H + c])) {
            grid[r * W + c] = 1 - val;
            if (!this.propagate(grid, [r, H + c])) return false;
            fixed = true;
            break;
          }
        }
        if (fixed) break;
      }
      if (!fixed) return true;
    }
  }

  // Enumerate every placement of a line consistent with its known cells,
  // up to `cap` placements. Returns null when the count exceeds the cap.
  // Prefix sums make every consistency test O(1): without them a nearly
  // unconstrained long line costs ~100 ms to enumerate, which starves the
  // search budget at every node.
  enumeratePlacements(n, blocks, known, cap) {
    const out = [];
    const cur = new Int8Array(n).fill(0);
    const k = blocks.length;
    const filledPref = new Int32Array(n + 1);
    const emptyPref = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (known[i] === 1 ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (known[i] === 0 ? 1 : 0);
    }
    const rec = (bi, pos) => {
      if (out.length > cap) return;
      if (bi === k) {
        if (filledPref[n] - filledPref[pos] > 0) return;
        out.push(Array.from(cur));
        return;
      }
      const len = blocks[bi];
      let rest = 0;
      for (let j = bi + 1; j < k; j++) rest += blocks[j] + 1;
      const lastStart = n - len - rest;
      for (let s = pos; s <= lastStart; s++) {
        // A known-filled cell in the gap [pos, s) rules out this and every
        // later start; a known-empty cell inside the block rules out this one.
        if (filledPref[s] - filledPref[pos] > 0) break;
        if (emptyPref[s + len] - emptyPref[s] > 0) continue;
        if (s + len < n && known[s + len] === 1) continue;
        for (let t = 0; t < len; t++) cur[s + t] = 1;
        rec(bi + 1, s + len + 1);
        for (let t = 0; t < len; t++) cur[s + t] = 0;
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  // Depth-first search over line placements. `state.nodes` is the shared
  // work budget; on exhaustion returns null and the caller falls back to
  // the best partial grid it already holds. `seeds` are the lines to
  // propagate from (null = every line, only for the root call): after a
  // guess only the lines crossing the changed cells can gain information,
  // so re-solving the whole board at every node would waste the budget.
  dfs(grid, state, seeds) {
    if (!this.propagate(grid, seeds ?? null)) return null;
    if (this.isSolved(grid)) return grid;
    if (--state.nodes < 0) return null;
    const { W, H } = this;
    // Branch on a line with few unknowns: rank lines by unknown count
    // (a cheap scan) and enumerate placements only for the best few, not
    // for every line — enumerating all of them per node is what made the
    // search too slow to finish inside the wall budget.
    const lineU = [];
    for (let id = 0; id < W + H; id++) {
      let u = 0;
      if (id < H) {
        const base = id * W;
        for (let c = 0; c < W; c++) if (grid[base + c] === -1) u++;
      } else {
        const col = id - H;
        for (let r = 0; r < H; r++) if (grid[r * W + col] === -1) u++;
      }
      if (u > 0) lineU.push([u, id]);
    }
    lineU.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    let bestId = -1;
    let bestPlacements = null;
    for (let t = 0; t < Math.min(4, lineU.length); t++) {
      // A line with most cells still unknown has astronomically many
      // placements; enumerating it wastes the node budget, so branch on a
      // single cell instead (the fallback below).
      if (lineU[t][0] > PLACEMENT_BRANCH_MAX_UNKNOWN) break;
      const id = lineU[t][1];
      const isRow = id < H;
      const n = this.readLine(grid, id, this.lineScratch);
      const clues = isRow ? this.rows[id] : this.cols[id - H];
      const placements = this.enumeratePlacements(n, clues, this.lineScratch, PLACEMENT_CAP);
      if (placements === null) continue;
      if (placements.length === 0) return null;
      if (placements.length === 1) continue; // propagation would have used it
      if (bestPlacements === null || placements.length < bestPlacements.length) {
        bestId = id;
        bestPlacements = placements;
        if (placements.length === 2) break;
      }
    }
    if (bestId === -1) {
      // Every shortlisted line has too many placements: branch on a single
      // cell instead — the unknown cell whose row and column together hold
      // the fewest unknowns, so the guess is maximally constrained
      // (deterministic: ties break row-major).
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] === -1) { rowU[r]++; colU[c]++; }
        }
      }
      let br = -1, bc = -1, bestU = Infinity;
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] !== -1) continue;
          const u = rowU[r] + colU[c];
          if (u < bestU) { bestU = u; br = r; bc = c; }
        }
      }
      if (br === -1) return grid;
      for (const val of [1, 0]) {
        const next = grid.slice();
        next[br * W + bc] = val;
        const solved = this.dfs(next, state, [br, H + bc]);
        if (solved) return solved;
        if (state.nodes < 0) return null;
      }
      return null;
    }
    const isRow = bestId < H;
    for (const placement of bestPlacements) {
      const next = grid.slice();
      const seeds = [];
      if (isRow) {
        const base = bestId * W;
        for (let c = 0; c < W; c++) {
          if (next[base + c] === -1 && next[base + c] !== placement[c]) {
            next[base + c] = placement[c];
            seeds.push(H + c);
          }
        }
      } else {
        const col = bestId - H;
        for (let r = 0; r < H; r++) {
          const at = r * W + col;
          if (next[at] === -1 && next[at] !== placement[r]) {
            next[at] = placement[r];
            seeds.push(r);
          }
        }
      }
      const solved = this.dfs(next, state, seeds);
      if (solved) return solved;
      if (state.nodes < 0) return null;
    }
    return null;
  }

  solve(puzzle) {
    const cells = puzzle.W * puzzle.H;
    const grid = new Int8Array(cells).fill(-1);
    // Probing is the most expensive step on the big boards (each attempt
    // propagates on a copy), so cap the attempts: the big puzzles resist
    // probing almost entirely, and the set's 60 s wall is shared by all 10.
    const probeBudget = cells >= 3600 ? 1200 : Math.min(PROBE_BUDGET_PER_CELL * cells, 2500);
    this.probe(grid, probeBudget);
    if (this.isSolved(grid)) return grid;
    const nodes = cells < 1500 ? DFS_NODES_SMALL : cells < 3600 ? DFS_NODES_MEDIUM : DFS_NODES_LARGE;
    const solved = this.dfs(grid.slice(), { nodes });
    return solved ?? grid;
  }
}

// --------------------------------------------------------------------- main --
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const grid = solver.solve(puzzle);
  const lines = [];
  for (let r = 0; r < puzzle.H; r++) {
    let row = '';
    for (let c = 0; c < puzzle.W; c++) {
      const v = grid[r * puzzle.W + c];
      row += v === 1 ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
