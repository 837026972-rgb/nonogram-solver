// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Single file, no dependencies, fully deterministic: no clock, no randomness,
// no environment reads except the documented input/output directory variables.
// Work is budgeted in line solves (plus cheap counting/enumeration units), never
// in wall time, so two executions on the same set write identical bytes.
//
// Method: exact DP line solving to a fixed point, full single-cell probing
// (each unknown cell tried filled and empty, with propagation) down to a
// shallow depth, then depth-first search that branches on whole lines when a
// line has few placements left, and otherwise on the most balanced cell of
// the most constrained line (split closest to half, likelier value first).
// An unsolved puzzle is answered with its propagated partial grid (unknown
// cells written '.'), so every instance is always answered in the stated
// format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// A line with at most this many placements is probed/branched by placement.
const PLACEMENT_CAP = 32;
// Placement counts are capped here (only the minimum matters).
const COUNT_CAP = 1000000;
// Probing is powerful but costs a full pass per node, so it runs only down
// to this depth; deeper nodes rely on propagation plus branching.
const PROBE_DEPTH = 1;
// Recursion depth guard against pathological cell branching.
const MAX_DEPTH = 400;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of p.rows) if (c.length > maxK) maxK = c.length;
    for (const c of p.cols) if (c.length > maxK) maxK = c.length;
    this.maxK = maxK;
    const L = this.maxL;
    const K = this.maxK;
    this.eB = new Int32Array(L + 1); // empty cells before i
    this.fB = new Int32Array(L + 1); // filled cells before i
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.cnt = new Int32Array((K + 1) * (L + 1));
    this.lineBuf = new Int8Array(L);
    this.lineOut = new Int8Array(L);
    this.changed = [];
    this.work = 0;
    this.budget = 0;
    this.aborted = false;
  }

  prefix(line) {
    const L = line.length;
    const eB = this.eB;
    const fB = this.fB;
    eB[0] = 0;
    fB[0] = 0;
    for (let i = 0; i < L; i++) {
      eB[i + 1] = eB[i] + (line[i] === EMPTY ? 1 : 0);
      fB[i + 1] = fB[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  // Forward/backward feasibility DP for one line. Returns false when no
  // placement of the clue fits the line's fixed cells.
  computeFB(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefix(line);
    const eB = this.eB;
    const fB = this.fB;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Scratch is reused across calls. Only two sets of cells are never
    // written by the loops below and must start clean: fwd[j][0] (j>=1) and
    // bwd[j][L] (j<k); every other cell the DP reads is written first.
    for (let j = 1; j <= k; j++) fwd[j * (L + 1)] = 0;
    for (let j = 0; j < k; j++) bwd[j * (L + 2) + L] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = fB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && eB[i] - eB[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fB[L] - fB[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && eB[e] - eB[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // Exact line solve: writes every cell all consistent placements agree on
  // into out; returns false on contradiction.
  solveLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    if (!this.computeFB(line, clue)) return false;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (this.eB[s + len] - this.eB[s] !== 0) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of the clue consistent with the line, capped.
  countLine(line, clue) {
    const L = line.length;
    const k = clue.length;
    this.prefix(line);
    const W1 = L + 1;
    const cnt = this.cnt;
    const eB = this.eB;
    for (let i = 0; i <= L; i++) cnt[i] = this.fB[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      cnt[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && eB[i] - eB[s] === 0) {
          let add = 0;
          if (j === 1) add = cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[prev + s - 1];
          v += add;
          if (v >= COUNT_CAP) v = COUNT_CAP;
        }
        cnt[base + i] = v;
      }
    }
    return cnt[k * W1 + L];
  }

  // Every consistent placement of the clue on the line, as full lines of
  // FILLED/EMPTY. Caller must only use it when the count is small.
  enumLine(line, clue) {
    const L = line.length;
    const k = clue.length;
    if (!this.computeFB(line, clue)) return [];
    const W2 = L + 2;
    const bwd = this.bwd;
    const fB = this.fB;
    const eB = this.eB;
    const out = [];
    const starts = new Int32Array(k);
    const rec = (j, i) => {
      if (out.length > PLACEMENT_CAP) return;
      if (j === k) {
        // i may be L+1 when the last block ends exactly at the line's end.
        if (i >= L || bwd[k * W2 + i] === 1) {
          const pl = new Int8Array(L).fill(EMPTY);
          for (let t = 0; t < k; t++) {
            const s = starts[t];
            for (let c = 0; c < clue[t]; c++) pl[s + c] = FILLED;
          }
          out.push(pl);
        }
        return;
      }
      const len = clue[j];
      for (let s = i; s + len <= L; s++) {
        if (fB[s] - fB[i] > 0) break;
        if (eB[s + len] - eB[s] !== 0) continue;
        const e = s + len;
        let ok;
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!ok) continue;
        starts[j] = s;
        rec(j + 1, e + 1);
        if (out.length > PLACEMENT_CAP) return;
      }
    };
    rec(0, 0);
    return out;
  }

  verify(grid) {
    const { width: W, height: H, rows, cols } = this.p;
    const lineClue = (cells) => {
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
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(lineClue(col), cols[x])) return false;
    }
    return true;
  }

  // Line solving to a fixed point. rD/cD seed the dirty rows/columns
  // (null = all dirty). Changed cell indices are recorded in this.changed.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, rD = null, cD = null) {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = rD ?? new Uint8Array(H).fill(1);
    const colDirty = cD ?? new Uint8Array(W).fill(1);
    this.changed.length = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.lineBuf[x] = grid[y * W + x];
          if (this.lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.aborted = true;
          return 'budget';
        }
        const line = this.lineBuf.subarray(0, W);
        const out = this.lineOut.subarray(0, W);
        if (!this.solveLine(line, rows[y], out)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (out[x] !== line[x]) {
            grid[y * W + x] = out[x];
            this.changed.push(y * W + x);
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.lineBuf[y] = grid[y * W + x];
          if (this.lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.aborted = true;
          return 'budget';
        }
        const line = this.lineBuf.subarray(0, H);
        const out = this.lineOut.subarray(0, H);
        if (!this.solveLine(line, cols[x], out)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (out[y] !== line[y]) {
            grid[y * W + x] = out[y];
            this.changed.push(y * W + x);
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // One trial: set cell to value on a copy and propagate from its row and
  // column only. Returns {grid, status, changed}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = this.p;
    const rD = new Uint8Array(H);
    const cD = new Uint8Array(W);
    rD[(cell / W) | 0] = 1;
    cD[cell % W] = 1;
    const status = this.propagate(g, rD, cD);
    return { grid: g, status, changed: this.changed.slice() };
  }

  // Full probing on a grid at a fixed point: every unknown cell is tried
  // filled and empty; a contradicting value is ruled out (the other trial's
  // propagated grid is kept), cells both trials agree on are set. Passes
  // repeat until one moves nothing. Returns 'solved' | 'stuck' |
  // 'contradiction' | 'budget'.
  probe(grid) {
    const { width: W, height: H } = this.p;
    for (let pass = true; pass; ) {
      pass = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (this.aborted) return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (this.aborted) return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          pass = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          pass = true;
        } else {
          // Both trials stuck: set cells they agree on.
          let moved = false;
          const rD = new Uint8Array(H);
          const cD = new Uint8Array(W);
          for (const i of a.changed) {
            if (grid[i] === UNKNOWN && b.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              rD[(i / W) | 0] = 1;
              cD[i % W] = 1;
              moved = true;
            }
          }
          if (moved) {
            pass = true;
            const st = this.propagate(grid, rD, cD);
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
            if (this.aborted) return 'budget';
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // The unknown cell of the most constrained line whose filled/empty
  // placement split is most balanced (max-entropy branch), with the more
  // likely value first. pick is pickLine's result for the grid.
  balancedCell(grid, pick) {
    const clue = pick.isRow ? this.p.rows[pick.idx] : this.p.cols[pick.idx];
    const line = this.lineCells(grid, pick);
    const total = pick.count;
    let bestCell = -1;
    let bestDiff = Infinity;
    let bestFillFirst = true;
    const line2 = line.slice();
    for (let i = 0; i < line.length; i++) {
      if (line[i] !== UNKNOWN) continue;
      line2.set(line);
      line2[i] = FILLED;
      const cf = this.countLine(line2, clue);
      if (++this.work > this.budget) {
        this.aborted = true;
        return null;
      }
      const diff = Math.abs(cf - total / 2);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestCell = pick.isRow ? pick.idx * this.W + i : i * this.W + pick.idx;
        bestFillFirst = cf * 2 >= total;
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, fillFirst: bestFillFirst };
  }

  // The line with the fewest consistent placements (>1) among lines that
  // still have unknown cells. Returns null when nothing is unknown.
  pickLine(grid) {
    const { width: W, height: H, rows, cols } = this.p;
    let best = null;
    const consider = (isRow, idx, line, clue) => {
      let unk = 0;
      for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
      if (unk === 0) return;
      const c = this.countLine(line, clue);
      if (++this.work > this.budget) {
        this.aborted = true;
        return;
      }
      if (c <= 1) return;
      if (!best || c < best.count || (c === best.count && unk < best.unk)) {
        best = { isRow, idx, count: c, unk };
      }
    };
    for (let y = 0; y < H && !this.aborted; y++) {
      for (let x = 0; x < W; x++) this.lineBuf[x] = grid[y * W + x];
      consider(true, y, this.lineBuf.subarray(0, W), rows[y]);
    }
    for (let x = 0; x < W && !this.aborted; x++) {
      for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + x];
      consider(false, x, this.lineBuf.subarray(0, H), cols[x]);
    }
    return best;
  }

  applyPlacement(grid, pick, pl) {
    const { width: W } = this.p;
    if (pick.isRow) {
      const base = pick.idx * W;
      for (let x = 0; x < W; x++) grid[base + x] = pl[x];
    } else {
      const x = pick.idx;
      for (let y = 0; y < this.H; y++) grid[y * W + x] = pl[y];
    }
  }

  lineCells(grid, pick) {
    const { width: W, height: H } = this.p;
    const line = new Int8Array(pick.isRow ? W : H);
    if (pick.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[pick.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.idx];
    }
    return line;
  }

  dfs(grid, depth) {
    if (this.aborted || depth > MAX_DEPTH) return null;
    let st = this.propagate(grid);
    if (st === 'solved') return grid;
    if (st !== 'stuck') return null;
    if (depth <= PROBE_DEPTH) {
      st = this.probe(grid);
      if (st === 'solved') return grid;
      if (st !== 'stuck') return null;
    }
    // A line with few placements left is branched by placement; otherwise
    // branch on the most balanced cell of the most constrained line.
    const pick = this.pickLine(grid);
    if (!pick || this.aborted) return null;
    const clue = pick.isRow ? this.p.rows[pick.idx] : this.p.cols[pick.idx];
    if (pick.count <= PLACEMENT_CAP) {
      const line = this.lineCells(grid, pick);
      const placements = this.enumLine(line, clue);
      this.work += placements.length;
      if (placements.length === 0) return null;
      if (placements.length === 1) {
        this.applyPlacement(grid, pick, placements[0]);
        return this.dfs(grid, depth);
      }
      const { width: W, height: H } = this.p;
      const survivors = [];
      for (const pl of placements) {
        if (this.aborted) return null;
        const g2 = grid.slice();
        this.applyPlacement(g2, pick, pl);
        const rD = new Uint8Array(H);
        const cD = new Uint8Array(W);
        if (pick.isRow) rD[pick.idx] = 1;
        else cD[pick.idx] = 1;
        const r = this.propagate(g2, rD, cD);
        if (r === 'solved') return g2;
        if (r === 'stuck') survivors.push(g2);
        if (this.aborted) return null;
      }
      if (survivors.length === 0) return null;
      if (survivors.length === 1) {
        grid.set(survivors[0]);
        return this.dfs(grid, depth);
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0][i];
        if (v === UNKNOWN) continue;
        let all = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][i] !== v) {
            all = false;
            break;
          }
        }
        if (all) {
          grid[i] = v;
          changed = true;
        }
      }
      if (changed) {
        const r = this.propagate(grid);
        if (r === 'solved') return grid;
        if (r !== 'stuck') return null;
        return this.dfs(grid, depth);
      }
      for (const g2 of survivors) {
        const res = this.dfs(g2, depth + 1);
        if (res) return res;
        if (this.aborted) return null;
      }
      return null;
    }
    const bc = this.balancedCell(grid, pick);
    if (!bc) return null;
    const order = bc.fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g2 = grid.slice();
      g2[bc.cell] = v;
      const res = this.dfs(g2, depth + 1);
      if (res) return res;
      if (this.aborted) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const sol = this.dfs(grid, 0);
    return { grid: sol ?? grid, solved: sol !== null, work: this.work, aborted: this.aborted };
  }
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Total work budget for the whole set (line solves + counting units).
// Calibrated on the practice set; see the run log next to this file.
const TOTAL_BUDGET = 1300000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const items = ids.map((id) => ({
  id,
  p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first so leftover budget rolls forward to the big puzzles.
items.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);
let remainingBudget = TOTAL_BUDGET;
let remainingCells = items.reduce((s, it) => s + it.p.width * it.p.height, 0);
for (const { id, p } of items) {
  const cells = p.width * p.height;
  const budget = Math.max(
    20000,
    Math.floor((remainingBudget * cells) / remainingCells),
  );
  const solver = new Solver(p);
  solver.budget = budget;
  const { grid, solved, work } = solver.solve();
  remainingBudget -= work;
  if (remainingBudget < 0) remainingBudget = 0;
  remainingCells -= cells;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  console.error(`${id} ${p.width}x${p.height} solved=${solved} work=${work} budget=${budget}`);
}
