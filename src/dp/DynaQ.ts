/**
 * DynaQ —— Model-based RL: Dyna-Q (Sutton 1990) on a deterministic grid maze.
 * Actions 0=up 1=down 2=left 3=right. Deterministic transitions; bumping into
 * a wall or the boundary keeps the agent in place. Reward: +1 at goal,
 * stepPenalty otherwise. The world model is *learned* from real experience
 * (deterministic: store observed next state and mean reward).
 */

export interface MazeSpec {
  size: number;
  start: number;
  goal: number;
  walls: number[];
  stepPenalty: number;
}

export const MAZE_SIZE = 6;
export const MAZE_START = 0;
export const MAZE_GOAL = MAZE_SIZE * MAZE_SIZE - 1; // 35
/** Corridor cells blocked in the blocking experiment: row 2, columns 1..5 */
export const BLOCK_CELLS = [13, 14, 15, 16, 17];

export function baseMaze(): MazeSpec {
  return { size: MAZE_SIZE, start: MAZE_START, goal: MAZE_GOAL, walls: [], stepPenalty: -0.01 };
}

export class MazeEnv {
  size: number;
  start: number;
  goal: number;
  walls: Set<number>;
  stepPenalty: number;

  constructor(spec: MazeSpec) {
    this.size = spec.size;
    this.start = spec.start;
    this.goal = spec.goal;
    this.walls = new Set(spec.walls);
    this.stepPenalty = spec.stepPenalty;
  }

  addWalls(cells: number[]): void {
    for (const c of cells) this.walls.add(c);
  }

  next(s: number, a: number): { ns: number; r: number; done: boolean } {
    const row = Math.floor(s / this.size);
    const col = s % this.size;
    let r = row, c = col;
    if (a === 0) r = Math.max(0, row - 1);
    else if (a === 1) r = Math.min(this.size - 1, row + 1);
    else if (a === 2) c = Math.max(0, col - 1);
    else c = Math.min(this.size - 1, col + 1);
    let ns = r * this.size + c;
    if (this.walls.has(ns)) ns = s; // bump: stay
    if (ns === this.goal) return { ns, r: 1, done: true };
    return { ns, r: this.stepPenalty, done: false };
  }

  /** Length of the true shortest path (BFS), for reference metrics. */
  shortestPath(): number {
    const dist = new Array(this.size * this.size).fill(-1);
    dist[this.start] = 0;
    const queue = [this.start];
    while (queue.length > 0) {
      const s = queue.shift() as number;
      if (s === this.goal) return dist[s];
      for (let a = 0; a < 4; a++) {
        const { ns } = this.next(s, a);
        if (dist[ns] < 0) { dist[ns] = dist[s] + 1; queue.push(ns); }
      }
    }
    return -1;
  }
}

/** Learned deterministic world model: (s,a) -> (ns, mean r). */
export class TabularModel {
  private ns: Map<number, number> = new Map();       // key s*4+a -> next state
  private rSum: Map<number, number> = new Map();
  private rCnt: Map<number, number> = new Map();
  /** visited (s,a) keys for uniform-random planning */
  known: number[] = [];
  private knownSet: Set<number> = new Set();

  update(s: number, a: number, ns2: number, r: number): void {
    const k = s * 4 + a;
    this.ns.set(k, ns2);
    this.rSum.set(k, (this.rSum.get(k) ?? 0) + r);
    this.rCnt.set(k, (this.rCnt.get(k) ?? 0) + 1);
    if (!this.knownSet.has(k)) { this.knownSet.add(k); this.known.push(k); }
  }

  sample(k: number): { s: number; a: number; ns: number; r: number } | null {
    const ns = this.ns.get(k);
    if (ns === undefined) return null;
    return { s: Math.floor(k / 4), a: k % 4, ns, r: (this.rSum.get(k) as number) / (this.rCnt.get(k) as number) };
  }

  /** Fraction of known (s,a) whose learned (ns,r) matches the env (r within tol). */
  accuracy(env: MazeEnv, tol = 1e-9): number {
    if (this.known.length === 0) return 0;
    let ok = 0;
    for (const k of this.known) {
      const m = this.sample(k);
      if (!m) continue;
      const truth = env.next(m.s, m.a);
      if (truth.ns === m.ns && Math.abs(truth.r - m.r) < tol) ok++;
    }
    return ok / this.known.length;
  }
}

/** Tabular Q-learning agent with optional Dyna planning (k simulated backups per real step). */
export class DynaQAgent {
  q: number[];
  model = new TabularModel();
  alpha: number;
  gamma: number;
  planning: number; // k
  stateCount: number;
  goal: number;

  constructor(stateCount: number, alpha: number, gamma: number, planning: number, goal: number) {
    this.stateCount = stateCount;
    this.q = new Array(stateCount * 4).fill(0);
    this.alpha = alpha;
    this.gamma = gamma;
    this.planning = planning;
    this.goal = goal;
  }

  greedy(s: number): number {
    let best = 0;
    for (let a = 1; a < 4; a++) if (this.q[s * 4 + a] > this.q[s * 4 + best]) best = a;
    return best;
  }

  act(s: number, eps: number, rng: () => number): number {
    if (rng() < eps) return Math.floor(rng() * 4);
    return this.greedy(s);
  }

  private backup(s: number, a: number, r: number, ns: number, done: boolean): void {
    const target = r + (done ? 0 : this.gamma * Math.max(this.q[ns * 4], this.q[ns * 4 + 1], this.q[ns * 4 + 2], this.q[ns * 4 + 3]));
    const i = s * 4 + a;
    this.q[i] += this.alpha * (target - this.q[i]);
  }

  /** One real step + model update + k planning backups. Returns total steps used. */
  learnStep(s: number, a: number, r: number, ns: number, done: boolean, rng: () => number): void {
    this.backup(s, a, r, ns, done);
    this.model.update(s, a, ns, r);
    for (let p = 0; p < this.planning && this.model.known.length > 0; p++) {
      const k = this.model.known[Math.floor(rng() * this.model.known.length)];
      const m = this.model.sample(k);
      if (m) this.backup(m.s, m.a, m.r, m.ns, m.ns === this.goal);
    }
  }
}

export interface EpisodeResult {
  steps: number;
  reward: number;
  modelAcc: number;
}

export function runEpisode(env: MazeEnv, agent: DynaQAgent, eps: number, rng: () => number, maxSteps = 300): EpisodeResult {
  let s = env.start;
  let total = 0;
  let steps = 0;
  while (steps < maxSteps) {
    const a = agent.act(s, eps, rng);
    const { ns, r, done } = env.next(s, a);
    agent.learnStep(s, a, r, ns, done, rng);
    total += r;
    steps++;
    s = ns;
    if (done) break;
  }
  return { steps, reward: total, modelAcc: agent.model.accuracy(env) };
}

export interface CurvePoint {
  ep: number;
  steps: number;
  acc: number;
}

/** Planning sweep: run `episodes` episodes for each planning factor, seeded. */
export function planningSweep(spec: MazeSpec, ks: number[], episodes: number, seed: number): Map<number, CurvePoint[]> {
  const out = new Map<number, CurvePoint[]>();
  for (const k of ks) {
    let rngState = seed >>> 0;
    const rng = () => {
      rngState |= 0; rngState = (rngState + 0x6d2b79f5) | 0;
      let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const env = new MazeEnv(spec);
    const agent = new DynaQAgent(spec.size * spec.size, 0.5, 0.95, k, spec.goal);
    const curve: CurvePoint[] = [];
    for (let ep = 1; ep <= episodes; ep++) {
      const res = runEpisode(env, agent, 0.1, rng);
      curve.push({ ep, steps: res.steps, acc: res.modelAcc });
    }
    out.set(k, curve);
  }
  return out;
}

export interface BlockingResult {
  before: number;      // mean steps over last `window` episodes before blocking
  after: number;       // mean steps over last `window` episodes after recovery phase
  recoveryEp: number;  // episodes after blocking until moving-avg(5) steps <= 1.3x optimal
  curve: CurvePoint[];
}

/** Blocking maze (Sutton & Barto Dyna example): block the corridor at episode `blockAt`. */
export function blockingExperiment(spec: MazeSpec, blockCells: number[], blockAt: number, episodes: number, planning: number, seed: number, window = 10): BlockingResult {
  let rngState = seed >>> 0;
  const rng = () => {
    rngState |= 0; rngState = (rngState + 0x6d2b79f5) | 0;
    let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const env = new MazeEnv(spec);
  const agent = new DynaQAgent(spec.size * spec.size, 0.5, 0.95, planning, spec.goal);
  const curve: CurvePoint[] = [];
  for (let ep = 1; ep <= episodes; ep++) {
    if (ep === blockAt + 1) env.addWalls(blockCells);
    const res = runEpisode(env, agent, 0.1, rng);
    curve.push({ ep, steps: res.steps, acc: res.modelAcc });
  }
  // metrics
  const mean = (arr: number[]) => arr.reduce((x, y) => x + y, 0) / arr.length;
  const before = mean(curve.slice(Math.max(0, blockAt - window), blockAt).map(p => p.steps));
  const after = mean(curve.slice(-window).map(p => p.steps));
  // optimal after blocking (BFS on the blocked env)
  const optEnv = new MazeEnv(spec);
  optEnv.addWalls(blockCells);
  const optAfter = optEnv.shortestPath();
  let recoveryEp = -1;
  for (let ep = blockAt + 1; ep <= episodes; ep++) {
    if (ep < 5) continue;
    const ma = mean(curve.slice(ep - 5, ep).map(p => p.steps));
    if (ma <= 1.3 * Math.max(optAfter, 1)) { recoveryEp = ep - blockAt; break; }
  }
  return { before, after, recoveryEp, curve };
}
