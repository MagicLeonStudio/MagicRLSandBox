import { useCallback, useEffect, useRef, useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, ReferenceLine } from "recharts";
import { Play, Pause, StepForward, RotateCcw, FlaskConical } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { makeRng } from "@/dp/MCTD";
import {
  MAZE_SIZE, MAZE_START, MAZE_GOAL, BLOCK_CELLS,
  MazeEnv, DynaQAgent, baseMaze,
  planningSweep, blockingExperiment,
} from "@/dp/DynaQ";
import TeX from "@/components/TeX";

const ARROWS = ["▲", "▼", "◀", "▶"];
const MA = 10;

type Tab = "live" | "sweep" | "blocking";

function MazeMap({ agent, blocked, highlightAgent, agentPos }: {
  agent: DynaQAgent | null;
  blocked: boolean;
  highlightAgent?: boolean;
  agentPos?: number;
}) {
  const walls = new Set<number>(blocked ? BLOCK_CELLS : []);
  return (
    <div className="grid gap-0.5 select-none" style={{ gridTemplateColumns: `repeat(${MAZE_SIZE}, minmax(0,1fr))` }}>
      {Array.from({ length: MAZE_SIZE * MAZE_SIZE }, (_, s) => {
        const isWall = walls.has(s);
        const known = agent ? [0, 1, 2, 3].filter(a => agent.model.sample(s * 4 + a) !== null).length : 0;
        const pi = agent && !isWall && s !== MAZE_GOAL ? agent.greedy(s) : -1;
        return (
          <div
            key={s}
            className="aspect-square rounded-[2px] flex items-center justify-center text-[10px] sm:text-xs"
            style={{
              backgroundColor: isWall ? "#E0304A"
                : highlightAgent && agentPos === s ? "#F0B822"
                : `rgba(139,92,246,${0.06 + known * 0.09})`,
              border: "1px solid rgba(139,92,246,0.18)",
              color: "#F1EEFB",
            }}
          >
            {s === MAZE_GOAL ? <span style={{ color: "#F0B822" }}>★</span>
              : s === MAZE_START ? <span style={{ color: "#F0B822" }}>S</span>
              : isWall ? null
              : highlightAgent && agentPos === s ? "●"
              : pi >= 0 && known > 0 ? ARROWS[pi] : null}
          </div>
        );
      })}
    </div>
  );
}

interface LiveView {
  ep: number;
  pos: number;
  hist: { ep: number; steps: number | null; acc: number }[];
  acc: number;
  knownCount: number;
}

export default function DynaQDemo() {
  const [tab, setTab] = useState<Tab>("live");

  // ---------- Tab 1: live training ----------
  const [planning, setPlanning] = useState(20);
  const [speed, setSpeed] = useState(80);
  const [playing, setPlaying] = useState(false);
  const [view, setView] = useState<LiveView>({ ep: 0, pos: MAZE_START, hist: [], acc: 0, knownCount: 0 });
  const envRef = useRef<MazeEnv | null>(null);
  const agentRef = useRef<DynaQAgent | null>(null);
  const rngRef = useRef<() => number>(() => 0);
  const stepsRef = useRef<number[]>([]);

  const resetLive = useCallback((k: number) => {
    setPlaying(false);
    const spec = baseMaze();
    envRef.current = new MazeEnv(spec);
    agentRef.current = new DynaQAgent(spec.size * spec.size, 0.5, 0.95, k, spec.goal);
    rngRef.current = makeRng(42);
    stepsRef.current = [];
    setView({ ep: 0, pos: MAZE_START, hist: [], acc: 0, knownCount: 0 });
  }, []);

  useEffect(() => { resetLive(planning); }, []);

  const runLiveEpisode = useCallback(() => {
    const env = envRef.current, agent = agentRef.current;
    if (!env || !agent) return;
    // run one episode, tracking final position for display
    let s = env.start;
    let steps = 0;
    while (steps < 300) {
      const a = agent.act(s, 0.1, rngRef.current);
      const { ns, r, done } = env.next(s, a);
      agent.learnStep(s, a, r, ns, done, rngRef.current);
      steps++;
      s = ns;
      if (done) break;
    }
    stepsRef.current.push(steps);
    const arr = stepsRef.current;
    const ma = arr.length >= MA / 2
      ? arr.slice(Math.max(0, arr.length - MA)).reduce((x, y) => x + y, 0) / Math.min(MA, arr.length)
      : null;
    setView(prev => ({
      ep: prev.ep + 1,
      pos: s,
      hist: [...prev.hist.slice(-400), { ep: prev.ep + 1, steps: ma, acc: agent.model.accuracy(env) }],
      acc: agent.model.accuracy(env),
      knownCount: agent.model.known.length,
    }));
  }, []);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(runLiveEpisode, speed);
    return () => clearInterval(id);
  }, [playing, speed, runLiveEpisode]);

  // ---------- Tab 2: planning sweep ----------
  const [sweepData, setSweepData] = useState<{ ep: number; [k: string]: number | null }[] | null>(null);
  const [sweepStats, setSweepStats] = useState<{ k: number; conv: number; last: number }[] | null>(null);
  const [sweepRunning, setSweepRunning] = useState(false);

  const runSweep = useCallback(() => {
    setSweepRunning(true);
    setTimeout(() => {
      const spec = baseMaze();
      const ks = [0, 5, 50];
      const result = planningSweep(spec, ks, 60, 42);
      const rows: { ep: number; [k: string]: number | null }[] = [];
      for (let ep = 1; ep <= 60; ep++) {
        const row: { ep: number; [k: string]: number | null } = { ep };
        for (const k of ks) {
          const curve = result.get(k) as { ep: number; steps: number }[];
          const i = ep - 1;
          row[`k${k}`] = i >= MA / 2
            ? curve.slice(Math.max(0, i - MA + 1), i + 1).reduce((x, p) => x + p.steps, 0) / (i - Math.max(0, i - MA + 1) + 1)
            : null;
        }
        rows.push(row);
      }
      const stats = ks.map(k => {
        const curve = result.get(k) as { ep: number; steps: number }[];
        let conv = -1;
        for (let i = 0; i < curve.length; i++) {
          if (i < MA - 1) continue;
          const ma = curve.slice(i - MA + 1, i + 1).reduce((x, p) => x + p.steps, 0) / MA;
          if (ma <= 12) { conv = i + 1; break; }
        }
        const last = curve.slice(-20).reduce((x, p) => x + p.steps, 0) / 20;
        return { k, conv, last };
      });
      setSweepData(rows);
      setSweepStats(stats);
      setSweepRunning(false);
    }, 30);
  }, []);

  // ---------- Tab 3: blocking maze ----------
  const [blockData, setBlockData] = useState<{ ep: number; [k: string]: number | null }[] | null>(null);
  const [blockStats, setBlockStats] = useState<{ k: number; recovery: number; before: number; after: number }[] | null>(null);
  const [blockRunning, setBlockRunning] = useState(false);

  const runBlocking = useCallback(() => {
    setBlockRunning(true);
    setTimeout(() => {
      const spec = baseMaze();
      const ks = [0, 5, 50];
      const results = ks.map(k => ({ k, r: blockingExperiment(spec, BLOCK_CELLS, 40, 110, k, 7) }));
      const rows: { ep: number; [k: string]: number | null }[] = [];
      for (let ep = 1; ep <= 110; ep++) {
        const row: { ep: number; [k: string]: number | null } = { ep };
        for (const { k, r } of results) {
          const i = ep - 1;
          row[`k${k}`] = i >= 4
            ? r.curve.slice(i - 4, i + 1).reduce((x, p) => x + p.steps, 0) / 5
            : null;
        }
        rows.push(row);
      }
      // 5-seed mean recovery for the summary card
      const stats = ks.map(k => {
        let recSum = 0;
        for (const seed of [1, 2, 3, 4, 5]) {
          const r = blockingExperiment(spec, BLOCK_CELLS, 40, 110, k, seed);
          recSum += r.recoveryEp;
        }
        const r7 = results.find(x => x.k === k);
        return { k, recovery: recSum / 5, before: r7 ? r7.r.before : 0, after: r7 ? r7.r.after : 0 };
      });
      setBlockData(rows);
      setBlockStats(stats);
      setBlockRunning(false);
    }, 30);
  }, []);

  const tabBtn = (id: Tab, label: string) => (
    <button
      key={id}
      onClick={() => setTab(id)}
      className={`px-3 py-1.5 rounded-md text-xs transition-colors ${tab === id ? "bg-[#8B5CF6] text-white" : "bg-[#12121A] text-[#A79FC7] hover:bg-[#1C1832]"}`}
    >
      {label}
    </button>
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {tabBtn("live", "① 模型学习现场")}
        {tabBtn("sweep", "② 规划步数扫描")}
        {tabBtn("blocking", "③ 封堵迷宫")}
      </div>

      {tab === "live" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <Button size="sm" variant="outline" onClick={() => setPlaying(p => !p)}>
              {playing ? <Pause className="w-3.5 h-3.5 mr-1" /> : <Play className="w-3.5 h-3.5 mr-1" />}
              {playing ? "暂停" : "开始训练"}
            </Button>
            <Button size="sm" variant="outline" onClick={runLiveEpisode} disabled={playing}>
              <StepForward className="w-3.5 h-3.5 mr-1" /> 单局
            </Button>
            <Button size="sm" variant="outline" onClick={() => resetLive(planning)}>
              <RotateCcw className="w-3.5 h-3.5 mr-1" /> 重置
            </Button>
            <div className="flex items-center gap-2 text-xs text-[#A79FC7]">
              规划步数 k = {planning}
              <Slider value={[planning]} onValueChange={v => { setPlanning(v[0]); resetLive(v[0]); }} min={0} max={50} step={5} className="w-28" />
            </div>
            <div className="flex items-center gap-2 text-xs text-[#A79FC7]">
              速度
              <Slider value={[speed]} onValueChange={v => setSpeed(v[0])} min={20} max={300} step={20} className="w-20" />
            </div>
          </div>
          <div className="grid md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <MazeMap agent={agentRef.current} blocked={false} highlightAgent agentPos={view.pos} />
              <p className="text-[11px] text-[#6B6390]">
                紫色深浅 = 该格已学到的模型条目数（0~4 个动作）；箭头 = 当前贪心策略；金点 = 智能体位置。
                第 {view.ep} 局 · 模型准确率 {(view.acc * 100).toFixed(0)}% · 已知转移 {view.knownCount}/{(MAZE_SIZE * MAZE_SIZE - 1) * 4}
              </p>
            </div>
            <div className="h-56">
              <ResponsiveContainer>
                <LineChart data={view.hist} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
                  <CartesianGrid stroke="rgba(139,92,246,0.12)" />
                  <XAxis dataKey="ep" tick={{ fontSize: 10, fill: "#6B6390" }} />
                  <YAxis yAxisId="l" tick={{ fontSize: 10, fill: "#6B6390" }} />
                  <YAxis yAxisId="r" orientation="right" domain={[0, 1]} tick={{ fontSize: 10, fill: "#6B6390" }} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip contentStyle={{ background: "#12121A", border: "1px solid #2A2445", fontSize: 11 }} />
                  <Line yAxisId="l" type="monotone" dataKey="steps" name="每局步数(MA10)" stroke="#F0B822" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                  <Line yAxisId="r" type="monotone" dataKey="acc" name="模型准确率" stroke="#8B5CF6" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="text-xs text-[#A79FC7] bg-[#12121A] rounded-md p-3 border border-[#2A2445]">
            每个真实步做三件事：更新 Q 值 → 把 <TeX math="(s,a,r,s')" /> 写入模型 → 从模型随机抽 k 条「想象经验」再做 k 次 Q 备份。
            模型准确率衡量已学转移与真实环境的一致比例；它涨满之前，想象里就有错误。
          </div>
        </div>
      )}

      {tab === "sweep" && (
        <div className="space-y-4">
          <div className="flex items-center gap-3">
            <Button size="sm" variant="outline" onClick={runSweep} disabled={sweepRunning}>
              <FlaskConical className="w-3.5 h-3.5 mr-1" /> {sweepRunning ? "运行中…" : "运行扫描（k = 0 / 5 / 50，各 60 局）"}
            </Button>
            <span className="text-[11px] text-[#6B6390]">同一种子 42 · ε=0.1 · α=0.5 · γ=0.95 · 每局上限 300 步</span>
          </div>
          {sweepData && (
            <>
              <div className="h-64">
                <ResponsiveContainer>
                  <LineChart data={sweepData} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
                    <CartesianGrid stroke="rgba(139,92,246,0.12)" />
                    <XAxis dataKey="ep" tick={{ fontSize: 10, fill: "#6B6390" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#6B6390" }} />
                    <Tooltip contentStyle={{ background: "#12121A", border: "1px solid #2A2445", fontSize: 11 }} />
                    <Line type="monotone" dataKey="k0" name="k=0（纯 Q-learning）" stroke="#E0304A" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="k5" name="k=5" stroke="#8B5CF6" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="k50" name="k=50" stroke="#F0B822" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                {sweepStats?.map(s => (
                  <div key={s.k} className="bg-[#12121A] border border-[#2A2445] rounded-md p-2">
                    <div className="text-sm font-semibold" style={{ color: s.k === 0 ? "#E0304A" : s.k === 5 ? "#8B5CF6" : "#F0B822" }}>k = {s.k}</div>
                    <div className="text-[11px] text-[#A79FC7]">收敛（MA10≤12 步）：第 {s.conv} 局</div>
                    <div className="text-[11px] text-[#6B6390]">末 20 局平均 {s.last.toFixed(1)} 步</div>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-[#6B6390]">最优路径 10 步。k=0 时智能体只能靠真实经验逐格传播价值；k 越大，每个真实步引发的「脑内复盘」越多，价值反向传播得越快。</p>
            </>
          )}
        </div>
      )}

      {tab === "blocking" && (
        <div className="space-y-4">
          <div className="grid md:grid-cols-2 gap-4 items-start">
            <div className="space-y-2">
              <MazeMap agent={null} blocked />
              <p className="text-[11px] text-[#6B6390]">
                第 40 局后，红色一排在走廊正中落下：原来 10 步的最短路被封死，唯一通路变为绕最左列（15 步）。
              </p>
            </div>
            <div className="flex items-center gap-3">
              <Button size="sm" variant="outline" onClick={runBlocking} disabled={blockRunning}>
                <FlaskConical className="w-3.5 h-3.5 mr-1" /> {blockRunning ? "运行中…" : "运行封堵实验（110 局）"}
              </Button>
              <span className="text-[11px] text-[#6B6390]">第 40 局末落闸 · 曲线为 5 局滑动平均</span>
            </div>
          </div>
          {blockData && (
            <>
              <div className="h-64">
                <ResponsiveContainer>
                  <LineChart data={blockData} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
                    <CartesianGrid stroke="rgba(139,92,246,0.12)" />
                    <XAxis dataKey="ep" tick={{ fontSize: 10, fill: "#6B6390" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#6B6390" }} />
                    <Tooltip contentStyle={{ background: "#12121A", border: "1px solid #2A2445", fontSize: 11 }} />
                    <ReferenceLine x={41} stroke="#E0304A" strokeDasharray="4 3" label={{ value: "落闸", fill: "#E0304A", fontSize: 10 }} />
                    <Line type="monotone" dataKey="k0" name="k=0（纯 Q-learning）" stroke="#E0304A" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="k5" name="k=5" stroke="#8B5CF6" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="k50" name="k=50" stroke="#F0B822" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                {blockStats?.map(s => (
                  <div key={s.k} className="bg-[#12121A] border border-[#2A2445] rounded-md p-2">
                    <div className="text-sm font-semibold" style={{ color: s.k === 0 ? "#E0304A" : s.k === 5 ? "#8B5CF6" : "#F0B822" }}>k = {s.k}</div>
                    <div className="text-[11px] text-[#A79FC7]">恢复：{s.recovery.toFixed(1)} 局（5 种子均值）</div>
                    <div className="text-[11px] text-[#6B6390]">落闸前 {s.before.toFixed(1)} 步 → 稳定后 {s.after.toFixed(1)} 步</div>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-[#6B6390]">
                模型派在撞墙的同一局就把「此路不通」写进模型，随后的想象复盘立刻把绕路价值传播到起点；无模型派只能等真实脚步再次丈量迷宫。
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}
