/** 教程数据 —— 与知乎专栏「强化学习简史」逐篇对应 */
export interface TutorialSection {
  heading: string;
  body: string;
  formula?: string;       // KaTeX 渲染
  demo?: "dp" | "mdp" | "mctd" | "cliff" | "pg" | "ppo" | "dqn" | "alphazero" | "dyna";    // 嵌入的交互演示组件
}

export interface Tutorial {
  id: string;
  no: number;             // 专栏篇号
  title: string;
  subtitle: string;
  act: string;            // 所属幕
  zhihuUrl?: string;
  ready: boolean;         // 专栏正文是否已发布
  sections: TutorialSection[];
}

export const tutorials: Tutorial[] = [
  {
    id: "mdp",
    no: 2,
    title: "马尔可夫决策过程：RL 世界的元素周期表",
    subtitle: "状态、动作、奖励、折扣与策略——五元组描述一切序贯决策",
    act: "第一幕 · 地基",
    ready: false,
    sections: [
      {
        heading: "五元组 ⟨S, A, P, R, γ⟩",
        body: "马尔可夫决策过程（MDP）是强化学习的问题语言。智能体在状态 s ∈ S 下依据策略 π 选择动作 a ∈ A，环境按转移核 P(s′|s,a) 给出下一状态与奖励 r ∼ R(s,a)。折扣因子 γ ∈ [0,1) 决定未来奖励的现值。马尔可夫性意味着下一状态只依赖当前状态与动作，与历史无关。",
        formula: "M=\\langle\\mathcal{S},\\mathcal{A},P,R,\\gamma\\rangle",
        demo: "mdp",
      },
      {
        heading: "回报与目标",
        body: "智能体追求的不是即时奖励，而是折扣回报 G_t——从 t 时刻起所有未来奖励的折扣和。强化学习的目标形式化为寻找使期望回报最大化的策略。",
        formula: "G_t=\\sum_{k=0}^{\\infty}\\gamma^k R_{t+k+1},\\qquad \\pi^*=\\arg\\max_{\\pi}\\ \\mathbb{E}_{\\pi}[G_t]",
      },
      {
        heading: "GridWorld：最小的 MDP 试验场",
        body: "下面是一个 5×5 GridWorld：左上角为起点 S，右下角 ★ 为目标（奖励 +10），每走一步付出 −0.01 的小惩罚，撞墙则原地不动。它小到你口算就能验证，却包含 MDP 的全部要素。本沙盒中的动态规划与 TD 算法都会在这座小世界里演示。",
      },
    ],
  },
  {
    id: "bellman-dp",
    no: 3,
    title: "Bellman 方程与动态规划：一切的源头，一切的诅咒",
    subtitle: "最优性原理、价值迭代与策略迭代——以及维度灾难",
    act: "第一幕 · 地基",
    ready: false,
    sections: [
      {
        heading: "Bellman 最优方程",
        body: "Bellman 最优性方程指出：最优价值函数是其自身经 max-算子变换的不动点。这个自指结构是 70 年来几乎所有 RL 算法的代数原点——价值迭代直接把它变成迭代格式，Q-learning 采样近似它，深度 RL 用神经网络参数化它。",
        formula: "V^*(s)=\\max_a\\sum_{s'}P(s'|s,a)\\Big[R(s,a,s')+\\gamma V^*(s')\\Big]",
      },
      {
        heading: "价值迭代（VI）",
        body: "反复应用 Bellman 最优算子 T：每轮对所有状态做同步扫描更新。由于 T 是 γ-压缩映射（Banach 不动点定理保证），迭代必然收敛到唯一不动点 V*。残差 Δ_k = max_s|V_{k+1}(s)−V_k(s)| 以 γ 的速率指数衰减——拖动下方 γ 滑杆，观察收敛速度如何随折扣因子变化。",
        formula: "V_{k+1}(s)\\leftarrow\\max_a\\sum_{s'}P(s'|s,a)\\big[R(s,a,s')+\\gamma V_k(s')\\big]",
        demo: "dp",
      },
      {
        heading: "策略迭代（PI）",
        body: "策略迭代交替执行两步：策略评估（把当前策略的价值 V^π 解出来）与策略改进（对 V^π 贪心化）。有限 MDP 上它有限步内必然收敛到最优策略。切换上方 Tab 对比两种算法在同一张地图上的收敛过程——VI 是'每轮小步靠近'，PI 是'评估到底再大幅改进'。",
        formula: "V^{\\pi}(s)=\\sum_{s'}P\\big(s'|s,\\pi(s)\\big)\\big[R+\\gamma V^{\\pi}(s')\\big],\\qquad \\pi'(s)=\\arg\\max_a Q^{\\pi}(s,a)",
      },
      {
        heading: "维度灾难：历史的反击",
        body: "DP 要求已知模型 P、R 且状态有限。状态数随变量数指数爆炸（Bellman 称之为 curse of dimensionality），这正是后文采样方法（MC/TD）、函数逼近与深度学习登场的历史动力。",
      },
    ],
  },
  {
    id: "mc-td",
    no: 4,
    title: "MC 与 TD：不依赖模型的两种人生",
    subtitle: "蒙特卡洛等结局，时序差分走一步看一步",
    act: "第二幕 · 经典三支柱",
    ready: false,
    sections: [
      {
        heading: "扔掉模型：从经验中估计价值",
        body: "动态规划要求已知环境模型 P 与 R——现实中这几乎是奢望。本篇固定一个策略，仅凭采样轨迹估计它的价值函数：蒙特卡洛（MC）等到 episode 结束用实际回报 G 更新（无偏但高方差）；时序差分（TD）每走一步就用 bootstrap 目标立即更新（低方差但有偏）。下方演示让同一条轨迹同时喂给 MC、TD(0) 与 TD(λ)，左图是两组价值地图的对照，右图是起点价值估计随轨迹数的学习曲线（白色虚线为 DP 真值）。",
      },
      {
        heading: "三种估计器的同场竞技",
        body: "拖动 λ 滑杆：λ=0 是纯 TD(0)，λ→1 逐渐靠近 MC。注意学习曲线的抖动差异——MC 的锯齿来自完整回报的方差，TD 的平滑来自 bootstrap；而当 α 取常数步长时，TD 的渐近线不再完全贴住真值，这正是「有偏但低方差」的代价。",
        demo: "mctd",
      },
    ],
  },
  {
    id: "q-learning",
    no: 5,
    title: "Q-learning（1989）：一张表格开启的离策略革命",
    subtitle: "悬崖行走：Q-learning 与 SARSA 的两种路径",
    act: "第二幕 · 经典三支柱",
    ready: false,
    sections: [
      {
        heading: "从评估到控制：Q 的引入",
        body: "MC 与 TD 解决的是「评估」：给定策略，估计它的价值。控制问题要更进一步：改进策略直至最优。1989 年 Watkins 的洞见是把估计对象从 V(s) 换成 Q(s,a)——动作价值函数，于是贪心化不再需要环境模型：argmax_a Q(s,a) 直接给出改进方向。下方演示在悬崖行走环境（Sutton & Barto 例 6.6）上同屏训练 Q-learning（off-policy：用下一状态的最大 Q 构造目标）与 SARSA（on-policy：用实际执行的下一动作构造目标）。",
      },
      {
        heading: "悬崖行走：on-policy 与 off-policy 的分岔",
        body: "拖动 ε 滑杆观察分岔：Q-learning 学到贴着悬崖的最短路径（贪心最优，但在线探索时频繁掉落）；SARSA 学到远离悬崖的保守路径（次优，但在 ε-greedy 探索下几乎不掉落）。金色曲线与紫色曲线的在线差距，就是「最优」与「安全」的量化对照。",
        demo: "cliff",
      },
    ],
  },
  {
    id: "policy-gradient",
    no: 6,
    title: "策略梯度定理：当 RL 学会「直接优化」",
    subtitle: "REINFORCE：不再估值，直接塑造行为",
    act: "第二幕 · 经典三支柱",
    ready: false,
    sections: [
      {
        heading: "绕开 argmax：直接对策略求导",
        body: "前几篇的价值观方法都在回答「哪个动作更好」，策略梯度换了一个问法：直接参数化策略 π_θ(a|s)，沿着让期望回报变大的方向调整 θ。REINFORCE 用整条轨迹的回报 G 加权每个动作的 log 概率梯度——好轨迹里的动作被推高，差的被压低。下方演示在 GridWorld 上训练一个 softmax 策略：左侧策略地图的贪心箭头随训练从混乱收敛为最优路径，右下角的分解视图逐步展示 ∇log π · (G − b) 的贡献。",
      },
      {
        heading: "baseline 的方差魔术",
        body: "开关 baseline 对比两条训练曲线：baseline（回报的移动平均）不改变梯度的期望方向，却能显著压低蒙特卡洛回报的方差。这是理解「方差约减不改无偏性」最直观的现场实验。",
        demo: "pg",
      },
    ],
  },
  {
    id: "ppo",
    no: 7,
    title: "从 TRPO 到 PPO：深度 RL 的工程底座是如何浇筑的",
    subtitle: "信赖域、重要性采样与一剪刀的智慧",
    act: "第二幕 · 经典三支柱",
    ready: false,
    sections: [
      {
        heading: "步长灾难与信赖域思想",
        body: "REINFORCE 的最后一个软肋是步长：一次糟糕的更新可能把策略推下悬崖（性能雪崩且不可恢复）。TRPO（2015）用 KL 散度约束每次更新幅度，换来单调改进保证，但工程上极其笨重（共轭梯度 + 线搜索）。PPO（2017）用一个裁剪目标函数逼近同样的约束，一行代码换来九成效果。下方演示两个核心机制：Clip 目标函数如何「只拦做过头的方向」，以及 GAE 如何用 λ 在偏差-方差之间连续插值。",
      },
      {
        heading: "Clip 目标与 GAE 光谱",
        body: "Tab ① 拖动 ε 滑杆、切换 A 的正负号，观察金色目标线在 r = 1±ε 处的削平与触底——min 取「更悲观一支」的结构使保护天然不对称。Tab ② 拖 λ 从 0 到 1：优势估计从单步 TD 误差逐渐累积为整条后缀序列，直观看到低方差/低偏差的权衡旋钮。",
        demo: "ppo",
      },
    ],
  },
  {
    id: "dqn",
    no: 8,
    title: "DQN 一夜封神：经验回放 + 目标网络的配方学",
    subtitle: "像素感知、经验回放与目标网络的机制透视",
    act: "第三幕 · 深度强化学习革命",
    ready: false,
    sections: [
      {
        heading: "Q-learning 撞墙：表格时代的终结",
        body: "表格 Q-learning 在 Atari 像素上无能为力——状态空间 256^(160×210)。Mnih 2013 年的突破是把 Q 函数参数化为神经网络，同时引入两件稳定化工程：经验回放（打散样本相关性，数据分布回到近似 i.i.d.）与目标网络（冻结 bootstrap 目标的参照系）。本篇把 GridWorld 升级为真实像素观测：网络只能看到 12×12 图像，并不知道坐标。下方演示用双卷积层 DQN 现场训练，把像素、卷积激活与四动作 Q 值放在同一视窗。",
      },
      {
        heading: "机制透视与消融：两个零件如何工作",
        body: "视窗 ② 把回放池和每批样本画成经验胶片，直接比较随机 batch 与在线顺序样本；视窗 ③ 用固定探针对比在线网络与目标网络，看到目标参数的阶梯式同步。三组对照共享初始权重和随机种子；在这个小型视觉任务上，三组都可能最终学会，重点不是等待一条必然崩塌的曲线，而是观察样本相关性与目标漂移。点击“评估策略”可暂停训练，以 ε=0 查看当前策略的实际导航。结果区另有 CartPole 压力测试：每 1000 步独立进行 10 局贪心评估，完整配方与两路消融的平衡步数显著分离，可切换三种子复核随机性。",
        demo: "dqn",
      },
    ],
  },
  {
    id: "alphago",
    no: 9,
    title: "AlphaGo 三部曲：从围棋到 AlphaZero 的通用棋类之神",
    subtitle: "MCTS、策略价值网络与自我对弈蒸馏",
    act: "第三幕 · 深度强化学习革命",
    ready: false,
    sections: [
      {
        heading: "从价值估计到搜索：AlphaGo 的三次减法",
        body: "AlphaGo（2016）用人类棋谱训练策略网络、用自我对弈训练价值网络，再由 MCTS 完成 lookahead；AlphaGo Zero（2017）删除人类数据与随机 rollout，只保留一个策略价值网络；AlphaZero（2017/2018）进一步删除游戏特定工程，让同一套自我对弈算法横跨 chess、shogi 与 Go。核心不是网络更大，而是 MCTS 被放进了训练闭环：搜索先改进当前策略，再把改进后的访问分布蒸馏回网络。",
      },
      {
        heading: "Tiny AlphaZero：把闭环跑给你看",
        body: "下方演示在 5×5 三子连线棋上完整执行 PUCT 搜索、自我对弈与策略价值训练。搜索页可以亲手对弈：每落一子都能看到根节点动作统计（访问 N、均值 Q、先验 P、PUCT），并对比网络先验 p 与 MCTS 访问分布 π 两张热力图；训练页点「播放」后，棋盘逐手展示自我对弈、统计表随每手刷新，每轮迭代 24 局、每步 300 次模拟，并定期用深度受限 minimax 做独立评估。求解器只用于评估，绝不出现在训练数据里。",
        demo: "alphazero",
      },
    ],
  },
  {
    id: "dyna",
    no: 10,
    title: "模型基强化学习：当智能体开始想象未来",
    subtitle: "Dyna 架构、世界模型与想象经验的规划",
    act: "第三幕 · 深度强化学习革命",
    ready: false,
    sections: [
      {
        heading: "从试错到想象：Dyna 的一体两面",
        body: "无模型方法把每个真实步只用于一次价值更新；Dyna-Q（Sutton 1990）让同一个真实步再做两件事——学习一个世界模型，并用模型生成想象经验反复规划。规划把价值反向传播的速度从「一步一个脚印」提升到「一步复盘全局」，样本效率随规划步数成倍改善。",
      },
      {
        heading: "想象的价值与代价：规划扫描与封堵迷宫",
        body: "下方演示在 6×6 迷宫上运行 Dyna-Q。第一页实时观察模型学习：每个真实步写入模型，再抽 k 条想象经验做规划。第二页扫描规划步数 k = 0 / 5 / 50，同种子对比收敛速度。第三页复刻 Sutton 经典的封堵迷宫：第 40 局落闸封死最短路，有模型的智能体在撞墙同一局就完成重新规划，无模型智能体要用十倍的真实局数才能恢复。",
        demo: "dyna",
      },
    ],
  },
];
