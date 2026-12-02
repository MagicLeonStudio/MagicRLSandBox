# 「强化学习简史 · 10」模型基强化学习：当智能体开始想象未来

> Zhihu column: [「强化学习简史」](https://www.zhihu.com/column/c_2087560950404728290) | Interactive demo: [MagicRLSandBox tutorials](https://github.com/MagicLeonStudio/MagicRLSandBox#interactive-tutorialscolumn-companions)

## Abstract

Column article 10. Model-free methods spend each real step on a single value update; Dyna-Q (Sutton 1990) makes the same step do triple duty — direct RL update, world-model learning, and k planning backups on imagined experience sampled from the model. Planning multiplies sample efficiency: in a 6x6 maze, convergence (moving-average-10 steps <= 12) takes 26 episodes with k=0, 12 with k=5 and 11 with k=50 under one shared seed. The blocking maze (Sutton's classic) shows the decisive advantage: when the corridor is sealed at episode 40, the k=50 agent re-plans within the very episode it hits the wall (mean recovery 1.0 episode over 5 seeds), while the model-free agent needs 10.2 episodes.

## Sections

1. From trial-and-error to imagination: what a world model is and why model-free learning is sample-hungry.
2. Dyna architecture: direct RL, model learning, planning — one real step, three uses.
3. Planning sweep: k = 0 / 5 / 50, same seed; convergence 26 / 12 / 11 episodes; final accuracy of the learned model 100%.
4. Blocking maze: corridor sealed at episode 40, shortest path 10 -> 15 steps; recovery 10.2 / 7.0 / 1.0 episodes (5-seed mean) for k = 0 / 5 / 50.
5. Where imagination breaks: model bias, and the road from Dyna to MuZero-style learned models.

## Key formulas

Model learning (deterministic case):

$$
\hat{\mathcal{T}}(s, a) \leftarrow s^{\\prime}, \qquad \hat{r}(s, a) \leftarrow r
$$

Planning backup on imagined experience $(s, a, \hat{r}, \hat{s}^{\\prime})$ sampled from the model:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[\hat{r} + \gamma \max_{a^{\\prime}} Q(\hat{s}^{\\prime}, a^{\\prime}) - Q(s,a)\right]
$$

One real step $(s,a,r,s^{\\prime})$ performs: direct Q backup + model update + k planning backups.

## Reading

1. Sutton (1990). *Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming*, ICML.
2. Sutton & Barto (2018). *Reinforcement Learning: An Introduction*, 2nd ed., Ch. 8 (Dyna, blocking maze).
3. Schrittwieser et al. (2020). *Mastering Atari, Go, chess and shogi by planning with a learned model* (MuZero), Nature 588, 604–609.
4. Ha & Schmidhuber (2018). *World Models*, arXiv:1803.10122.

## Companion demo

- Tutorial page: `/tutorials/dyna` in MagicRLSandBox (v1.1) — live model learning (model accuracy + greedy policy on the maze), planning sweep k = 0/5/50, and the blocking maze with a 5-seed recovery summary. All curves are computed live in the browser with fixed seeds.
