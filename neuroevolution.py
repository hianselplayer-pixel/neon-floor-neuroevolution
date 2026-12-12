"""Neuroevolution trainer (RNN-NE vs MLP-NE) for Don't Trust The Floor: Neon Edition."""

import json
import time
from typing import Dict, List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from game_env import NeonGameEnv, TOTAL_LEVELS

INPUT_SIZE = 15
HIDDEN_SIZE = 16
OUTPUT_SIZE = 4
MAX_STEPS = 300


class Genome:
    def __init__(self, recurrent: bool = True, rng: np.random.Generator = None):
        self.recurrent = recurrent
        if rng is None:
            rng = np.random.default_rng()
        scale_ih = np.sqrt(2.0 / (INPUT_SIZE + HIDDEN_SIZE))
        scale_ho = np.sqrt(2.0 / (HIDDEN_SIZE + OUTPUT_SIZE))
        self.W_ih = rng.normal(0, scale_ih, (HIDDEN_SIZE, INPUT_SIZE)).astype(np.float32)
        self.b_h = np.zeros(HIDDEN_SIZE, dtype=np.float32)
        self.W_hh = (
            rng.normal(0, 0.35, (HIDDEN_SIZE, HIDDEN_SIZE)).astype(np.float32)
            if recurrent
            else None
        )
        self.W_ho = rng.normal(0, scale_ho, (OUTPUT_SIZE, HIDDEN_SIZE)).astype(np.float32)
        self.b_o = np.zeros(OUTPUT_SIZE, dtype=np.float32)

    def clone(self) -> "Genome":
        g = Genome.__new__(Genome)
        g.recurrent = self.recurrent
        g.W_ih = self.W_ih.copy()
        g.b_h = self.b_h.copy()
        g.W_hh = self.W_hh.copy() if self.W_hh is not None else None
        g.W_ho = self.W_ho.copy()
        g.b_o = self.b_o.copy()
        return g

    def forward(self, x: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pre = self.W_ih @ x + self.b_h
        if self.recurrent and self.W_hh is not None:
            pre = pre + self.W_hh @ h
        new_h = np.tanh(pre)
        out = self.W_ho @ new_h + self.b_o
        return out, new_h

    def to_dict(self) -> Dict:
        d = {
            "input_size": INPUT_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "output_size": OUTPUT_SIZE,
            "recurrent": self.recurrent,
            "W_ih": self.W_ih.tolist(),
            "b_h": self.b_h.tolist(),
            "W_ho": self.W_ho.tolist(),
            "b_o": self.b_o.tolist(),
        }
        if self.recurrent and self.W_hh is not None:
            d["W_hh"] = self.W_hh.tolist()
        return d


def crossover(p1: Genome, p2: Genome, rng: np.random.Generator) -> Genome:
    child = p1.clone()
    for attr in ["W_ih", "b_h", "W_ho", "b_o", "W_hh"]:
        a1 = getattr(p1, attr)
        a2 = getattr(p2, attr)
        if a1 is None:
            continue
        mask = rng.random(a1.shape) < 0.5
        setattr(child, attr, np.where(mask, a1, a2).astype(np.float32))
    return child


def mutate(g: Genome, mut_rate: float, mut_sigma: float, rng: np.random.Generator) -> None:
    for attr in ["W_ih", "b_h", "W_ho", "b_o", "W_hh"]:
        arr = getattr(g, attr)
        if arr is None:
            continue
        mask = rng.random(arr.shape) < mut_rate
        noise = rng.normal(0, mut_sigma, arr.shape).astype(np.float32)
        arr[mask] += noise[mask]
        # Occasional macro-mutation to escape local optima
        macro = rng.random(arr.shape) < (mut_rate * 0.05)
        arr[macro] = rng.normal(0, 0.8, int(np.sum(macro))).astype(np.float32)
        np.clip(arr, -4.0, 4.0, out=arr)


def evaluate_genome(genome: Genome, env: NeonGameEnv) -> Tuple[float, Dict]:
    total_fitness = 0.0
    levels_cleared = 0
    cleared_flags = []
    death_causes = {"pitfall": 0, "spike": 0, "ceiling": 0}
    total_actions = {"jumps": 0, "double_jumps": 0, "wall_jumps": 0, "dashes": 0, "grav_flips": 0}

    for lvl in range(TOTAL_LEVELS):
        obs = env.reset(lvl)
        h = np.zeros(HIDDEN_SIZE, dtype=np.float32)
        for _ in range(MAX_STEPS):
            out, h = genome.forward(obs, h)
            obs, done, won = env.step(
                bool(out[0] > 0.0),
                bool(out[1] > 0.0),
                bool(out[2] > 0.0),
                bool(out[3] > 0.0),
            )
            if done:
                break

        if env.won:
            levels_cleared += 1
            cleared_flags.append(1)
            score = 1000.0 + (MAX_STEPS - env.steps) * 1.5
        else:
            cleared_flags.append(0)
            if env.death_cause in death_causes:
                death_causes[env.death_cause] += 1
            if lvl == 3:
                if env.wrapped:
                    score = 650.0 + max(0.0, 200.0 - abs(env.px - env.goal.x) * 0.5)
                else:
                    score = max(0.0, (46.0 - env.px) * 4.0)
            elif lvl == 6:
                score = (env.max_x / 720.0) * 350.0 + max(0.0, (320.0 - env.py) * 0.8)
            else:
                score = (env.max_x / 720.0) * 420.0
            score += min(env.steps, 100) * 0.15

        total_fitness += score
        for k in total_actions:
            total_actions[k] += env.stats[k]

    info = {
        "levels_cleared": levels_cleared,
        "cleared_flags": cleared_flags,
        "death_causes": death_causes,
        "actions": total_actions,
    }
    return total_fitness, info


def run_neuroevolution(
    recurrent: bool,
    pop_size: int = 120,
    generations: int = 80,
    elite_k: int = 6,
    seed: int = 42,
) -> Tuple[Genome, Dict]:
    rng = np.random.default_rng(seed)
    env = NeonGameEnv()
    pop = [Genome(recurrent=recurrent, rng=rng) for _ in range(pop_size)]

    history = {
        "best_fitness": [],
        "mean_fitness": [],
        "best_cleared": [],
        "mean_cleared": [],
        "best_actions": [],
        "death_totals": {"pitfall": 0, "spike": 0, "ceiling": 0},
        "final_level_mastery": [0] * TOTAL_LEVELS,
    }

    best_overall_genome = None
    best_overall_fit = -1.0
    stagnation = 0
    prev_best = -1.0

    t0 = time.time()
    for gen in range(generations):
        fitnesses = []
        infos = []
        for g in pop:
            fit, info = evaluate_genome(g, env)
            fitnesses.append(fit)
            infos.append(info)
            for dc, cnt in info["death_causes"].items():
                history["death_totals"][dc] += cnt

        order = np.argsort(fitnesses)[::-1]
        best_idx = int(order[0])
        best_fit = float(fitnesses[best_idx])
        mean_fit = float(np.mean(fitnesses))
        best_clr = int(infos[best_idx]["levels_cleared"])
        mean_clr = float(np.mean([x["levels_cleared"] for x in infos]))

        if best_fit > best_overall_fit:
            best_overall_fit = best_fit
            best_overall_genome = pop[best_idx].clone()

        if best_fit <= prev_best + 1.0:
            stagnation += 1
        else:
            stagnation = 0
        prev_best = best_fit

        history["best_fitness"].append(best_fit)
        history["mean_fitness"].append(mean_fit)
        history["best_cleared"].append(best_clr)
        history["mean_cleared"].append(mean_clr)
        history["best_actions"].append(infos[best_idx]["actions"])

        if gen == generations - 1:
            history["final_level_mastery"] = [
                sum(infos[i]["cleared_flags"][lvl] for i in range(pop_size)) / pop_size
                for lvl in range(TOTAL_LEVELS)
            ]

        if (gen + 1) % 10 == 0 or gen == 0:
            print(
                f"[{'RNN-NE' if recurrent else 'MLP-NE'}] Gen {gen+1:02d}/{generations} | "
                f"BestFit: {best_fit:7.1f} | MeanFit: {mean_fit:7.1f} | "
                f"Cleared: {best_clr}/8 (avg {mean_clr:.2f})"
            )

        # Adaptive mutation
        mut_rate = 0.14 if stagnation < 8 else 0.24
        mut_sigma = 0.22 if stagnation < 8 else 0.38

        new_pop = [pop[int(i)].clone() for i in order[:elite_k]]
        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=5, replace=False)
            p1 = pop[int(max(t1, key=lambda idx: fitnesses[idx]))]
            if rng.random() < 0.72:
                t2 = rng.choice(pop_size, size=5, replace=False)
                p2 = pop[int(max(t2, key=lambda idx: fitnesses[idx]))]
                child = crossover(p1, p2, rng)
            else:
                child = p1.clone()
            mutate(child, mut_rate, mut_sigma, rng)
            new_pop.append(child)
        pop = new_pop

    elapsed = time.time() - t0
    history["elapsed_sec"] = round(elapsed, 2)
    history["best_overall_fitness"] = round(best_overall_fit, 2)
    return best_overall_genome, history


def generate_plots(rnn_hist: Dict, mlp_hist: Dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    gens = np.arange(1, len(rnn_hist["best_fitness"]) + 1)

    # Figure 1: Fitness & Levels Cleared Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    ax1.plot(gens, rnn_hist["best_fitness"], label="RNN-NE Best", color="#00b4d8", linewidth=2.2)
    ax1.plot(gens, rnn_hist["mean_fitness"], label="RNN-NE Mean", color="#00b4d8", linestyle="--", alpha=0.6)
    ax1.plot(gens, mlp_hist["best_fitness"], label="MLP-NE Best", color="#e63946", linewidth=2.2)
    ax1.plot(gens, mlp_hist["mean_fitness"], label="MLP-NE Mean", color="#e63946", linestyle="--", alpha=0.6)
    ax1.set_title("演化適應度曲線 (Fitness Convergence)")
    ax1.set_xlabel("Generation (世代)")
    ax1.set_ylabel("Total Fitness")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(gens, rnn_hist["best_cleared"], label="RNN-NE Best Cleared", color="#10b981", linewidth=2.2)
    ax2.plot(gens, mlp_hist["best_cleared"], label="MLP-NE Best Cleared", color="#f59e0b", linewidth=2.2)
    ax2.set_title("通關數演化趨勢 (Levels Cleared / 8)")
    ax2.set_xlabel("Generation (世代)")
    ax2.set_ylabel("Levels Cleared")
    ax2.set_ylim(0, 8.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("fig1_fitness_curve.png", dpi=200)
    plt.close()

    # Figure 2: Per-Level Mastery Rate at Final Generation
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=200)
    x = np.arange(TOTAL_LEVELS)
    w = 0.36
    rnn_m = [v * 100 for v in rnn_hist["final_level_mastery"]]
    mlp_m = [v * 100 for v in mlp_hist["final_level_mastery"]]
    ax.bar(x - w / 2, rnn_m, w, label="RNN-NE (Recurrent)", color="#00b4d8")
    ax.bar(x + w / 2, mlp_m, w, label="MLP-NE (Feedforward)", color="#e63946")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Lv.{i+1}" for i in range(TOTAL_LEVELS)])
    ax.set_ylabel("族群通關率 (%)")
    ax.set_title("末代族群各關卡掌握率比較 (Per-Level Mastery Rate)")
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig2_level_mastery.png", dpi=200)
    plt.close()

    # Figure 3: Death Cause Distribution & Neon Action Usage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    causes = ["墜落深淵\n(Pitfall)", "雷射尖刺\n(Spike)", "壓頂天花板\n(Ceiling)"]
    rnn_d = [rnn_hist["death_totals"]["pitfall"], rnn_hist["death_totals"]["spike"], rnn_hist["death_totals"]["ceiling"]]
    mlp_d = [mlp_hist["death_totals"]["pitfall"], mlp_hist["death_totals"]["spike"], mlp_hist["death_totals"]["ceiling"]]
    cx = np.arange(len(causes))
    ax1.bar(cx - 0.18, rnn_d, 0.36, label="RNN-NE", color="#6366f1")
    ax1.bar(cx + 0.18, mlp_d, 0.36, label="MLP-NE", color="#fb7185")
    ax1.set_xticks(cx)
    ax1.set_xticklabels(causes)
    ax1.set_title("累計死亡原因分布 (Death Causes)")
    ax1.set_ylabel("累計死亡次數")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend()

    last_act = rnn_hist["best_actions"][-1]
    act_names = ["跳躍", "二段跳", "蹬牆跳", "霓虹衝刺", "重力反轉"]
    act_vals = [
        last_act["jumps"],
        last_act["double_jumps"],
        last_act["wall_jumps"],
        last_act["dashes"],
        last_act["grav_flips"],
    ]
    ax2.bar(act_names, act_vals, color=["#00b4d8", "#22d3ee", "#f472b6", "#a855f7", "#d946ef"])
    ax2.set_title("最佳 RNN-NE 代理人的霓虹身法使用統計")
    ax2.set_ylabel("8 關合計觸發次數")
    ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig("fig3_ablation_actions.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    print("=== Running Recurrent Neuroevolution (RNN-NE) ===", flush=True)
    best_rnn, rnn_hist = run_neuroevolution(recurrent=True, pop_size=80, generations=50, seed=42)

    print("\n=== Running Feedforward Neuroevolution (MLP-NE) ===", flush=True)
    best_mlp, mlp_hist = run_neuroevolution(recurrent=False, pop_size=80, generations=50, seed=42)

    # Export best RNN weights for browser AI Autopilot
    with open("ai_weights.json", "w", encoding="utf-8") as f:
        json.dump(best_rnn.to_dict(), f)

    summary = {
        "rnn_ne": rnn_hist,
        "mlp_ne": mlp_hist,
    }
    with open("training_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    generate_plots(rnn_hist, mlp_hist)
    print("\nSaved ai_weights.json, training_results.json, and 3 figures successfully!")
