#!/usr/bin/env python3
"""
dqn_gridworld_visualizer.py — Refactored Version

Generates an animated GIF visualizing the trained DQN agent’s
trajectory through the 3×4 Gridworld. Each frame displays
the agent’s position, step count, and cumulative reward.

Output: outputs/trajectory.gif
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from gridworld_dqn import GridworldEnv, SimpleQNet, one_hot

# Paths and constants
MODEL_FILE = "outputs/dqn_gridworld_seed42.pt"
OUTPUT_DIR = "outputs"
GIF_FILE = os.path.join(OUTPUT_DIR, "trajectory.gif")
FRAME_RATE = 2  # FPS


def render_frame(ax, env: GridworldEnv, current_state: int, step: int, total_reward: float):
    """Draws a single frame of the grid, including the agent and current stats."""
    ax.clear()
    rows, cols = env.rows, env.cols

    # Configure plot layout
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Gridworld Agent Trajectory")

    # Draw grid lines
    for r in range(rows + 1):
        ax.plot([0, cols], [r, r], color='k', linewidth=1)
    for c in range(cols + 1):
        ax.plot([c, c], [0, rows], color='k', linewidth=1)

    # Draw grid cells
    for r in range(rows):
        for c in range(cols):
            s_idx = env._rc_to_s(r, c)
            cell_x, cell_y = c + 0.5, rows - r - 0.5

            # Terminal cells
            if s_idx in env.terminal_states:
                reward_val = env.terminal_states[s_idx]
                fill_color = "#a8e6a1" if reward_val > 0 else "#f7b2b2"
                ax.add_patch(plt.Rectangle((c, rows - r - 1), 1, 1, facecolor=fill_color, edgecolor='k'))
                ax.text(cell_x, cell_y, f"T\n{reward_val:+.2f}", ha='center', va='center', fontsize=10, weight='bold')
            else:
                ax.add_patch(plt.Rectangle((c, rows - r - 1), 1, 1, facecolor='white', edgecolor='k'))

            # Draw agent
            if s_idx == current_state:
                ax.text(cell_x, cell_y, "A", ha='center', va='center', fontsize=18, weight='bold')

    # Overlay step and reward info
    text_info = f"Step: {step}\nCumulative Reward: {total_reward:+.3f}"
    ax.text(0.02, 0.95, text_info, transform=ax.transAxes, fontsize=10,
            va='top', bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3', alpha=0.8))


def collect_episode_frames(network, env: GridworldEnv, max_steps: int = 100):
    """Runs one full greedy episode and records (state, cumulative reward, step) per frame."""
    frames = []
    state = env.reset()
    cumulative_reward = 0.0

    for t in range(max_steps):
        frames.append((state, cumulative_reward, t))
        state_tensor = torch.tensor(one_hot([state], env.nS), dtype=torch.float32)
        with torch.no_grad():
            action = network(state_tensor).argmax(dim=1).item()
        next_state, reward, done, _ = env.step(action)
        cumulative_reward += reward
        state = next_state
        if done:
            frames.append((state, cumulative_reward, t + 1))
            break

    return frames


def main():
    """Loads model, simulates a trajectory, and exports a GIF visualization."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Missing trained model file: {MODEL_FILE}")

    # Initialize environment and model
    env = GridworldEnv(slip_probs=(0.8, 0.1, 0.1), step_reward=-0.04)
    device = torch.device("cpu")

    model = SimpleQNet(input_dim=env.nS, hidden_dim=64, output_dim=env.nA)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    # Collect trajectory
    trajectory = collect_episode_frames(model, env)
    print(f"Collected {len(trajectory)} frames ({trajectory[-1][2]} steps total).")

    # Render frames to RGBA
    fig, ax = plt.subplots(figsize=(5, 4))
    plt.tight_layout()

    def update(frame_data):
        s, r, step = frame_data
        render_frame(ax, env, s, step, r)

    ani = animation.FuncAnimation(
        fig, update, frames=trajectory, interval=1000 / FRAME_RATE, repeat=False
    )

    ani.save(GIF_FILE, writer='pillow', fps=FRAME_RATE)
    print(f"GIF saved to: {GIF_FILE}")


if __name__ == "__main__":
    main()
