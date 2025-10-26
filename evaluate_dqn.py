#!/usr/bin/env python3
"""
evaluate_dqn_policy.py

Loads a trained Deep Q-Network (DQN) model for the 3×4 Gridworld environment
and runs one greedy (deterministic) evaluation episode.

Displays the agent’s movement step by step in an ASCII-rendered grid along
with cumulative reward and total steps.
"""

import torch
import numpy as np
from gridworld_dqn import GridworldEnv, SimpleQNet, one_hot

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MODEL_PATH = "outputs/dqn_gridworld_seed42.pt"
SLIP_PROBS = (0.8, 0.1, 0.1)
STEP_REWARD = -0.04
MAX_STEPS = 30

# -------------------------------------------------
# Load Environment and Model
# -------------------------------------------------
env = GridworldEnv(slip_probs=SLIP_PROBS, step_reward=STEP_REWARD)
device = torch.device("cpu")

# Initialize model
model = SimpleQNet(input_dim=env.nS, hidden_dim=64, output_dim=env.nA)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print(f"Loaded trained model from: {MODEL_PATH}\n")
print("=== Running a greedy evaluation episode ===\n")

# -------------------------------------------------
# Run Greedy Evaluation
# -------------------------------------------------
state = env.reset()
done, total_reward, step = False, 0.0, 0

while not done and step < MAX_STEPS:
    print(f"Step {step}")
    env.render_ascii()
    print("")

    # Select greedy action
    state_tensor = torch.tensor(one_hot([state], env.nS), dtype=torch.float32, device=device)
    with torch.no_grad():
        action = model(state_tensor).argmax(dim=1).item()

    # Environment step
    next_state, reward, done, _ = env.step(action)
    total_reward += reward
    step += 1
    state = next_state

# -------------------------------------------------
# Final Output
# -------------------------------------------------
print("Final Grid State:")
env.render_ascii()
print(f"\nTotal reward accumulated: {total_reward:.3f}")
print(f"Total steps taken: {step}")
