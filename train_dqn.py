import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from gridworld_dqn import GridworldEnv, SimpleQNet, one_hot

# Set random seeds for reproducibility
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Training parameters
EPISODES = 1000
LEARNING_RATE = 0.001
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
BATCH_SIZE = 32
MEMORY_SIZE = 10000
SAVE_PATH = "outputs/dqn_gridworld_seed42.pt"

class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)

def train_dqn():
    # Create output directory
    os.makedirs("outputs", exist_ok=True)
    
    # Initialize environment and networks
    env = GridworldEnv(slip_probs=(0.8, 0.1, 0.1), step_reward=-0.04)
    device = torch.device("cpu")
    
    policy_net = SimpleQNet(input_dim=env.nS, hidden_dim=64, output_dim=env.nA)
    target_net = SimpleQNet(input_dim=env.nS, hidden_dim=64, output_dim=env.nA)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    memory = ReplayMemory(MEMORY_SIZE)
    
    # Training loop
    epsilon = EPSILON_START
    best_reward = float('-inf')
    
    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randrange(env.nA)
            else:
                state_tensor = torch.tensor(one_hot([state], env.nS), dtype=torch.float32)
                with torch.no_grad():
                    action = policy_net(state_tensor).max(1)[1].item()
            
            # Take action and store transition
            next_state, reward, done, _ = env.step(action)
            memory.push(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            
            # Train on random batch if enough samples
            if len(memory) >= BATCH_SIZE:
                batch = memory.sample(BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)
                
                states = torch.tensor(one_hot(states, env.nS), dtype=torch.float32)
                actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                next_states = torch.tensor(one_hot(next_states, env.nS), dtype=torch.float32)
                dones = torch.tensor(dones, dtype=torch.float32)
                
                # Compute Q(s_t, a) - the model computes Q(s_t), then we select the columns of actions taken
                state_action_values = policy_net(states).gather(1, actions)
                
                # Compute V(s_{t+1}) for all next states
                next_state_values = target_net(next_states).max(1)[0].detach()
                expected_state_action_values = rewards + (1 - dones) * GAMMA * next_state_values
                
                # Compute loss and optimize
                loss = nn.functional.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        # Update target network and epsilon
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())
        
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        
        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(policy_net.state_dict(), SAVE_PATH)
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{EPISODES}, Total Reward: {total_reward:.2f}, Epsilon: {epsilon:.3f}")
    
    print(f"Training complete. Best reward achieved: {best_reward:.2f}")
    print(f"Model saved to: {SAVE_PATH}")

if __name__ == "__main__":
    train_dqn()