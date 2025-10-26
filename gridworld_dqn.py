import numpy as np
import torch
import torch.nn as nn

class GridworldEnv:
    """
    A 3x4 gridworld environment with terminal states and slip probability
    """
    def __init__(self, slip_probs=(0.8, 0.1, 0.1), step_reward=-0.04):
        self.rows = 3
        self.cols = 4
        self.nS = self.rows * self.cols  # number of states
        self.nA = 4  # number of actions (up, right, down, left)
        self.slip_probs = slip_probs  # (intended, clockwise, counter-clockwise)
        self.step_reward = step_reward
        
        # Terminal states and their rewards
        self.terminal_states = {
            3: 1.0,   # Goal state (top-right)
            7: -1.0,  # Hole state
        }
        
        self.reset()
    
    def _rc_to_s(self, row, col):
        """Convert (row, col) to state number."""
        return row * self.cols + col
    
    def _s_to_rc(self, s):
        """Convert state number to (row, col)."""
        row = s // self.cols
        col = s % self.cols
        return row, col
    
    def reset(self):
        """Reset the environment to initial state."""
        # Start at bottom-left corner
        self.state = self._rc_to_s(2, 0)
        return self.state
    
    def _get_next_state(self, row, col, action):
        """Get next state given current position and action."""
        if action == 0:  # up
            next_row = max(0, row - 1)
            next_col = col
        elif action == 1:  # right
            next_row = row
            next_col = min(self.cols - 1, col + 1)
        elif action == 2:  # down
            next_row = min(self.rows - 1, row + 1)
            next_col = col
        else:  # left
            next_row = row
            next_col = max(0, col - 1)
        
        return self._rc_to_s(next_row, next_col)
    
    def step(self, action):
        """
        Take action in current state, return (next_state, reward, done, info)
        """
        assert 0 <= action < self.nA, f"Invalid action: {action}"
        
        # Terminal state
        if self.state in self.terminal_states:
            return self.state, 0.0, True, {}
        
        row, col = self._s_to_rc(self.state)
        
        # Apply slip probability
        slip = np.random.random()
        if slip > self.slip_probs[0]:
            if slip < sum(self.slip_probs[:2]):
                action = (action + 1) % 4  # slip clockwise
            else:
                action = (action - 1) % 4  # slip counter-clockwise
        
        # Get next state
        next_state = self._get_next_state(row, col, action)
        self.state = next_state
        
        # Get reward
        if next_state in self.terminal_states:
            reward = self.terminal_states[next_state]
            done = True
        else:
            reward = self.step_reward
            done = False
        
        return next_state, reward, done, {}

class SimpleQNet(nn.Module):
    """
    A simple Q-network with one hidden layer
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)

def one_hot(states, num_states):
    """Convert state numbers to one-hot vectors."""
    if isinstance(states, int):
        states = [states]
    encoded = np.zeros((len(states), num_states))
    for i, s in enumerate(states):
        encoded[i][s] = 1
    return encoded