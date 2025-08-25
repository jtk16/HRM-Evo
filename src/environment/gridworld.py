"""
Key-Door-Goal Gridworld Environment
Implementation based on the HRM+LeanRAG paper methodology
"""

import torch
import warnings

# Suppress specific matplotlib warning
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")

# Environment constants
H, W = 7, 7
POS_S = H * W
A = 4  # up, right, down, left

def to_p(r, c): 
    return r * W + c

def to_rc(p): 
    return divmod(p, W)

# Layout
WALLS   = {to_p(1,1), to_p(1,2), to_p(1,3), to_p(3,5), to_p(4,5)}
HAZARDS = {to_p(2,4), to_p(4,2), to_p(5,4)}
KEY     = to_p(0,6)
DOOR    = to_p(3,3)
GOAL    = to_p(6,6)
START   = to_p(0,0)

# State = (pos, has_key)
S = POS_S * 2
GAMMA = 0.97

def idx(pos, has_key): 
    return pos + POS_S * int(has_key)

def is_valid(r, c):
    return 0 <= r < H and 0 <= c < W and to_p(r,c) not in WALLS

def move(p, a):
    r, c = to_rc(p)
    if a == 0: nr, nc = r-1, c      # up
    elif a == 1: nr, nc = r, c+1    # right
    elif a == 2: nr, nc = r+1, c    # down
    else: nr, nc = r, c-1           # left
    return to_p(nr, nc) if is_valid(nr, nc) else p

# Orthogonal actions for slip dynamics
ORTH = {0:[1,3], 1:[0,2], 2:[1,3], 3:[0,2]}

class KeyDoorGridworld:
    """
    7x7 Key-Door-Goal gridworld with stochastic dynamics.
    
    State space: 98 states (49 positions × 2 key states)
    Action space: 4 actions (up, right, down, left)
    Dynamics: 80% intended, 10% stay, 10% orthogonal slip
    """
    
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.H, self.W = H, W
        self.POS_S = POS_S
        self.S = S
        self.A = A
        self.GAMMA = GAMMA
        
        # Environment layout
        self.WALLS = WALLS
        self.HAZARDS = HAZARDS
        self.KEY = KEY
        self.DOOR = DOOR
        self.GOAL = GOAL
        self.START = START
        
    def get_start_state(self):
        return idx(START, 0)
    
    def is_terminal(self, state):
        pos = state % POS_S
        has_key = state // POS_S
        return pos == GOAL and has_key == 1
    
    def step(self, state, action, T_true):
        """Sample next state from true transition dynamics"""
        return torch.multinomial(T_true[state, action], 1).item()
    
    def get_reward(self, state, action, next_state, R_true):
        """Get reward for transition"""
        return torch.einsum('t,t', T_true[state, action], R_true[state, action]).item()

def build_T_R(device=None):
    """
    Build transition tensor T and reward tensor R for the gridworld.
    
    Returns:
        T: Transition tensor of shape (S, A, S)
        R: Reward tensor of shape (S, A, S)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    T = torch.zeros((S, A, S), device=device)
    R = torch.zeros((S, A, S), device=device)
    
    for pos in range(POS_S):
        for hk_val in [0, 1]:
            s = idx(pos, hk_val)
            for a in range(A):
                # Terminal state: stay put with no reward
                if pos == GOAL and hk_val == 1:
                    T[s, a, s] = 1.0
                    R[s, a, s] = 0.0
                    continue

                # Intended move with slip dynamics
                intended_pos = move(pos, a)
                transitions = [(intended_pos, 0.8), (pos, 0.1)]  # intended + stay
                
                # Orthogonal slip
                for ortho_a in ORTH[a]:
                    transitions.append((move(pos, ortho_a), 0.05))

                # Aggregate transitions (handle multiple paths to same state)
                next_state_probs = {}
                for next_pos, prob in transitions:
                    # Door blocking: can't pass through door without key
                    final_pos = pos if next_pos == DOOR and hk_val == 0 else next_pos
                    next_state_probs[final_pos] = next_state_probs.get(final_pos, 0.0) + prob

                # Build transition and reward tensors
                for final_pos, prob in next_state_probs.items():
                    next_hk = hk_val or (final_pos == KEY)  # Pick up key
                    s2 = idx(final_pos, next_hk)
                    T[s, a, s2] += prob
                    
                    # Rewards
                    reward = -0.01  # Step cost
                    if final_pos in HAZARDS: 
                        reward -= 0.2  # Hazard penalty
                    if final_pos == GOAL and next_hk: 
                        reward += 1.0  # Goal reward
                    R[s, a, s2] = reward
                    
    return T, R

def value_iteration(T, R, gamma=GAMMA, eps=1e-8, max_iter=200, device=None):
    """
    Exact value iteration solver.
    
    Args:
        T: Transition tensor (S, A, S)
        R: Reward tensor (S, A, S)
        gamma: Discount factor
        eps: Convergence threshold
        max_iter: Maximum iterations
        device: Torch device
    
    Returns:
        V: Value function (S,)
        pi: Optimal policy (S,)
        Q: Q-function (S, A)
    """
    if device is None:
        device = T.device
        
    V = torch.zeros(S, device=device)
    
    for i in range(max_iter):
        V_old = V.clone()
        Q = torch.einsum('sat,sat->sa', T, R + gamma * V[None, None, :])
        V = Q.max(dim=1)[0]
        
        if (V - V_old).abs().max() < eps:
            break
    
    pi = Q.argmax(dim=1)
    return V, pi, Q


def value_iteration_quiet(T, R, gamma=GAMMA, eps=1e-8, max_iter=200, device=None):
    """
    Value iteration without convergence warnings (for learned models).
    
    Args:
        T: Transition tensor (S, A, S)
        R: Reward tensor (S, A, S)  
        gamma: Discount factor
        eps: Convergence threshold
        max_iter: Maximum iterations
        device: Torch device
    
    Returns:
        V: Value function (S,)
        pi: Optimal policy (S,)
        Q: Q-function (S, A)
    """
    if device is None:
        device = T.device
        
    S = T.shape[0]
    V = torch.zeros(S, device=device)
    
    for i in range(max_iter):
        V_old = V.clone()
        Q = torch.einsum('sat,sat->sa', T, R + gamma * V[None, None, :])
        V = Q.max(dim=1)[0]
        
        if (V - V_old).abs().max() < eps:
            break
    
    pi = Q.argmax(dim=1)
    return V, pi, Q