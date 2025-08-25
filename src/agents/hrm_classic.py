"""
HRM Classic Agent Implementation
Traditional two-timescale hierarchical reasoning without retrieval
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

from .base_agent import BaseAgent
from ..environment.gridworld import value_iteration, value_iteration_quiet, idx, START, GOAL, POS_S


class HRMClassic(BaseAgent):
    """
    HRM Classic: Traditional two-timescale hierarchical reasoning.
    
    Features:
    - Two-timescale updates (high-level every h_period steps)
    - RNN-based low-level and high-level networks
    - Direct policy gradient updates
    - No retrieval or structured planning
    """
    
    def __init__(self, S_: int, A_: int, d: int = 24, h_period: int = 3, 
                 lr: float = 0.01, device: torch.device = None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        super().__init__(S_, A_, device)
        self.d = d
        self.h_period = h_period
        
        # World model (Dirichlet counts)
        self.counts = torch.ones((S_, A_, S_), device=device) * 0.5
        self.P_hat = self.counts / self.counts.sum(dim=2, keepdims=True)
        
        # Latent state embeddings
        self.Z = nn.Parameter(torch.randn(S_, d, device=device) * 0.25)

        # Network components
        self.k_inner = 4
        self.low_level_net = nn.RNNCell(d, d).to(device)
        self.high_level_net = nn.RNNCell(d, d).to(device)
        self.actor_head = nn.Linear(d, A_).to(device)

        # High-level state
        self.hH = torch.zeros(1, d, device=device)

        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        # Value iteration caching
        self._Vhat = None
        self._Qhat = None
        self._ctr = 0
        self._stride = 6

    def _init_logs(self):
        """Initialize logging for HRM Classic"""
        return {k: [] for k in ["regret", "match", "v_error", "hH_norm", "hL_norm"]}

    def _VI(self, T, R, it=100):
        """Value iteration wrapper (quiet for learned models)"""
        return value_iteration_quiet(T, R, max_iter=it, device=self.device)

    def _get_Vhat(self, R):
        """Cached value iteration on learned world model"""
        with torch.no_grad():
            if self._Vhat is None or self._ctr % self._stride == 0:
                self._Vhat, _, self._Qhat = self._VI(self.P_hat, R, it=100)
            self._ctr += 1
        return self._Vhat, self._Qhat

    def step(self, s: int, step_idx: int, T_true: torch.Tensor, R_true: torch.Tensor,
             Q_star: torch.Tensor, pi_star: torch.Tensor, **kwargs) -> int:
        """
        Execute one step of HRM Classic algorithm
        
        Args:
            s: Current state
            step_idx: Global step index
            T_true: True transition dynamics
            R_true: True rewards
            Q_star: Optimal Q-function
            pi_star: Optimal policy
            **kwargs: Additional arguments (ignored for compatibility)
        
        Returns:
            Next state
        """
        self.train()
        s_idx = int(s)

        # High-level update (every h_period steps)
        if step_idx % self.h_period == 0:
            with torch.no_grad():
                Vh, _ = self._get_Vhat(R_true)
                top_k_indices = torch.topk(Vh, 10).indices
                agg = self.Z[top_k_indices].mean(dim=0, keepdim=True)
                self.hH = self.high_level_net(agg, self.hH)

        # Low-level update
        x = self.Z[s_idx].unsqueeze(0)
        hL = self.hH.clone()  # Start with high-level state
        
        for _ in range(self.k_inner):
            hL = self.low_level_net(x, hL)

        # Action selection and loss computation
        _, Q_glb = self._get_Vhat(R_true)
        logits = Q_glb[s_idx].detach() + self.actor_head(hL).squeeze(0)
        probs = F.softmax(logits, dim=0)
        dist = Categorical(probs)
        a = dist.sample()

        # Policy gradient loss using ground-truth Q-values
        loss = -dist.log_prob(a) * (Q_star[s_idx, a] - Q_star[s_idx].mean()).detach()

        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Sample next state
        a_item = a.item()
        sp = torch.multinomial(T_true[s_idx, a_item], 1).item()

        # Update world model
        self.counts[s_idx, a_item, sp] += 1.0
        self.P_hat[s_idx, a_item] = self.counts[s_idx, a_item] / self.counts[s_idx, a_item].sum()

        # Logging
        with torch.no_grad():
            self._log_metrics(s_idx, a_item, T_true, R_true, Q_star, pi_star, hL)

        return sp

    def _log_metrics(self, s: int, a: int, T_true: torch.Tensor, R_true: torch.Tensor,
                    Q_star: torch.Tensor, pi_star: torch.Tensor, hL: torch.Tensor):
        """Log metrics for analysis"""
        # Performance metrics
        self.logs["regret"].append((Q_star[s, pi_star[s]] - Q_star[s, a]).item())
        self.logs["match"].append(int(a == pi_star[s]))
        
        # Value error
        Vh, _ = self._get_Vhat(R_true)
        V_star, _, _ = value_iteration(T_true, R_true, device=self.device)
        self.logs["v_error"].append((Vh - V_star).norm().item())
        
        # State norms
        self.logs["hH_norm"].append(self.hH.norm().item())
        self.logs["hL_norm"].append(hL.norm().item())

    def run(self, episodes: int, max_steps: int, T_true: torch.Tensor, 
            R_true: torch.Tensor, Q_star: torch.Tensor, pi_star: torch.Tensor, verbose: bool = True):
        """
        Run HRM Classic for multiple episodes
        
        Args:
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            T_true: True transition dynamics
            R_true: True rewards
            Q_star: Optimal Q-function
            pi_star: Optimal policy
        
        Returns:
            Results dictionary with performance metrics
        """
        succ = 0
        steps_succ = []
        step_count = 0
        
        for ep in range(episodes):
            s = idx(START, 0)
            for st in range(max_steps):
                s = self.step(s, step_count, T_true, R_true, Q_star, pi_star)
                step_count += 1
                
                # Check for success (reached goal with key)
                if (s // POS_S) == 1 and (s % POS_S) == GOAL:
                    succ += 1
                    steps_succ.append(st + 1)
                    break

        return self._compile_results("HRM Classic", episodes, succ, steps_succ)