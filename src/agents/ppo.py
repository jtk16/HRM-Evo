"""
PPO Agent Implementation
Proximal Policy Optimization with actor-critic architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

from .base_agent import BaseAgent
from ..environment.gridworld import value_iteration, idx, START, GOAL, POS_S, GAMMA


class PPO(BaseAgent):
    """
    PPO: Proximal Policy Optimization with actor-critic architecture.
    
    Features:
    - Clipped surrogate objective
    - Generalized Advantage Estimation (GAE)
    - Tabular embeddings for state representation
    - Standard RL training loop with experience collection
    """
    
    def __init__(self, S_: int, A_: int, lr: float = 1e-3, clip: float = 0.2, 
                 ent: float = 0.01, vf_coef: float = 0.5, gamma: float = GAMMA, 
                 lam: float = 0.95, device: torch.device = None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        super().__init__(S_, A_, device)
        
        # Network components
        self.actor = nn.Embedding(S_, A_).to(device)
        self.critic = nn.Embedding(S_, 1).to(device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        
        # Hyperparameters
        self.clip = clip
        self.ent = ent
        self.vf_coef = vf_coef
        self.gamma = gamma
        self.lam = lam

    def _init_logs(self):
        """Initialize logging for PPO"""
        return {k: [] for k in ["policy_loss", "value_loss", "entropy", "clip_frac", "v_error"]}

    def forward(self, s):
        """
        Forward pass through actor-critic networks
        
        Args:
            s: State tensor
        
        Returns:
            dist: Categorical distribution over actions
            value: Value estimate
        """
        logits = self.actor(s)
        value = self.critic(s)
        dist = Categorical(logits=logits)
        return dist, value

    def collect(self, T_true: torch.Tensor, R_true: torch.Tensor, num_steps: int):
        """
        Collect experience data for PPO update
        
        Args:
            T_true: True transition dynamics
            R_true: True rewards
            num_steps: Number of steps to collect
        
        Returns:
            List of experience tuples
        """
        s = idx(START, 0)
        data = []
        
        for _ in range(num_steps):
            s_tensor = torch.tensor([s], device=self.device)
            
            with torch.no_grad():
                dist, value = self(s_tensor)
            
            a = dist.sample()
            log_prob = dist.log_prob(a)

            # Sample next state and compute reward
            sp = torch.multinomial(T_true[s, a], 1).item()
            r = R_true[s, a, sp].item()
            done = (sp // POS_S) == 1 and (sp % POS_S) == GOAL

            data.append((s, a.item(), r, done, log_prob.item(), value.item()))
            s = sp if not done else idx(START, 0)
        
        return data

    def update(self, data: list, epochs: int = 4):
        """
        Update PPO policy using collected experience
        
        Args:
            data: List of experience tuples
            epochs: Number of update epochs
        """
        states, actions, rewards, dones, log_probs_old, values_old = zip(*data)

        # Compute advantages using GAE
        advantages = torch.zeros(len(rewards), device=self.device)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_values = 0
            else:
                next_non_terminal = 1.0 - dones[t + 1]
                next_values = values_old[t + 1]

            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values_old[t]
            advantages[t] = last_gae = delta + self.gamma * self.lam * next_non_terminal * last_gae

        returns = advantages + torch.tensor(values_old, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Prepare batch tensors
        s_batch = torch.tensor([d[0] for d in data], device=self.device)
        a_batch = torch.tensor([d[1] for d in data], device=self.device)
        logp_old_batch = torch.tensor([d[4] for d in data], device=self.device)

        # PPO update loop
        for _ in range(epochs):
            dist, value = self(s_batch)
            log_prob = dist.log_prob(a_batch)
            entropy = dist.entropy().mean()

            # PPO clipped objective
            ratio = torch.exp(log_prob - logp_old_batch)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value function loss
            value_loss = F.mse_loss(value.squeeze(), returns)

            # Combined loss
            loss = policy_loss - self.ent * entropy + self.vf_coef * value_loss

            # Optimization step
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Log clipping fraction
            with torch.no_grad():
                clip_frac = (torch.abs(ratio - 1.0) > self.clip).float().mean().item()
                self.logs["clip_frac"].append(clip_frac)

        # Log final losses
        self.logs["policy_loss"].append(policy_loss.item())
        self.logs["value_loss"].append(value_loss.item())
        self.logs["entropy"].append(entropy.item())

    def evaluate(self, T_true: torch.Tensor, episodes: int, max_steps: int, 
                Q_star: torch.Tensor, pi_star: torch.Tensor):
        """
        Evaluate PPO policy performance
        
        Args:
            T_true: True transition dynamics
            episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode
            Q_star: Optimal Q-function
            pi_star: Optimal policy
        
        Returns:
            Results dictionary
        """
        success = 0
        steps_succ = []
        regrets = []
        matches = []
        
        for _ in range(episodes):
            s = idx(START, 0)
            for t in range(max_steps):
                with torch.no_grad():
                    dist, _ = self(torch.tensor([s], device=self.device))
                a = dist.probs.argmax().item()

                # Log performance metrics
                regrets.append((Q_star[s, pi_star[s]] - Q_star[s, a]).item())
                matches.append(int(a == pi_star[s]))

                # Take step
                sp = torch.multinomial(T_true[s, a], 1).item()
                done = (sp // POS_S) == 1 and (sp % POS_S) == GOAL
                s = sp
                
                if done:
                    success += 1
                    steps_succ.append(t + 1)
                    break

        # Log value error (placeholder - needs proper V_star)
        with torch.no_grad():
            self.logs["v_error"].append(0.0)  # Placeholder

        return {
            "agent": "PPO",
            "episodes": episodes,
            "success_rate": success / episodes,
            "avg_steps_success": np.mean(steps_succ) if steps_succ else float("nan"),
            "avg_regret_per_step": np.mean(regrets),
            "action_match_rate": np.mean(matches),
            "steps_logged": len(regrets)
        }


    def step(self, s: int, step_idx: int, T_true: torch.Tensor, R_true: torch.Tensor,
             Q_star: torch.Tensor, pi_star: torch.Tensor, **kwargs) -> int:
        """
        PPO doesn't use step-by-step updates - this is for interface compatibility
        """
        raise NotImplementedError("PPO uses batch updates via collect() and update()")

    def run(self, episodes: int, max_steps: int, T_true: torch.Tensor, 
            R_true: torch.Tensor, Q_star: torch.Tensor, pi_star: torch.Tensor):
        """
        Run PPO training and evaluation
        
        Args:
            episodes: Number of episodes for evaluation
            max_steps: Maximum steps per episode
            T_true: True transition dynamics
            R_true: True rewards
            Q_star: Optimal Q-function
            pi_star: Optimal policy
        
        Returns:
            Results dictionary with performance metrics
        """
        # PPO training is handled externally in experiment runner
        # This method just performs evaluation
        return self.evaluate(T_true, episodes, max_steps, Q_star, pi_star)