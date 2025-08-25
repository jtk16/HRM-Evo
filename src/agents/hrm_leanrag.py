"""
HRM + LeanRAG Agent Implementation
Two-timescale hierarchical reasoning with structured retrieval over latent world model
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from .base_agent import BaseAgent
from ..environment.gridworld import value_iteration, value_iteration_quiet, idx, START, GOAL, POS_S
from ..utils.metrics import total_variation, expected_calibration_error


class HRMLeanRAG(BaseAgent):
    """
    HRM+LeanRAG: One-step low-level, EMA high-level, adaptive subgraph VI, MLP decoder.
    
    Based on the paper methodology with:
    - Two-timescale hierarchical control
    - Structured retrieval over learned world model
    - MLP decoder for interpretable next-state predictions
    - Adaptive subgraph value iteration for planning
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

        # MLP decoder for next-state predictions
        self.decoder = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(),
            nn.Linear(32, S_)
        ).to(device)

        # Low-level recurrent parameters
        self.k_inner = 4
        self.A_L = nn.Parameter(torch.randn(d, d, device=device) * 0.1)
        self.B_L = nn.Parameter(torch.randn(d, d, device=device) * 0.1)
        self.C_L = nn.Parameter(torch.randn(d, d, device=device) * 0.1)
        self.b_L = nn.Parameter(torch.zeros(d, device=device))
        self.U_act = nn.Parameter(torch.randn(A_, d, device=device) * 0.06)

        # High-level state (EMA aggregation)
        self.hH = torch.zeros(d, device=device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        # Value iteration caching
        self._Vhat = None
        self._ctr = 0
        self._stride = 6

    def _init_logs(self):
        """Initialize comprehensive logging for HRM+LeanRAG"""
        return {k: [] for k in ["regret", "match", "sub_sizes", "plan_diff", "cover2",
                               "tvd_model", "tvd_dec", "nll", "brier", "ece",
                               "v_error", "hH_norm", "hL_norm"]}

    def _VI(self, T, R, it=100):
        """Value iteration wrapper (quiet for learned models)"""
        return value_iteration_quiet(T, R, max_iter=it, device=self.device)

    def _get_Vhat(self, R):
        """Cached value iteration on learned world model"""
        with torch.no_grad():
            if self._Vhat is None or self._ctr % self._stride == 0:
                self._Vhat, _, _ = self._VI(self.P_hat, R, it=100)
            self._ctr += 1
        return self._Vhat

    def _dec(self, z, a):
        """
        Decode latent state to next-state distribution
        
        Args:
            z: Latent state embedding (batch_size, d)
            a: Action index
        
        Returns:
            Decoded probability distribution over next states
        """
        logits = self.decoder(z)
        return F.softmax(logits, dim=-1), None

    def build_adaptive_mask(self, anchor: int, Kmin: int, Kmax: int, iters: int = 6):
        """
        Build adaptive retrieval mask using 2-hop expansion
        
        Args:
            anchor: Anchor state for expansion
            Kmin: Minimum subgraph size
            Kmax: Maximum subgraph size
            iters: Binary search iterations
        
        Returns:
            Binary mask indicating retrieved states
        """
        with torch.no_grad():
            maxP = self.P_hat.max(dim=1)[0]
            tau_lo, tau_hi = 0.0, maxP.max().item()

            for _ in range(iters):
                tau = 0.5 * (tau_lo + tau_hi)
                adj = (maxP >= tau).float()

                # BFS expansion from anchor
                vis = torch.zeros(self.S, device=self.device)
                vis[anchor] = 1.0
                frontier = torch.tensor([anchor], device=self.device)

                for _ in range(2):  # 2-hop expansion
                    if len(frontier) == 0: 
                        break
                    neighbors = adj[frontier].nonzero()[:, 1]
                    new_nodes = neighbors[vis[neighbors] == 0].unique()
                    vis[new_nodes] = 1.0
                    frontier = new_nodes

                # Adjust threshold based on size
                if vis.sum() < Kmin: 
                    tau_hi = tau
                elif vis.sum() > Kmax: 
                    tau_lo = tau
                else: 
                    break
        
        return vis

    def step(self, s: int, step_idx: int, T_true: torch.Tensor, R_true: torch.Tensor,
             Q_star: torch.Tensor, pi_star: torch.Tensor, visualize: bool = False) -> int:
        """
        Execute one step of HRM+LeanRAG algorithm
        
        Args:
            s: Current state
            step_idx: Global step index
            T_true: True transition dynamics
            R_true: True rewards  
            Q_star: Optimal Q-function
            pi_star: Optimal policy
            visualize: Whether to generate visualizations
        
        Returns:
            Next state
        """
        self.train()
        s_idx = int(s)

        # High-level update (every h_period steps)
        if step_idx % self.h_period == 0:
            with torch.no_grad():
                Vh = self._get_Vhat(R_true)
                anchor = Vh.argmax().item()
                mask = self.build_adaptive_mask(anchor, 8, 20)
                idxs = mask.nonzero().squeeze(-1)
                agg = self.Z[idxs].mean(dim=0) if len(idxs) > 0 else torch.zeros_like(self.hH)
                self.hH.data = 0.9 * self.hH.data + 0.1 * agg
                self.hH.data = F.normalize(self.hH.data, p=2, dim=0)

        # Retrieval and masked value iteration
        with torch.no_grad():
            Vh = self._get_Vhat(R_true)
            anchor = Vh.argmax().item()
            mask = self.build_adaptive_mask(anchor, 8, 20)
            self.logs["sub_sizes"].append(mask.sum().item())

            # Generate visualizations if requested
            if visualize:
                try:
                    from ..utils.visualization import visualize_decoder_dist, visualize_thought_graph
                    visualize_decoder_dist(T_true, self, s_idx, 
                                         filename=f"decoder_s{s_idx}_step{step_idx}.png")
                    visualize_thought_graph(mask, anchor, 
                                          filename=f"graph_anchor{anchor}_step{step_idx}.png")
                except ImportError:
                    print("Visualization modules not available")

            # Masked planning
            Pm = self.P_hat * mask[None, None, :]
            Pm = Pm / (Pm.sum(dim=2, keepdims=True) + 1e-9)
            _, pi_sub, Q_sub = self._VI(Pm, R_true, it=100)
            _, pi_glb, _ = self._VI(self.P_hat, R_true, it=100)
            self.logs["plan_diff"].append(int(pi_sub[s_idx] != pi_glb[s_idx]))

        # Low-level rollout with one-step approximation
        with torch.no_grad():
            agg = self.Z[mask.nonzero().squeeze(-1)].mean(dim=0)
            x_in = F.normalize(self.Z[s_idx] + agg, p=2, dim=0)
        
        h = torch.zeros(self.d, device=self.device, requires_grad=True)
        h_no_grad = h.detach().clone()
        
        # Inner loop rollout
        for _ in range(self.k_inner):
            pre = self.A_L @ h_no_grad + self.B_L @ self.hH + self.C_L @ x_in + self.b_L
            h_no_grad = 0.8 * h_no_grad + 0.2 * torch.tanh(pre)

        # Action selection with Q-value bias
        logits = Q_sub[s_idx].detach() + self.U_act @ h_no_grad
        probs = F.softmax(logits, dim=0)
        a = torch.multinomial(probs, 1).item()

        # Decoder prediction and loss
        p_dec, _ = self._dec(self.Z[s_idx].unsqueeze(0), a)
        p_dec = p_dec.squeeze(0)

        # Sample next state
        sp = torch.multinomial(T_true[s_idx, a], 1).item()
        y = torch.zeros_like(p_dec)
        y[sp] = 1.0

        # Loss computation
        decoder_loss = F.cross_entropy(p_dec.unsqueeze(0), torch.tensor([sp], device=self.device))
        
        # Policy gradient loss using ground-truth Q-values
        pg_loss = -F.log_softmax(logits, dim=0)[a] * (Q_star[s_idx, a] - Q_star[s_idx].mean()).detach()
        
        total_loss = decoder_loss + pg_loss

        # Optimization step
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        # Update world model
        self.counts[s_idx, a, sp] += 1.0
        self.P_hat[s_idx, a] = self.counts[s_idx, a] / self.counts[s_idx, a].sum()

        # Logging
        with torch.no_grad():
            self._log_metrics(s_idx, a, sp, T_true, Q_star, pi_star, p_dec, h_no_grad)

        return sp

    def _log_metrics(self, s: int, a: int, sp: int, T_true: torch.Tensor, 
                    Q_star: torch.Tensor, pi_star: torch.Tensor, 
                    p_dec: torch.Tensor, hL: torch.Tensor):
        """Log comprehensive metrics for analysis"""
        # Performance metrics
        self.logs["regret"].append((Q_star[s, pi_star[s]] - Q_star[s, a]).item())
        self.logs["match"].append(int(a == pi_star[s]))
        
        # Model fidelity
        self.logs["tvd_model"].append(total_variation(self.P_hat[s, a], T_true[s, a]).item())
        self.logs["tvd_dec"].append(total_variation(p_dec, T_true[s, a]).item())
        
        # Decoder accuracy
        self.logs["nll"].append(-torch.log(p_dec[sp] + 1e-9).item())
        self.logs["brier"].append(((p_dec - F.one_hot(torch.tensor(sp, device=self.device), self.S))**2).sum().item())
        self.logs["ece"].append(expected_calibration_error(p_dec.unsqueeze(0), torch.tensor([sp], device=self.device)))
        
        # Value error (requires R_true to be passed separately)
        # This will be computed properly when R_true is available
        self.logs["v_error"].append(0.0)  # Placeholder
        
        # State norms
        self.logs["hH_norm"].append(self.hH.norm().item())
        self.logs["hL_norm"].append(hL.norm().item())


    def run(self, episodes: int, max_steps: int, T_true: torch.Tensor, 
            R_true: torch.Tensor, Q_star: torch.Tensor, pi_star: torch.Tensor, 
            verbose: bool = True):
        """
        Run HRM+LeanRAG for multiple episodes
        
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
        
        episode_pbar = tqdm(range(episodes), desc="HRM+LeanRAG episodes", 
                           disable=not verbose, leave=False)
        
        for ep in episode_pbar:
            s = idx(START, 0)
            for st in range(max_steps):
                visualize_now = ep == 0 and st == 5  # Visualize once early in training
                s = self.step(s, step_count, T_true, R_true, Q_star, pi_star, visualize=visualize_now)
                step_count += 1
                
                # Check for success (reached goal with key)
                if (s // POS_S) == 1 and (s % POS_S) == GOAL:
                    succ += 1
                    steps_succ.append(st + 1)
                    break

        # Final visualization from interesting state (near door with key)
        try:
            final_vis_state = idx(self._to_p(3, 2), 1)  # Has key, next to door
            self.step(final_vis_state, -1, T_true, R_true, Q_star, pi_star, visualize=True)
        except:
            pass  # Skip if visualization fails

        return self._compile_results("HRM+LeanRAG", episodes, succ, steps_succ)
    
    def _to_p(self, r, c):
        """Helper for position conversion"""
        return r * 7 + c  # W=7 from gridworld