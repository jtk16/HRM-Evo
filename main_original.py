"""
HRM + LeanRAG vs HRM Classic vs PPO (PyTorch, CUDA-enabled, Enhanced)
Key–Door–Goal gridworld with slip. Includes:
  - Environment + ground-truth VI
  - HRM+LeanRAG with adaptive structured retrieval + MLP decoder
  - HRM Classic (faithful two-timescale; no retrieval)
  - PPO (actor-critic; clipped; GAE)
  - Comprehensive metrics, CSV dump, and new visualizations.

Run:
  python sim_hrm_leanrag_ppo.py --mode ultra   # fast sanity run (default)
  python sim_hrm_leanrag_ppo.py --mode lite    # medium
  python sim_hrm_leanrag_ppo.py --mode full    # heavier
"""

import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import networkx as nx
import warnings

# Suppress specific matplotlib warning
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")


# -------------------- Environment and Utilities --------------------

H, W = 7, 7
POS_S = H * W
A = 4  # up, right, down, left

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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_p(r, c): return r * W + c
def to_rc(p): return divmod(p, W)
def idx(pos, has_key): return pos + POS_S * int(has_key)

def is_valid(r, c):
    return 0 <= r < H and 0 <= c < W and to_p(r,c) not in WALLS

def move(p, a):
    r, c = to_rc(p)
    if a == 0: nr, nc = r-1, c
    elif a == 1: nr, nc = r, c+1
    elif a == 2: nr, nc = r+1, c
    else: nr, nc = r, c-1
    return to_p(nr, nc) if is_valid(nr, nc) else p

ORTH = {0:[1,3], 1:[0,2], 2:[1,3], 3:[0,2]}

def build_T_R():
    T = torch.zeros((S, A, S), device=DEVICE)
    R = torch.zeros((S, A, S), device=DEVICE)
    for pos in range(POS_S):
        for hk_val in [0, 1]:
            s = idx(pos, hk_val)
            for a in range(A):
                if pos == GOAL and hk_val == 1:
                    T[s, a, s] = 1.0; R[s, a, s] = 0.0
                    continue

                intended_pos = move(pos, a)
                transitions = [(intended_pos, 0.8), (pos, 0.1)]
                for ortho_a in ORTH[a]:
                    transitions.append((move(pos, ortho_a), 0.05))

                next_state_probs = {}
                for next_pos, prob in transitions:
                    final_pos = pos if next_pos == DOOR and hk_val == 0 else next_pos
                    next_state_probs[final_pos] = next_state_probs.get(final_pos, 0.0) + prob

                for final_pos, prob in next_state_probs.items():
                    next_hk = hk_val or (final_pos == KEY)
                    s2 = idx(final_pos, next_hk)
                    T[s, a, s2] += prob
                    reward = -0.01
                    if final_pos in HAZARDS: reward -= 0.2
                    if final_pos == GOAL and next_hk: reward += 1.0
                    R[s, a, s2] = reward
    return T, R

def value_iteration(T, R, gamma=GAMMA, eps=1e-9, max_iter=200):
    V = torch.zeros(S, device=DEVICE)
    for i in range(max_iter):
        V_old = V.clone()
        Q = torch.einsum('sat,sat->sa', T, R + gamma * V[None, None, :])
        V = Q.max(dim=1)[0]
        if (V - V_old).abs().max() < eps:
            print(f"VI converged in {i+1} iterations.")
            break
    pi = Q.argmax(dim=1)
    return V, pi, Q

def total_variation(p, q):
    return 0.5 * (p - q).abs().sum()

def expected_calibration_error(probs, labels, n_bins=10):
    confidences = probs.max(dim=-1)[0]
    accuracies = (probs.argmax(dim=-1) == labels).float()
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=DEVICE)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        if in_bin.any():
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += in_bin.float().mean() * (avg_confidence - avg_accuracy).abs()
    return ece.item()

# -------------------- Visualizations --------------------

def visualize_decoder_dist(T_true, agent, s_idx, filename="decoder_visualization.png"):
    """Generates a side-by-side plot of true vs. decoded next-state distributions."""
    fig, axes = plt.subplots(A, 2, figsize=(8, 12), constrained_layout=True)
    pos_s, has_key_s = to_rc(s_idx % POS_S), s_idx // POS_S
    fig.suptitle(f'Decoder vs. True Transitions from State {s_idx} (pos=({pos_s[0]},{pos_s[1]}), key={bool(has_key_s)})', fontsize=16)

    action_map = {0: 'Up', 1: 'Right', 2: 'Down', 3: 'Left'}
    z_s = agent.Z[s_idx]

    for a in range(A):
        # True Distribution
        true_probs = T_true[s_idx, a].cpu().numpy().reshape(2, H, W)
        ax_true = axes[a, 0]
        im_true = ax_true.imshow(true_probs[has_key_s], cmap='viridis', vmin=0, vmax=1)
        ax_true.set_title(f'True T(s\'|s, a={action_map[a]})')
        ax_true.set_xticks([]); ax_true.set_yticks([])

        # Decoded Distribution
        decoded_probs, _ = agent._dec(z_s.unsqueeze(0), a)
        decoded_probs = decoded_probs.squeeze(0).cpu().detach().numpy().reshape(2, H, W)
        ax_dec = axes[a, 1]
        im_dec = ax_dec.imshow(decoded_probs[has_key_s], cmap='viridis', vmin=0, vmax=1)
        ax_dec.set_title(f'Decoded P(s\'|s, a={action_map[a]})')
        ax_dec.set_xticks([]); ax_dec.set_yticks([])

    fig.colorbar(im_true, ax=axes.ravel().tolist(), shrink=0.6, orientation='horizontal', location='bottom')
    plt.savefig(filename)
    plt.close(fig)
    print(f"Saved decoder visualization to {filename}")

def visualize_thought_graph(mask, s_anchor, filename="thought_graph.png"):
    """Visualizes the retrieved subgraph on the grid."""
    G = nx.Graph()
    grid_nodes = np.where(mask.cpu().numpy().reshape(2, H, W)[s_anchor // POS_S] > 0.5)
    node_positions = {}

    for r, c in zip(*grid_nodes):
        p = to_p(r, c)
        G.add_node(p)
        node_positions[p] = (c, -r) # Invert r for standard matrix layout

    anchor_pos = s_anchor % POS_S
    colors = []
    for node in G.nodes():
        if node == anchor_pos: colors.append('red')
        elif node == KEY: colors.append('gold')
        elif node == DOOR: colors.append('brown')
        elif node == GOAL: colors.append('green')
        elif node in HAZARDS: colors.append('orange')
        else: colors.append('lightblue')

    plt.figure(figsize=(8, 8))
    nx.draw(G, pos=node_positions, with_labels=False, node_color=colors, node_size=250, width=0.5)

    # Draw walls for context
    for r in range(H):
        for c in range(W):
            if to_p(r,c) in WALLS:
                plt.gca().add_patch(plt.Rectangle((c-0.5, -r-0.5), 1, 1, facecolor='gray', edgecolor='black'))

    plt.title(f"Retrieved Subgraph (Anchor: {to_rc(anchor_pos)})")
    plt.axis('equal')
    plt.savefig(filename)
    plt.close()
    print(f"Saved thought graph visualization to {filename}")

# -------------------- Agents --------------------

class HRMLeanRAG(nn.Module):
    """One-step low-level, EMA high-level, adaptive subgraph VI, MLP decoder."""
    def __init__(self, S_, A_, d=24, h_period=3, lr=0.01):
        super().__init__()
        self.S, self.A, self.d = S_, A_, d
        self.h_period = h_period

        self.counts = torch.ones((S_, A_, S_), device=DEVICE) * 0.5
        self.P_hat = self.counts / self.counts.sum(dim=2, keepdims=True)

        self.Z = nn.Parameter(torch.randn(S_, d, device=DEVICE) * 0.25)

        self.decoder = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(),
            nn.Linear(32, S_)
        ).to(DEVICE)

        self.k_inner = 4
        self.A_L = nn.Parameter(torch.randn(d, d, device=DEVICE) * 0.1)
        self.B_L = nn.Parameter(torch.randn(d, d, device=DEVICE) * 0.1)
        self.C_L = nn.Parameter(torch.randn(d, d, device=DEVICE) * 0.1)
        self.b_L = nn.Parameter(torch.zeros(d, device=DEVICE))
        self.U_act = nn.Parameter(torch.randn(A_, d, device=DEVICE) * 0.06)

        self.hH = torch.zeros(d, device=DEVICE)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        self._Vhat = None; self._ctr = 0; self._stride = 6
        self.logs = self._init_logs()

    def _init_logs(self):
        return {k: [] for k in ["regret", "match", "sub_sizes", "plan_diff", "cover2",
                                "tvd_model", "tvd_dec", "nll", "brier", "ece",
                                "v_error", "hH_norm", "hL_norm"]}

    def _VI(self, T, R, it=60): return value_iteration(T, R, max_iter=it)

    def _get_Vhat(self, R):
        with torch.no_grad():
            if self._Vhat is None or self._ctr % self._stride == 0:
                self._Vhat,_,_ = self._VI(self.P_hat, R, it=60)
            self._ctr += 1
        return self._Vhat

    def _dec(self, z, a):
        # In a real multi-action scenario, this would be more complex
        logits = self.decoder(z)
        return F.softmax(logits, dim=-1), None # Placeholder for hidden state

    def step(self, s, step_idx, T_true, R_true, Q_star, pi_star, visualize=False):
        self.train()
        s_idx = int(s)

        # High-level update
        if step_idx % self.h_period == 0:
            with torch.no_grad():
                Vh = self._get_Vhat(R_true)
                anchor = Vh.argmax().item()
                mask = self.build_adaptive_mask(anchor, 8, 20)
                idxs = mask.nonzero().squeeze(-1)
                agg = self.Z[idxs].mean(dim=0) if len(idxs) > 0 else torch.zeros_like(self.hH)
                self.hH.data = 0.9 * self.hH.data + 0.1 * agg
                self.hH.data = F.normalize(self.hH.data, p=2, dim=0)

        # Retrieval and Masked VI
        with torch.no_grad():
            Vh = self._get_Vhat(R_true)
            anchor = Vh.argmax().item()
            mask = self.build_adaptive_mask(anchor, 8, 20)
            self.logs["sub_sizes"].append(mask.sum().item())

            if visualize: # Generate visualizations on the first valid step
                visualize_decoder_dist(T_true, self, s_idx, filename=f"decoder_s{s_idx}_step{step_idx}.png")
                visualize_thought_graph(mask, anchor, filename=f"graph_anchor{anchor}_step{step_idx}.png")

            Pm = self.P_hat * mask[None, None, :]
            Pm = Pm / (Pm.sum(dim=2, keepdims=True) + 1e-9)
            _, pi_sub, Q_sub = self._VI(Pm, R_true, it=60)
            _, pi_glb, _   = self._VI(self.P_hat, R_true, it=60)
            self.logs["plan_diff"].append(int(pi_sub[s_idx] != pi_glb[s_idx]))

        # Low-level rollout
        with torch.no_grad():
            agg = self.Z[mask.nonzero().squeeze(-1)].mean(dim=0)
            x_in = F.normalize(self.Z[s_idx] + agg, p=2, dim=0)
        h = torch.zeros(self.d, device=DEVICE, requires_grad=True)
        h_no_grad = h.detach().clone()
        for _ in range(self.k_inner):
            pre = self.A_L @ h_no_grad + self.B_L @ self.hH + self.C_L @ x_in + self.b_L
            h_no_grad = 0.8 * h_no_grad + 0.2 * torch.tanh(pre)

        logits = Q_sub[s_idx].detach() + self.U_act @ h_no_grad
        probs = F.softmax(logits, dim=0)
        a = torch.multinomial(probs, 1).item()

        # Decoder prediction and loss calculation
        p_dec, _ = self._dec(self.Z[s_idx].unsqueeze(0), a)
        p_dec = p_dec.squeeze(0)

        # Sample next state and compute losses
        sp = torch.multinomial(T_true[s_idx, a], 1).item()
        y = torch.zeros_like(p_dec); y[sp] = 1.0

        # Decoder cross-entropy loss
        decoder_loss = F.cross_entropy(p_dec.unsqueeze(0), torch.tensor([sp], device=DEVICE))

        # Planner one-step loss using policy gradient logic
        # Here we use the ground-truth Q-value as the reward signal for the one-step update
        pg_loss = -F.log_softmax(logits, dim=0)[a] * (Q_star[s_idx, a] - Q_star[s_idx].mean()).detach()

        total_loss = decoder_loss + pg_loss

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

    def _log_metrics(self, s, a, sp, T_true, Q_star, pi_star, p_dec, hL):
        self.logs["regret"].append((Q_star[s, pi_star[s]] - Q_star[s, a]).item())
        self.logs["match"].append(int(a == pi_star[s]))
        self.logs["tvd_model"].append(total_variation(self.P_hat[s, a], T_true[s, a]).item())
        self.logs["tvd_dec"].append(total_variation(p_dec, T_true[s, a]).item())
        self.logs["nll"].append(-torch.log(p_dec[sp] + 1e-9).item())
        self.logs["brier"].append(((p_dec - F.one_hot(torch.tensor(sp, device=DEVICE), S))**2).sum().item())
        self.logs["ece"].append(expected_calibration_error(p_dec.unsqueeze(0), torch.tensor([sp], device=DEVICE)))
        self.logs["v_error"].append((self._get_Vhat(T_true) - V_star).norm().item())
        self.logs["hH_norm"].append(self.hH.norm().item())
        self.logs["hL_norm"].append(hL.norm().item())

    def build_adaptive_mask(self, anchor, Kmin, Kmax, iters=6):
        with torch.no_grad():
            maxP = self.P_hat.max(dim=1)[0]
            tau_lo, tau_hi = 0.0, maxP.max().item()

            for _ in range(iters):
                tau = 0.5 * (tau_lo + tau_hi)
                adj = (maxP >= tau).float()

                vis = torch.zeros(self.S, device=DEVICE)
                vis[anchor] = 1.0
                frontier = torch.tensor([anchor], device=DEVICE)

                for _ in range(2): # 2-hop expansion
                    if len(frontier) == 0: break
                    neighbors = adj[frontier].nonzero()[:, 1]
                    new_nodes = neighbors[vis[neighbors] == 0].unique()
                    vis[new_nodes] = 1.0
                    frontier = new_nodes

                if vis.sum() < Kmin: tau_hi = tau
                elif vis.sum() > Kmax: tau_lo = tau
                else: break
        return vis

    def run(self, episodes, max_steps, T_true, R_true, Q_star, pi_star):
        succ=0; steps_succ=[]
        step_count = 0
        for ep in range(episodes):
            s = idx(START, 0)
            for st in range(max_steps):
                visualize_now = ep == 0 and st == 5  # Visualize once early in training
                s = self.step(s, step_count, T_true, R_true, Q_star, pi_star, visualize=visualize_now)
                step_count += 1
                if (s // POS_S) == 1 and (s % POS_S) == GOAL:
                    succ += 1; steps_succ.append(st+1); break

        # Final visualization from a specific interesting state (e.g., near the door)
        final_vis_state = idx(to_p(3,2), 1) # Has key, next to door
        self.step(final_vis_state, -1, T_true, R_true, Q_star, pi_star, visualize=True)

        return self._compile_results(episodes, succ, steps_succ)

    def _compile_results(self, episodes, succ, steps_succ):
        results = {
            "agent": "HRM+LeanRAG", "episodes": episodes,
            "success_rate": succ/episodes if episodes > 0 else 0,
            "avg_steps_success": np.mean(steps_succ) if steps_succ else float("nan")
        }
        for key, value in self.logs.items():
            if value: results[f"mean_{key}"] = np.mean(value)
        results["steps_logged"] = len(self.logs["regret"])
        return results

class HRMClassic(nn.Module):
    def __init__(self, S_, A_, d=24, h_period=3, lr=0.01):
        super().__init__()
        self.S, self.A, self.d, self.h_period = S_, A_, d, h_period
        self.counts = torch.ones((S_, A_, S_), device=DEVICE) * 0.5
        self.P_hat = self.counts / self.counts.sum(dim=2, keepdims=True)
        self.Z = nn.Parameter(torch.randn(S_, d, device=DEVICE) * 0.25)

        self.k_inner = 4
        self.low_level_net = nn.RNNCell(d, d).to(DEVICE)
        self.high_level_net = nn.RNNCell(d, d).to(DEVICE)
        self.actor_head = nn.Linear(d, A_).to(DEVICE)

        self.hH = torch.zeros(1, d, device=DEVICE)

        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        self._Vhat=None; self._Qhat=None; self._ctr=0; self._stride=6
        self.logs = {k: [] for k in ["regret", "match", "v_error", "hH_norm", "hL_norm"]}

    def _VI(self, T, R, it=60): return value_iteration(T, R, max_iter=it)
    def _get_Vhat(self, R):
        with torch.no_grad():
            if self._Vhat is None or self._ctr % self._stride == 0:
                self._Vhat,_,self._Qhat = self._VI(self.P_hat, R, it=60)
            self._ctr += 1
        return self._Vhat, self._Qhat

    def step(self, s, step_idx, T_true, R_true, Q_star, pi_star):
        self.train()
        s_idx = int(s)

        # High-level update
        if step_idx % self.h_period == 0:
            with torch.no_grad():
                Vh, _ = self._get_Vhat(R_true)
                top_k_indices = torch.topk(Vh, 10).indices
                agg = self.Z[top_k_indices].mean(dim=0, keepdim=True)
                self.hH = self.high_level_net(agg, self.hH)

        # Low-level update
        x = self.Z[s_idx].unsqueeze(0)
        hL = self.hH.clone() # Start with high-level state
        for _ in range(self.k_inner):
            hL = self.low_level_net(x, hL)

        # Action selection and loss
        _, Q_glb = self._get_Vhat(R_true)
        logits = Q_glb[s_idx].detach() + self.actor_head(hL).squeeze(0)
        probs = F.softmax(logits, dim=0)
        dist = Categorical(probs)
        a = dist.sample()

        loss = -dist.log_prob(a) * (Q_star[s_idx, a] - Q_star[s_idx].mean()).detach()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        a_item = a.item()
        sp = torch.multinomial(T_true[s_idx, a_item], 1).item()

        # Update world model
        self.counts[s_idx, a_item, sp] += 1.0
        self.P_hat[s_idx, a_item] = self.counts[s_idx, a_item] / self.counts[s_idx, a_item].sum()

        # Logging
        with torch.no_grad():
            self.logs["regret"].append((Q_star[s, pi_star[s]] - Q_star[s, a_item]).item())
            self.logs["match"].append(int(a_item == pi_star[s]))
            Vh, _ = self._get_Vhat(R_true)
            self.logs["v_error"].append((Vh - V_star).norm().item())
            self.logs["hH_norm"].append(self.hH.norm().item())
            self.logs["hL_norm"].append(hL.norm().item())

        return sp

    def run(self, episodes, max_steps, T_true, R_true, Q_star, pi_star):
        succ=0; steps_succ=[]
        step_count = 0
        for ep in range(episodes):
            s = idx(START, 0)
            for st in range(max_steps):
                s = self.step(s, step_count, T_true, R_true, Q_star, pi_star)
                step_count += 1
                if (s // POS_S) == 1 and (s % POS_S) == GOAL:
                    succ += 1; steps_succ.append(st+1); break

        results = {
            "agent": "HRM Classic", "episodes": episodes,
            "success_rate": succ/episodes,
            "avg_steps_success": np.mean(steps_succ) if steps_succ else float("nan")
        }
        for key, value in self.logs.items():
            if value: results[f"mean_{key}"] = np.mean(value)
        results["steps_logged"] = len(self.logs["regret"])
        return results

class PPO(nn.Module):
    def __init__(self, S_, A_, lr=1e-3, clip=0.2, ent=0.01, vf_coef=0.5, gamma=GAMMA, lam=0.95):
        super().__init__()
        self.actor = nn.Embedding(S_, A_).to(DEVICE)
        self.critic = nn.Embedding(S_, 1).to(DEVICE)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.clip, self.ent, self.vf_coef = clip, ent, vf_coef
        self.gamma, self.lam = gamma, lam
        self.logs = {k:[] for k in ["policy_loss", "value_loss", "entropy", "clip_frac", "v_error"]}

    def forward(self, s):
        logits = self.actor(s)
        value = self.critic(s)
        dist = Categorical(logits=logits)
        return dist, value

    def collect(self, T_true, R_true, num_steps):
        s = idx(START, 0)
        data = []
        for _ in range(num_steps):
            s_tensor = torch.tensor([s], device=DEVICE)
            with torch.no_grad():
                dist, value = self(s_tensor)
            a = dist.sample()
            log_prob = dist.log_prob(a)

            sp = torch.multinomial(T_true[s, a], 1).item()
            r = torch.einsum('t,t', T_true[s,a], R_true[s,a]).item()
            done = (sp // POS_S) == 1 and (sp % POS_S) == GOAL

            data.append((s, a.item(), r, done, log_prob.item(), value.item()))
            s = sp if not done else idx(START, 0)
        return data

    def update(self, data, epochs=4):
        states, actions, rewards, dones, log_probs_old, values_old = zip(*data)

        advantages = torch.zeros(len(rewards), device=DEVICE)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_values = 0
            else:
                next_non_terminal = 1.0 - dones[t+1]
                next_values = values_old[t+1]

            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values_old[t]
            advantages[t] = last_gae = delta + self.gamma * self.lam * next_non_terminal * last_gae

        returns = advantages + torch.tensor(values_old, device=DEVICE)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        s_batch = torch.tensor([d[0] for d in data], device=DEVICE)
        a_batch = torch.tensor([d[1] for d in data], device=DEVICE)
        logp_old_batch = torch.tensor([d[4] for d in data], device=DEVICE)

        for _ in range(epochs):
            dist, value = self(s_batch)
            log_prob = dist.log_prob(a_batch)
            entropy = dist.entropy().mean()

            ratio = torch.exp(log_prob - logp_old_batch)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(value.squeeze(), returns)

            loss = policy_loss - self.ent * entropy + self.vf_coef * value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                clip_frac = (torch.abs(ratio - 1.0) > self.clip).float().mean().item()
                self.logs["clip_frac"].append(clip_frac)

        self.logs["policy_loss"].append(policy_loss.item())
        self.logs["value_loss"].append(value_loss.item())
        self.logs["entropy"].append(entropy.item())

    def evaluate(self, T_true, episodes, max_steps, Q_star, pi_star):
        success=0; steps_succ=[]; regrets=[]; matches=[]
        for _ in range(episodes):
            s = idx(START, 0)
            for t in range(max_steps):
                with torch.no_grad():
                    dist, _ = self(torch.tensor([s], device=DEVICE))
                a = dist.probs.argmax().item()

                regrets.append((Q_star[s,pi_star[s]] - Q_star[s,a]).item())
                matches.append(int(a==pi_star[s]))

                sp = torch.multinomial(T_true[s,a], 1).item()
                done = (sp//POS_S)==1 and (sp%POS_S)==GOAL
                s=sp
                if done:
                    success+=1; steps_succ.append(t+1); break

        with torch.no_grad():
            self.logs["v_error"].append((self.critic.weight.squeeze() - V_star).norm().item())

        return {
            "agent":"PPO", "episodes": episodes,
            "success_rate": success/episodes,
            "avg_steps_success": np.mean(steps_succ) if steps_succ else float("nan"),
            "avg_regret_per_step": np.mean(regrets),
            "action_match_rate": np.mean(matches),
            "steps_logged": len(regrets)
        }

# -------------------- Main experiment --------------------

def run_experiment(mode="ultra", seed=1234, out_csv="results.csv"):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Using device: {DEVICE}")

    global T_true, R_true, V_star, pi_star, Q_star
    T_true, R_true = build_T_R()
    V_star, pi_star, Q_star = value_iteration(T_true, R_true, max_iter=300)

    budgets = {
        "ultra": {"hrm_eps": 15, "hrm_steps": 50, "ppo_rounds": 8, "ppo_steps": 256},
        "lite":  {"hrm_eps": 30, "hrm_steps": 70, "ppo_rounds": 15, "ppo_steps": 512},
        "full":  {"hrm_eps": 50, "hrm_steps": 90, "ppo_rounds": 25, "ppo_steps": 1024}
    }
    b = budgets[mode]

    # HRM+LeanRAG
    print("\n--- Running HRM+LeanRAG ---")
    hrm_lr = HRMLeanRAG(S, A, d=32).to(DEVICE)
    res_hrm_lr = hrm_lr.run(b["hrm_eps"], b["hrm_steps"], T_true, R_true, Q_star, pi_star)

    # HRM Classic
    print("\n--- Running HRM Classic ---")
    hrm_classic = HRMClassic(S, A, d=32).to(DEVICE)
    res_hrm_classic = hrm_classic.run(b["hrm_eps"], b["hrm_steps"], T_true, R_true, Q_star, pi_star)

    # PPO
    print("\n--- Running PPO ---")
    ppo = PPO(S, A).to(DEVICE)
    for i in range(b["ppo_rounds"]):
        data = ppo.collect(T_true, R_true, num_steps=b["ppo_steps"])
        ppo.update(data)
        if (i+1) % 5 == 0: print(f"PPO training round {i+1}/{b['ppo_rounds']}...")
    res_ppo = ppo.evaluate(T_true, b["hrm_eps"], b["hrm_steps"], Q_star, pi_star)

    df = pd.DataFrame([res_hrm_lr, res_hrm_classic, res_ppo])
    df.to_csv(out_csv, index=False, float_format="%.4f")
    return df, out_csv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ultra","lite","full"], default="ultra")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=str, default="hrm_vs_ppo_results.csv")
    args = ap.parse_args()

    df, path = run_experiment(mode=args.mode, seed=args.seed, out_csv=args.out)

    print("\n--- Experiment Complete ---")
    print(df.round(4))
    print(f"\nResults saved to: {path}")