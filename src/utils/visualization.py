"""
Visualization utilities for HRM-Evo project
"""

import torch
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agents.hrm_leanrag import HRMLeanRAG

# Import environment constants
from ..environment.gridworld import H, W, POS_S, WALLS, HAZARDS, KEY, DOOR, GOAL, to_rc, to_p


def visualize_decoder_dist(T_true: torch.Tensor, agent: 'HRMLeanRAG', s_idx: int, 
                          filename: str = "decoder_visualization.png"):
    """
    Generate side-by-side plot of true vs decoded next-state distributions.
    
    Args:
        T_true: True transition tensor
        agent: HRMLeanRAG agent with decoder
        s_idx: State index to visualize
        filename: Output filename
    """
    fig, axes = plt.subplots(4, 2, figsize=(8, 12), constrained_layout=True)
    pos_s, has_key_s = to_rc(s_idx % POS_S), s_idx // POS_S
    fig.suptitle(f'Decoder vs. True Transitions from State {s_idx} (pos=({pos_s[0]},{pos_s[1]}), key={bool(has_key_s)})', 
                 fontsize=16)

    action_map = {0: 'Up', 1: 'Right', 2: 'Down', 3: 'Left'}
    z_s = agent.Z[s_idx]

    for a in range(4):  # 4 actions
        # True Distribution
        true_probs = T_true[s_idx, a].cpu().numpy().reshape(2, H, W)
        ax_true = axes[a, 0]
        im_true = ax_true.imshow(true_probs[has_key_s], cmap='viridis', vmin=0, vmax=1)
        ax_true.set_title(f'True T(s\'|s, a={action_map[a]})')
        ax_true.set_xticks([])
        ax_true.set_yticks([])

        # Decoded Distribution
        with torch.no_grad():
            decoded_probs, _ = agent._dec(z_s.unsqueeze(0), a)
            decoded_probs = decoded_probs.squeeze(0).cpu().detach().numpy().reshape(2, H, W)
        ax_dec = axes[a, 1]
        im_dec = ax_dec.imshow(decoded_probs[has_key_s], cmap='viridis', vmin=0, vmax=1)
        ax_dec.set_title(f'Decoded P(s\'|s, a={action_map[a]})')
        ax_dec.set_xticks([])
        ax_dec.set_yticks([])

    fig.colorbar(im_true, ax=axes.ravel().tolist(), shrink=0.6, 
                orientation='horizontal', location='bottom')
    plt.savefig(filename)
    plt.close(fig)
    print(f"Saved decoder visualization to {filename}")


def visualize_thought_graph(mask: torch.Tensor, s_anchor: int, 
                          filename: str = "thought_graph.png"):
    """
    Visualize the retrieved subgraph on the grid layout.
    
    Args:
        mask: Binary mask indicating retrieved states
        s_anchor: Anchor state for the subgraph
        filename: Output filename
    """
    G = nx.Graph()
    grid_nodes = np.where(mask.cpu().numpy().reshape(2, H, W)[s_anchor // POS_S] > 0.5)
    node_positions = {}

    # Add nodes and positions
    for r, c in zip(*grid_nodes):
        p = to_p(r, c)
        G.add_node(p)
        node_positions[p] = (c, -r)  # Invert r for standard matrix layout

    # Determine node colors
    anchor_pos = s_anchor % POS_S
    colors = []
    for node in G.nodes():
        if node == anchor_pos: 
            colors.append('red')
        elif node == KEY: 
            colors.append('gold')
        elif node == DOOR: 
            colors.append('brown')
        elif node == GOAL: 
            colors.append('green')
        elif node in HAZARDS: 
            colors.append('orange')
        else: 
            colors.append('lightblue')

    plt.figure(figsize=(8, 8))
    nx.draw(G, pos=node_positions, with_labels=False, node_color=colors, 
            node_size=250, width=0.5)

    # Draw walls for context
    for r in range(H):
        for c in range(W):
            if to_p(r, c) in WALLS:
                plt.gca().add_patch(
                    plt.Rectangle((c - 0.5, -r - 0.5), 1, 1, 
                                facecolor='gray', edgecolor='black')
                )

    plt.title(f"Retrieved Subgraph (Anchor: {to_rc(anchor_pos)})")
    plt.axis('equal')
    plt.savefig(filename)
    plt.close()
    print(f"Saved thought graph visualization to {filename}")


def plot_training_curves(results_dict: dict, filename: str = "training_curves.png"):
    """
    Plot training curves for multiple agents.
    
    Args:
        results_dict: Dictionary mapping agent names to results
        filename: Output filename
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.flatten()
    
    metrics = ['regret', 'match', 'tvd_model', 'tvd_dec']
    titles = ['Regret', 'Action Match Rate', 'Model TVD', 'Decoder TVD']
    
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[i]
        
        for agent_name, results in results_dict.items():
            if f'mean_{metric}' in results:
                # Plot as single point (mean over episode)
                ax.scatter([0], [results[f'mean_{metric}']], label=agent_name, s=100)
        
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.savefig(filename)
    plt.close()
    print(f"Saved training curves to {filename}")


def plot_value_function(V: torch.Tensor, title: str = "Value Function", 
                       filename: str = "value_function.png"):
    """
    Visualize value function on the grid.
    
    Args:
        V: Value function tensor (S,)
        title: Plot title
        filename: Output filename
    """
    # Reshape to grid format (2 key states, H, W)
    V_grid = V.cpu().numpy().reshape(2, H, W)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    
    # Plot for has_key=0 and has_key=1
    for has_key in [0, 1]:
        ax = axes[has_key]
        im = ax.imshow(V_grid[has_key], cmap='viridis')
        ax.set_title(f'{title} (Key={bool(has_key)})')
        
        # Mark special locations
        goal_r, goal_c = to_rc(GOAL)
        key_r, key_c = to_rc(KEY)
        door_r, door_c = to_rc(DOOR)
        
        ax.plot(goal_c, goal_r, 'r*', markersize=15, label='Goal')
        ax.plot(key_c, key_r, 'y*', markersize=15, label='Key')
        ax.plot(door_c, door_r, 'b*', markersize=15, label='Door')
        
        # Mark walls
        for wall in WALLS:
            wall_r, wall_c = to_rc(wall)
            ax.plot(wall_c, wall_r, 'ks', markersize=10)
        
        ax.set_xticks([])
        ax.set_yticks([])
        if has_key == 0:
            ax.legend()
        
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.savefig(filename)
    plt.close()
    print(f"Saved value function visualization to {filename}")