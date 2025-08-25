"""
LeanRAG Exploration Dashboard
Interactive dashboard for watching LeanRAG agent's thought process
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button, Slider
from matplotlib.animation import FuncAnimation
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from ..agents.hrm_leanrag import HRMLeanRAG
from ..environment.gridworld import KeyDoorGridworld, build_T_R, value_iteration, H, W, POS_S
from ..environment.gridworld import WALLS, HAZARDS, KEY, DOOR, GOAL, START, to_rc, to_p, idx


class LeanRAGExplorer:
    """
    Interactive dashboard for exploring LeanRAG agent's thought process.
    
    Features:
    - Step-by-step exploration visualization
    - Real-time subgraph retrieval display  
    - Decoder heatmap comparisons
    - Thought evolution tracking
    - Frame-by-frame navigation
    """
    
    def __init__(self, model_path: str = None, device: str = "auto"):
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu")
        
        # Initialize environment
        self.env = KeyDoorGridworld(device=self.device)
        self.T_true, self.R_true = build_T_R(device=self.device)
        self.V_star, self.pi_star, self.Q_star = value_iteration(
            self.T_true, self.R_true, device=self.device
        )
        
        # Load or create agent
        self.agent = None
        self.model_path = model_path
        if model_path and Path(model_path).exists():
            self._load_agent(model_path)
        else:
            self._create_fresh_agent()
        
        # Exploration history
        self.exploration_history = []
        self.current_frame = 0
        
        # UI components
        self.fig = None
        self.axes = None
        self.animation = None
        
    def _create_fresh_agent(self):
        """Create a fresh HRMLeanRAG agent"""
        self.agent = HRMLeanRAG(S_=98, A_=4, device=self.device)
        print("Created fresh LeanRAG agent")
    
    def _load_agent(self, model_path: str):
        """Load trained agent from checkpoint"""
        self.agent = HRMLeanRAG(S_=98, A_=4, device=self.device)
        metadata = self.agent.load_model(model_path)
        print(f"Loaded trained agent from {model_path}")
        print(f"Agent config: {metadata.get('config', {})}")
    
    def explore_single_step(self, state: int, step_idx: int, visualize: bool = True) -> Dict:
        """
        Execute a single exploration step and capture thought process.
        
        Args:
            state: Current state
            step_idx: Step index
            visualize: Whether to generate visualizations
            
        Returns:
            Dictionary containing step information
        """
        self.agent.eval()
        
        # Capture pre-step state
        pre_step_info = {
            'state': state,
            'step_idx': step_idx,
            'hH': self.agent.hH.clone().detach().cpu().numpy(),
            'Z': self.agent.Z.clone().detach().cpu().numpy()
        }
        
        # Execute step and capture intermediate states
        with torch.no_grad():
            # High-level processing
            if step_idx % self.agent.h_period == 0:
                Vh = self.agent._get_Vhat(self.R_true)
                anchor = Vh.argmax().item()
                mask = self.agent.build_adaptive_mask(anchor, 8, 20)
                pre_step_info['high_level_update'] = {
                    'anchor': anchor,
                    'mask': mask.cpu().numpy(),
                    'anchor_pos': to_rc(anchor % POS_S),
                    'subgraph_size': mask.sum().item()
                }
            else:
                # Use previous mask/anchor info
                Vh = self.agent._get_Vhat(self.R_true)
                anchor = Vh.argmax().item()
                mask = self.agent.build_adaptive_mask(anchor, 8, 20)
                pre_step_info['high_level_update'] = {
                    'anchor': anchor,
                    'mask': mask.cpu().numpy(),
                    'anchor_pos': to_rc(anchor % POS_S),
                    'subgraph_size': mask.sum().item()
                }
            
            # Masked planning
            Pm = self.agent.P_hat * mask[None, None, :]
            Pm = Pm / (Pm.sum(dim=2, keepdims=True) + 1e-9)
            _, pi_sub, Q_sub = self.agent._VI(Pm, self.R_true, it=100)
            _, pi_glb, _ = self.agent._VI(self.agent.P_hat, self.R_true, it=100)
            
            # Action selection first
            logits = Q_sub[state].detach()
            probs = torch.nn.functional.softmax(logits, dim=0)
            action = torch.multinomial(probs, 1).item()
            
            # Decoder prediction for the chosen action
            p_dec, _ = self.agent._dec(self.agent.Z[state].unsqueeze(0), action)
            p_dec = p_dec.squeeze(0)
            
            # Low-level processing
            agg = self.agent.Z[mask.nonzero().squeeze(-1)].mean(dim=0)
            x_in = torch.nn.functional.normalize(self.agent.Z[state] + agg, p=2, dim=0)
            
        # Store step information
        step_info = {
            **pre_step_info,
            'planning': {
                'subgraph_policy': pi_sub.cpu().numpy(),
                'global_policy': pi_glb.cpu().numpy(),
                'q_values': Q_sub.cpu().numpy(),
                'plan_differs': int(pi_sub[state] != pi_glb[state])
            },
            'decoder': {
                'predicted_dist': p_dec.cpu().detach().numpy(),
                'true_dist': self.T_true[state, action].cpu().numpy()
            },
            'action_selection': {
                'chosen_action': action,
                'action_probs': probs.cpu().numpy(),
                'optimal_action': self.pi_star[state].item()
            },
            'world_model': {
                'learned_dist': self.agent.P_hat[state, action].cpu().numpy(),
                'true_dist': self.T_true[state, action].cpu().numpy()
            }
        }
        
        return step_info
    
    def collect_exploration_sequence(self, num_steps: int = 50, start_state: Optional[int] = None):
        """
        Collect a sequence of exploration steps for visualization.
        
        Args:
            num_steps: Number of steps to collect
            start_state: Starting state (None for random)
        """
        if start_state is None:
            start_state = idx(START, 0)
        
        current_state = start_state
        self.exploration_history = []
        
        print(f"Collecting {num_steps} exploration steps...")
        
        for step in range(num_steps):
            step_info = self.explore_single_step(current_state, step)
            self.exploration_history.append(step_info)
            
            # Move to next state (sample from true dynamics)
            action = step_info['action_selection']['chosen_action']
            next_state = torch.multinomial(self.T_true[current_state, action], 1).item()
            current_state = next_state
            
            if step % 10 == 0:
                print(f"Step {step}/{num_steps}")
        
        print(f"Collected {len(self.exploration_history)} steps")
    
    def launch_dashboard(self, figsize: Tuple[int, int] = (16, 10)):
        """
        Launch the interactive dashboard.
        
        Args:
            figsize: Figure size
        """
        if not self.exploration_history:
            print("No exploration data available. Collecting sample sequence...")
            self.collect_exploration_sequence(50)
        
        # Create figure and subplots with improved layout
        self.fig = plt.figure(figsize=figsize)
        self.fig.patch.set_facecolor('white')
        gs = self.fig.add_gridspec(3, 4, height_ratios=[2.5, 2, 0.8], width_ratios=[2, 1.5, 1.2, 1.3])
        
        # Main grid view (larger)
        self.ax_grid = self.fig.add_subplot(gs[0, :2])
        
        # Subgraph view
        self.ax_subgraph = self.fig.add_subplot(gs[0, 2])
        
        # Decoder comparison (enhanced)
        self.ax_decoder = self.fig.add_subplot(gs[0, 3])
        
        # Thought evolution (wider)
        self.ax_thoughts = self.fig.add_subplot(gs[1, :2])
        
        # Action probabilities
        self.ax_actions = self.fig.add_subplot(gs[1, 2])
        
        # Model accuracy
        self.ax_accuracy = self.fig.add_subplot(gs[1, 3])
        
        # Control panel
        self.ax_controls = self.fig.add_subplot(gs[2, :])
        
        self._setup_controls()
        self._update_display(0)
        
        plt.tight_layout(pad=2.0)
        plt.show()
    
    def _setup_controls(self):
        """Setup dashboard controls"""
        self.ax_controls.axis('off')
        
        # Frame slider
        self.slider = Slider(
            plt.axes([0.1, 0.02, 0.6, 0.03]),
            'Frame', 0, len(self.exploration_history) - 1,
            valinit=0, valfmt='%d'
        )
        self.slider.on_changed(self._on_slider_change)
        
        # Control buttons
        self.btn_prev = Button(plt.axes([0.72, 0.02, 0.05, 0.03]), 'Prev')
        self.btn_next = Button(plt.axes([0.78, 0.02, 0.05, 0.03]), 'Next')
        self.btn_play = Button(plt.axes([0.84, 0.02, 0.05, 0.03]), 'Play')
        self.btn_save = Button(plt.axes([0.90, 0.02, 0.08, 0.03]), 'Save Seq')
        
        self.btn_prev.on_clicked(self._prev_frame)
        self.btn_next.on_clicked(self._next_frame)
        self.btn_play.on_clicked(self._toggle_animation)
        self.btn_save.on_clicked(self._save_sequence)
        
        self.playing = False
    
    def _update_display(self, frame_idx: int):
        """Update all dashboard panels for given frame"""
        if frame_idx >= len(self.exploration_history):
            return
        
        step_info = self.exploration_history[frame_idx]
        self.current_frame = frame_idx
        
        # Clear axes
        for ax in [self.ax_grid, self.ax_subgraph, self.ax_decoder, 
                  self.ax_thoughts, self.ax_actions, self.ax_accuracy]:
            ax.clear()
        
        # 1. Main grid with agent position and subgraph
        self._plot_main_grid(step_info)
        
        # 2. Subgraph detail view
        self._plot_subgraph_detail(step_info)
        
        # 3. Decoder comparison
        self._plot_decoder_comparison(step_info)
        
        # 4. Thought evolution
        self._plot_thought_evolution(step_info)
        
        # 5. Action probabilities
        self._plot_action_probabilities(step_info)
        
        # 6. Model accuracy metrics
        self._plot_model_accuracy(step_info)
        
        # Enhanced title with status info
        step_info = self.exploration_history[frame_idx]
        state = step_info['state']
        pos = state % POS_S
        has_key = state // POS_S
        pos_r, pos_c = to_rc(pos)
        
        title = f'LeanRAG Exploration Dashboard - Step {frame_idx}/{len(self.exploration_history)-1}\n'
        title += f'Position: ({pos_r},{pos_c}) | Key: {"✓" if has_key else "✗"}'
        
        if 'high_level_update' in step_info:
            subgraph_size = step_info['high_level_update']['subgraph_size']
            title += f' | Subgraph: {subgraph_size} nodes'
        
        if 'action_selection' in step_info:
            action = step_info['action_selection']['chosen_action']
            action_names = ['Up', 'Right', 'Down', 'Left']
            title += f' | Action: {action_names[action] if action < 4 else "?"}'
        
        self.fig.suptitle(title, fontsize=14, y=0.98)
        plt.draw()
    
    def _plot_main_grid(self, step_info: Dict):
        """Plot main grid with agent position and subgraph overlay"""
        # Draw grid
        grid = np.zeros((H, W))
        
        # Mark special locations
        for wall in WALLS:
            r, c = to_rc(wall)
            grid[r, c] = -1  # Walls
        
        for hazard in HAZARDS:
            r, c = to_rc(hazard)
            grid[r, c] = -0.5  # Hazards
        
        # Agent position
        state = step_info['state']
        pos = state % POS_S
        has_key = state // POS_S
        agent_r, agent_c = to_rc(pos)
        grid[agent_r, agent_c] = 1  # Agent
        
        # Subgraph overlay
        if 'high_level_update' in step_info:
            mask = step_info['high_level_update']['mask'].reshape(2, H, W)
            subgraph_mask = mask[has_key]
            grid = grid + 0.3 * subgraph_mask  # Overlay subgraph
        
        im = self.ax_grid.imshow(grid, cmap='RdYlBu', vmin=-1, vmax=1.5)
        
        # Mark special locations
        key_r, key_c = to_rc(KEY)
        door_r, door_c = to_rc(DOOR)  
        goal_r, goal_c = to_rc(GOAL)
        
        self.ax_grid.plot(key_c, key_r, 'y*', markersize=15, label='Key')
        self.ax_grid.plot(door_c, door_r, 'bs', markersize=10, label='Door')
        self.ax_grid.plot(goal_c, goal_r, 'g*', markersize=15, label='Goal')
        
        # Anchor point
        if 'high_level_update' in step_info:
            anchor_r, anchor_c = step_info['high_level_update']['anchor_pos']
            self.ax_grid.plot(anchor_c, anchor_r, 'ro', markersize=12, label='Anchor')
        
        self.ax_grid.set_title(f'Grid View (Key={bool(has_key)})')
        self.ax_grid.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        self.ax_grid.set_xticks([])
        self.ax_grid.set_yticks([])
    
    def _plot_subgraph_detail(self, step_info: Dict):
        """Plot detailed subgraph view"""
        if 'high_level_update' not in step_info:
            return
            
        mask = step_info['high_level_update']['mask']
        state = step_info['state']
        has_key = state // POS_S
        
        # Show retrieved subgraph
        subgraph = mask.reshape(2, H, W)[has_key]
        self.ax_subgraph.imshow(subgraph, cmap='Blues', vmin=0, vmax=1)
        
        # Mark locations
        agent_pos = state % POS_S
        agent_r, agent_c = to_rc(agent_pos)
        self.ax_subgraph.plot(agent_c, agent_r, 'ro', markersize=10, label='Agent')
        
        anchor_r, anchor_c = step_info['high_level_update']['anchor_pos']
        self.ax_subgraph.plot(anchor_c, anchor_r, 'ko', markersize=8, label='Anchor')
        
        size = step_info['high_level_update']['subgraph_size']
        self.ax_subgraph.set_title(f'Subgraph (Size: {size})')
        self.ax_subgraph.legend()
        self.ax_subgraph.set_xticks([])
        self.ax_subgraph.set_yticks([])
    
    def _plot_decoder_comparison(self, step_info: Dict):
        """Plot enhanced decoder vs true distribution comparison"""
        if 'decoder' not in step_info:
            return
            
        pred_dist = step_info['decoder']['predicted_dist']
        true_dist = step_info['decoder']['true_dist']
        
        state = step_info['state']
        has_key = state // POS_S
        action = step_info['action_selection']['chosen_action'] if 'action_selection' in step_info else 0
        
        # Reshape to grid  
        pred_grid = pred_dist.reshape(2, H, W)[has_key]
        true_grid = true_dist.reshape(2, H, W)[has_key]
        
        # Create combined visualization showing both predicted and true with overlay
        combined_grid = np.zeros((H, W, 3))  # RGB image
        
        # True distribution in blue channel
        combined_grid[:, :, 2] = true_grid / (true_grid.max() + 1e-8)
        
        # Predicted distribution in red channel
        combined_grid[:, :, 0] = pred_grid / (pred_grid.max() + 1e-8)
        
        # Green channel shows agreement (where both are high)
        agreement = np.minimum(pred_grid, true_grid)
        combined_grid[:, :, 1] = agreement / (agreement.max() + 1e-8)
        
        # Display combined image
        self.ax_decoder.imshow(combined_grid, alpha=0.8)
        
        # Add contour lines for clarity
        self.ax_decoder.contour(pred_grid, levels=3, colors='red', alpha=0.6, linewidths=1)
        self.ax_decoder.contour(true_grid, levels=3, colors='blue', alpha=0.6, linewidths=1)
        
        # Mark current position
        agent_pos = state % POS_S
        agent_r, agent_c = to_rc(agent_pos)
        self.ax_decoder.plot(agent_c, agent_r, 'yo', markersize=8, markeredgecolor='black', linewidth=2)
        
        # Calculate metrics
        tvd = 0.5 * np.abs(pred_dist - true_dist).sum()
        kl_div = np.sum(true_dist * np.log((true_dist + 1e-8) / (pred_dist + 1e-8)))
        kl_div = min(kl_div, 10)  # Cap for display
        
        # Enhanced title with action info
        action_names = ['↑', '→', '↓', '←']
        action_name = action_names[action] if action < 4 else '?'
        
        self.ax_decoder.set_title(f'Decoder vs True (Action: {action_name})\nTVD: {tvd:.3f} | KL: {kl_div:.2f}', 
                                 fontsize=10)
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], color='red', lw=2, label='Predicted'),
            plt.Line2D([0], [0], color='blue', lw=2, label='True'),
            plt.Line2D([0], [0], color='green', lw=2, label='Agreement'),
            plt.Line2D([0], [0], marker='o', color='yellow', lw=0, markersize=6, label='Agent')
        ]
        self.ax_decoder.legend(handles=legend_elements, loc='upper right', fontsize=8, 
                              bbox_to_anchor=(1, 1), framealpha=0.8)
        
        self.ax_decoder.set_xticks([])
        self.ax_decoder.set_yticks([])
        
        # Add grid for better readability
        self.ax_decoder.grid(True, alpha=0.2)
    
    def _plot_thought_evolution(self, step_info: Dict):
        """Plot thought vector evolution over time"""
        if len(self.exploration_history) < 2:
            return
            
        # Extract high-level state norms over time
        hH_norms = []
        steps = []
        
        for i, info in enumerate(self.exploration_history[:self.current_frame + 1]):
            if 'hH' in info:
                hH_norms.append(np.linalg.norm(info['hH']))
                steps.append(i)
        
        if hH_norms:
            self.ax_thoughts.plot(steps, hH_norms, 'b-', linewidth=2)
            self.ax_thoughts.axvline(self.current_frame, color='r', linestyle='--', alpha=0.7)
            
        self.ax_thoughts.set_title('High-level State Evolution')
        self.ax_thoughts.set_xlabel('Step')
        self.ax_thoughts.set_ylabel('||hH||')
        self.ax_thoughts.grid(True, alpha=0.3)
    
    def _plot_action_probabilities(self, step_info: Dict):
        """Plot action selection probabilities"""
        if 'action_selection' not in step_info:
            return
            
        probs = step_info['action_selection']['action_probs']
        chosen = step_info['action_selection']['chosen_action']
        optimal = step_info['action_selection']['optimal_action']
        
        actions = ['Up', 'Right', 'Down', 'Left']
        colors = ['red' if i == chosen else 'blue' for i in range(4)]
        
        bars = self.ax_actions.bar(actions, probs, color=colors, alpha=0.7)
        
        # Mark optimal action
        bars[optimal].set_edgecolor('green')
        bars[optimal].set_linewidth(3)
        
        self.ax_actions.set_title('Action Probabilities')
        self.ax_actions.set_ylabel('Probability')
        self.ax_actions.set_ylim(0, 1)
    
    def _plot_model_accuracy(self, step_info: Dict):
        """Plot world model accuracy metrics"""
        if 'world_model' not in step_info:
            return
            
        learned = step_info['world_model']['learned_dist']
        true = step_info['world_model']['true_dist']
        
        # TVD between learned and true model
        tvd = 0.5 * np.abs(learned - true).sum()
        
        # KL divergence
        kl = np.sum(true * np.log(true / (learned + 1e-8) + 1e-8))
        
        metrics = ['TVD', 'KL Div']
        values = [tvd, min(kl, 5)]  # Cap KL for display
        
        self.ax_accuracy.bar(metrics, values, color=['orange', 'purple'])
        self.ax_accuracy.set_title('Model Accuracy')
        self.ax_accuracy.set_ylabel('Distance')
    
    def _on_slider_change(self, val):
        """Handle slider change"""
        frame = int(val)
        self._update_display(frame)
    
    def _prev_frame(self, event):
        """Go to previous frame"""
        if self.current_frame > 0:
            new_frame = self.current_frame - 1
            self.slider.set_val(new_frame)
            self._update_display(new_frame)
    
    def _next_frame(self, event):
        """Go to next frame"""
        if self.current_frame < len(self.exploration_history) - 1:
            new_frame = self.current_frame + 1
            self.slider.set_val(new_frame)
            self._update_display(new_frame)
    
    def _toggle_animation(self, event):
        """Toggle animation playback"""
        if self.playing:
            if self.animation:
                self.animation.pause()
            self.playing = False
            self.btn_play.label.set_text('Play')
        else:
            self._start_animation()
            self.playing = True
            self.btn_play.label.set_text('Pause')
    
    def _start_animation(self):
        """Start animation playback"""
        def animate(frame):
            if frame < len(self.exploration_history):
                self.slider.set_val(frame)
                self._update_display(frame)
            return []
        
        self.animation = FuncAnimation(
            self.fig, animate, frames=len(self.exploration_history),
            interval=1000, blit=False, repeat=True
        )
    
    def _save_sequence(self, event):
        """Save exploration sequence to JSON"""
        filename = f"exploration_sequence_{len(self.exploration_history)}_steps.json"
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_history = []
        for step in self.exploration_history:
            serializable_step = self._make_json_serializable(step)
            serializable_history.append(serializable_step)
        
        with open(filename, 'w') as f:
            json.dump(serializable_history, f, indent=2)
        
        print(f"Saved exploration sequence to {filename}")
    
    def _make_json_serializable(self, obj):
        """Convert numpy arrays and other objects to JSON-serializable format"""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj


def main():
    """Demo the LeanRAG Explorer"""
    print("Launching LeanRAG Explorer Dashboard...")
    
    # Create explorer
    explorer = LeanRAGExplorer()
    
    # Collect exploration sequence
    explorer.collect_exploration_sequence(30)
    
    # Launch dashboard
    explorer.launch_dashboard()


if __name__ == "__main__":
    main()