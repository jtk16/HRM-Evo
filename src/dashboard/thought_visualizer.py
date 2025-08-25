"""
Thought Visualizer
Frame-by-frame visualization of LeanRAG agent's internal representations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from typing import Dict, List, Tuple, Optional

from ..agents.hrm_leanrag import HRMLeanRAG
from ..environment.gridworld import H, W, POS_S, to_rc, to_p


class ThoughtVisualizer:
    """
    Advanced visualization of LeanRAG agent's internal thought processes.
    
    Features:
    - Latent space embeddings (Z) visualization
    - High-level state (hH) evolution
    - Attention/retrieval patterns
    - Decoder activation maps
    - Subgraph connectivity analysis
    """
    
    def __init__(self, agent: HRMLeanRAG, exploration_data: List[Dict]):
        self.agent = agent
        self.exploration_data = exploration_data
        self.current_frame = 0
        
        # Precompute embeddings for speed
        self._precompute_embeddings()
        
        # UI components
        self.fig = None
        self.axes = None
    
    def _precompute_embeddings(self):
        """Precompute dimensionality reductions for latent spaces"""
        print("Precomputing embeddings...")
        
        # Extract all Z embeddings
        all_Z = []
        for step in self.exploration_data:
            if 'Z' in step:
                all_Z.append(step['Z'])
        
        if all_Z:
            # Stack all embeddings
            Z_matrix = np.stack(all_Z)  # (steps, states, dims)
            Z_flat = Z_matrix.reshape(-1, Z_matrix.shape[-1])  # (steps*states, dims)
            
            # Compute PCA and t-SNE
            self.pca = PCA(n_components=2)
            self.Z_pca = self.pca.fit_transform(Z_flat)
            
            # Only use subset for t-SNE (too slow for full dataset)
            if len(Z_flat) > 1000:
                indices = np.random.choice(len(Z_flat), 1000, replace=False)
                Z_subset = Z_flat[indices]
            else:
                Z_subset = Z_flat
                indices = np.arange(len(Z_flat))
            
            self.tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(Z_subset)-1))
            Z_tsne_subset = self.tsne.fit_transform(Z_subset)
            
            # Create full t-SNE by projecting remaining points
            self.Z_tsne = np.zeros((len(Z_flat), 2))
            self.Z_tsne[indices] = Z_tsne_subset
            
        print("Embedding precomputation complete")
    
    def launch_thought_viewer(self, figsize: Tuple[int, int] = (18, 12)):
        """
        Launch the thought visualization interface.
        
        Args:
            figsize: Figure size
        """
        # Create figure with subplots
        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(3, 4, height_ratios=[2, 2, 1])
        
        # Latent space views
        self.ax_pca = self.fig.add_subplot(gs[0, 0])
        self.ax_tsne = self.fig.add_subplot(gs[0, 1]) 
        
        # Embedding evolution
        self.ax_evolution = self.fig.add_subplot(gs[0, 2])
        
        # Decoder activations
        self.ax_decoder = self.fig.add_subplot(gs[0, 3])
        
        # High-level state tracking
        self.ax_highlevel = self.fig.add_subplot(gs[1, 0])
        
        # Retrieval patterns
        self.ax_retrieval = self.fig.add_subplot(gs[1, 1])
        
        # Similarity heatmap
        self.ax_similarity = self.fig.add_subplot(gs[1, 2])
        
        # Attention weights
        self.ax_attention = self.fig.add_subplot(gs[1, 3])
        
        # Controls
        self.ax_controls = self.fig.add_subplot(gs[2, :])
        
        self._setup_thought_controls()
        self._update_thought_display(0)
        
        plt.tight_layout()
        plt.show()
    
    def _setup_thought_controls(self):
        """Setup thought viewer controls"""
        self.ax_controls.axis('off')
        
        # Frame slider
        self.thought_slider = Slider(
            plt.axes([0.1, 0.02, 0.6, 0.03]),
            'Frame', 0, len(self.exploration_data) - 1,
            valinit=0, valfmt='%d'
        )
        self.thought_slider.on_changed(self._on_thought_slider_change)
        
        # Control buttons
        self.btn_thought_prev = Button(plt.axes([0.72, 0.02, 0.05, 0.03]), 'Prev')
        self.btn_thought_next = Button(plt.axes([0.78, 0.02, 0.05, 0.03]), 'Next')
        self.btn_export = Button(plt.axes([0.84, 0.02, 0.08, 0.03]), 'Export')
        self.btn_reset_view = Button(plt.axes([0.93, 0.02, 0.06, 0.03]), 'Reset')
        
        self.btn_thought_prev.on_clicked(self._prev_thought_frame)
        self.btn_thought_next.on_clicked(self._next_thought_frame)
        self.btn_export.on_clicked(self._export_thought_analysis)
        self.btn_reset_view.on_clicked(self._reset_view)
    
    def _update_thought_display(self, frame_idx: int):
        """Update all thought visualization panels"""
        if frame_idx >= len(self.exploration_data):
            return
        
        step_info = self.exploration_data[frame_idx]
        self.current_frame = frame_idx
        
        # Clear all axes
        for ax in [self.ax_pca, self.ax_tsne, self.ax_evolution, self.ax_decoder,
                  self.ax_highlevel, self.ax_retrieval, self.ax_similarity, self.ax_attention]:
            ax.clear()
        
        # 1. Latent space visualization (PCA)
        self._plot_latent_pca(step_info, frame_idx)
        
        # 2. Latent space visualization (t-SNE)  
        self._plot_latent_tsne(step_info, frame_idx)
        
        # 3. Embedding evolution over time
        self._plot_embedding_evolution(step_info, frame_idx)
        
        # 4. Decoder activation patterns
        self._plot_decoder_activations(step_info)
        
        # 5. High-level state dynamics
        self._plot_highlevel_dynamics(step_info, frame_idx)
        
        # 6. Retrieval pattern analysis
        self._plot_retrieval_patterns(step_info)
        
        # 7. State similarity heatmap
        self._plot_state_similarities(step_info)
        
        # 8. Attention/importance weights
        self._plot_attention_weights(step_info)
        
        self.fig.suptitle(f'Thought Analysis - Step {frame_idx}', fontsize=16)
        plt.draw()
    
    def _plot_latent_pca(self, step_info: Dict, frame_idx: int):
        """Plot PCA projection of latent embeddings"""
        if 'Z' not in step_info:
            return
        
        # Get current embeddings
        Z_current = step_info['Z']  # (states, dims)
        Z_pca_current = self.pca.transform(Z_current)
        
        # Color by state properties
        colors = []
        for s in range(len(Z_current)):
            pos = s % POS_S
            has_key = s // POS_S
            if pos == step_info['state'] % POS_S:
                colors.append('red')  # Current state
            elif has_key:
                colors.append('blue')  # States with key
            else:
                colors.append('gray')  # States without key
        
        scatter = self.ax_pca.scatter(Z_pca_current[:, 0], Z_pca_current[:, 1], 
                                     c=colors, alpha=0.6, s=30)
        
        # Highlight current state
        current_state = step_info['state']
        current_pca = Z_pca_current[current_state]
        self.ax_pca.scatter(current_pca[0], current_pca[1], c='red', s=100, 
                           marker='*', edgecolors='black', linewidths=2)
        
        self.ax_pca.set_title('Latent Space (PCA)')
        self.ax_pca.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.2f})')
        self.ax_pca.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.2f})')
        self.ax_pca.grid(True, alpha=0.3)
    
    def _plot_latent_tsne(self, step_info: Dict, frame_idx: int):
        """Plot t-SNE projection of latent embeddings"""
        if 'Z' not in step_info or not hasattr(self, 'Z_tsne'):
            return
        
        # Show subset of t-SNE projection
        start_idx = frame_idx * len(step_info['Z'])
        end_idx = start_idx + len(step_info['Z'])
        
        if end_idx <= len(self.Z_tsne):
            Z_tsne_current = self.Z_tsne[start_idx:end_idx]
            
            # Color by grid position
            colors = []
            for s in range(len(step_info['Z'])):
                pos = s % POS_S
                r, c = to_rc(pos)
                colors.append(r * W + c)  # Grid position encoding
            
            scatter = self.ax_tsne.scatter(Z_tsne_current[:, 0], Z_tsne_current[:, 1],
                                          c=colors, cmap='tab20', alpha=0.6, s=30)
            
            # Highlight current state
            current_state = step_info['state']
            if current_state < len(Z_tsne_current):
                current_tsne = Z_tsne_current[current_state]
                self.ax_tsne.scatter(current_tsne[0], current_tsne[1], c='red', s=100,
                                    marker='*', edgecolors='black', linewidths=2)
        
        self.ax_tsne.set_title('Latent Space (t-SNE)')
        self.ax_tsne.set_xlabel('t-SNE 1')
        self.ax_tsne.set_ylabel('t-SNE 2')
    
    def _plot_embedding_evolution(self, step_info: Dict, frame_idx: int):
        """Plot how specific embedding dimensions evolve over time"""
        if frame_idx < 5:  # Need some history
            return
        
        # Track evolution of current state's embedding
        current_state = step_info['state']
        
        history_steps = []
        embedding_norms = []
        
        for i in range(max(0, frame_idx - 20), frame_idx + 1):
            if i < len(self.exploration_data) and 'Z' in self.exploration_data[i]:
                Z = self.exploration_data[i]['Z']
                if current_state < len(Z):
                    history_steps.append(i)
                    embedding_norms.append(np.linalg.norm(Z[current_state]))
        
        if history_steps:
            self.ax_evolution.plot(history_steps, embedding_norms, 'b-', linewidth=2)
            self.ax_evolution.axvline(frame_idx, color='r', linestyle='--', alpha=0.7)
            
        self.ax_evolution.set_title(f'Embedding Evolution (State {current_state})')
        self.ax_evolution.set_xlabel('Step')
        self.ax_evolution.set_ylabel('||z||')
        self.ax_evolution.grid(True, alpha=0.3)
    
    def _plot_decoder_activations(self, step_info: Dict):
        """Plot decoder activation patterns"""
        if 'decoder' not in step_info:
            return
        
        pred_dist = step_info['decoder']['predicted_dist']
        state = step_info['state']
        has_key = state // POS_S
        
        # Reshape to grid
        activation_grid = pred_dist.reshape(2, H, W)[has_key]
        
        im = self.ax_decoder.imshow(activation_grid, cmap='viridis', vmin=0)
        self.ax_decoder.set_title('Decoder Activations')
        self.ax_decoder.set_xticks([])
        self.ax_decoder.set_yticks([])
        plt.colorbar(im, ax=self.ax_decoder, shrink=0.8)
    
    def _plot_highlevel_dynamics(self, step_info: Dict, frame_idx: int):
        """Plot high-level state dynamics"""
        if 'hH' not in step_info:
            return
        
        # Show hH components
        hH = step_info['hH']
        
        # Plot as heatmap
        hH_reshaped = hH.reshape(1, -1)  # Make 2D for imshow
        im = self.ax_highlevel.imshow(hH_reshaped, cmap='coolwarm', aspect='auto')
        
        self.ax_highlevel.set_title('High-level State (hH)')
        self.ax_highlevel.set_ylabel('Components')
        self.ax_highlevel.set_xticks([])
        plt.colorbar(im, ax=self.ax_highlevel, shrink=0.8)
    
    def _plot_retrieval_patterns(self, step_info: Dict):
        """Plot retrieval pattern analysis"""
        if 'high_level_update' not in step_info:
            return
        
        mask = step_info['high_level_update']['mask']
        
        # Analyze retrieval patterns
        state = step_info['state']
        has_key = state // POS_S
        
        retrieval_grid = mask.reshape(2, H, W)[has_key]
        
        im = self.ax_retrieval.imshow(retrieval_grid, cmap='Blues', vmin=0, vmax=1)
        
        # Mark anchor
        anchor_r, anchor_c = step_info['high_level_update']['anchor_pos']
        self.ax_retrieval.plot(anchor_c, anchor_r, 'ro', markersize=10)
        
        self.ax_retrieval.set_title('Retrieval Pattern')
        self.ax_retrieval.set_xticks([])
        self.ax_retrieval.set_yticks([])
        plt.colorbar(im, ax=self.ax_retrieval, shrink=0.8)
    
    def _plot_state_similarities(self, step_info: Dict):
        """Plot state similarity heatmap"""
        if 'Z' not in step_info:
            return
        
        Z = step_info['Z']
        
        # Compute cosine similarities (sample subset for speed)
        sample_size = min(20, len(Z))
        indices = np.random.choice(len(Z), sample_size, replace=False)
        Z_sample = Z[indices]
        
        # Cosine similarity matrix
        similarities = np.dot(Z_sample, Z_sample.T)
        norms = np.linalg.norm(Z_sample, axis=1)
        similarities = similarities / (norms[:, None] * norms[None, :])
        
        im = self.ax_similarity.imshow(similarities, cmap='coolwarm', vmin=-1, vmax=1)
        self.ax_similarity.set_title('State Similarities')
        self.ax_similarity.set_xlabel('State Index')
        self.ax_similarity.set_ylabel('State Index')
        plt.colorbar(im, ax=self.ax_similarity, shrink=0.8)
    
    def _plot_attention_weights(self, step_info: Dict):
        """Plot attention/importance weights"""
        if 'high_level_update' not in step_info:
            return
        
        mask = step_info['high_level_update']['mask']
        
        # Compute attention weights (normalized mask values)
        attention = mask / mask.sum() if mask.sum() > 0 else mask
        
        # Show top attended states
        top_k = 10
        top_indices = np.argsort(attention)[-top_k:]
        top_weights = attention[top_indices]
        
        # Convert indices to (pos, has_key) representation
        labels = []
        for idx in top_indices:
            pos = idx % POS_S
            has_key = idx // POS_S
            r, c = to_rc(pos)
            labels.append(f'({r},{c},k={int(has_key)})')
        
        bars = self.ax_attention.barh(range(len(top_weights)), top_weights)
        self.ax_attention.set_yticks(range(len(labels)))
        self.ax_attention.set_yticklabels(labels)
        self.ax_attention.set_title('Top Attention Weights')
        self.ax_attention.set_xlabel('Weight')
    
    def _on_thought_slider_change(self, val):
        """Handle thought slider change"""
        frame = int(val)
        self._update_thought_display(frame)
    
    def _prev_thought_frame(self, event):
        """Go to previous thought frame"""
        if self.current_frame > 0:
            new_frame = self.current_frame - 1
            self.thought_slider.set_val(new_frame)
            self._update_thought_display(new_frame)
    
    def _next_thought_frame(self, event):
        """Go to next thought frame"""
        if self.current_frame < len(self.exploration_data) - 1:
            new_frame = self.current_frame + 1
            self.thought_slider.set_val(new_frame)
            self._update_thought_display(new_frame)
    
    def _export_thought_analysis(self, event):
        """Export current thought analysis"""
        frame = self.current_frame
        step_info = self.exploration_data[frame]
        
        # Save current visualization
        filename = f"thought_analysis_step_{frame}.png"
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Exported thought analysis to {filename}")
        
        # Save embedding data
        if 'Z' in step_info:
            np.save(f"embeddings_step_{frame}.npy", step_info['Z'])
            print(f"Saved embeddings to embeddings_step_{frame}.npy")
    
    def _reset_view(self, event):
        """Reset all view parameters"""
        for ax in [self.ax_pca, self.ax_tsne, self.ax_evolution, self.ax_decoder,
                  self.ax_highlevel, self.ax_retrieval, self.ax_similarity, self.ax_attention]:
            ax.relim()
            ax.autoscale()
        plt.draw()


def launch_combined_dashboard(model_path: str = None):
    """Launch both exploration and thought dashboards"""
    from .leanrag_explorer import LeanRAGExplorer
    
    print("Launching combined LeanRAG analysis dashboard...")
    
    # Create explorer and collect data
    explorer = LeanRAGExplorer(model_path)
    explorer.collect_exploration_sequence(50)
    
    # Launch exploration dashboard
    explorer.launch_dashboard()
    
    # Create thought visualizer
    thought_viz = ThoughtVisualizer(explorer.agent, explorer.exploration_history)
    thought_viz.launch_thought_viewer()


if __name__ == "__main__":
    launch_combined_dashboard()