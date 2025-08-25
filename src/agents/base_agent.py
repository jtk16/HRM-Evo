"""
Base agent interface for HRM-Evo project
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any, Tuple
from pathlib import Path
from tqdm import tqdm

class BaseAgent(nn.Module, ABC):
    """Base class for all agents in the HRM-Evo project"""
    
    def __init__(self, S: int, A: int, device: torch.device):
        super().__init__()
        self.S = S
        self.A = A
        self.device = device
        self.logs = self._init_logs()
    
    @abstractmethod
    def _init_logs(self) -> Dict[str, list]:
        """Initialize logging dictionary"""
        pass
    
    @abstractmethod
    def step(self, s: int, step_idx: int, T_true: torch.Tensor, R_true: torch.Tensor, 
             Q_star: torch.Tensor, pi_star: torch.Tensor, **kwargs) -> int:
        """
        Take one step in the environment
        
        Args:
            s: Current state
            step_idx: Global step index
            T_true: True transition tensor
            R_true: True reward tensor
            Q_star: Optimal Q-function
            pi_star: Optimal policy
            **kwargs: Additional arguments (e.g., visualize)
        
        Returns:
            Next state
        """
        pass
    
    @abstractmethod
    def run(self, episodes: int, max_steps: int, T_true: torch.Tensor, 
            R_true: torch.Tensor, Q_star: torch.Tensor, pi_star: torch.Tensor, 
            verbose: bool = True) -> Dict[str, Any]:
        """
        Run the agent for multiple episodes
        
        Args:
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            T_true: True transition tensor
            R_true: True reward tensor
            Q_star: Optimal Q-function
            pi_star: Optimal policy
            verbose: Whether to show progress bars
        
        Returns:
            Results dictionary
        """
        pass
    
    def _compile_results(self, agent_name: str, episodes: int, succ: int, 
                        steps_succ: list) -> Dict[str, Any]:
        """Compile results from training logs"""
        import numpy as np
        
        results = {
            "agent": agent_name,
            "episodes": episodes,
            "success_rate": succ/episodes if episodes > 0 else 0,
            "avg_steps_success": np.mean(steps_succ) if steps_succ else float("nan")
        }
        
        # Add mean of logged metrics
        for key, value in self.logs.items():
            if value:
                results[f"mean_{key}"] = np.mean(value)
        
        results["steps_logged"] = len(self.logs.get("regret", []))
        return results
    
    def save_model(self, filepath: str, metadata: Dict[str, Any] = None):
        """Save model state and metadata"""
        save_path = Path(filepath)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            'model_state_dict': self.state_dict(),
            'logs': self.logs,
            'metadata': metadata or {}
        }
        
        torch.save(save_dict, save_path)
        print(f"Model saved to {save_path}")
    
    def load_model(self, filepath: str):
        """Load model state and metadata"""
        save_path = Path(filepath)
        if not save_path.exists():
            raise FileNotFoundError(f"Model file not found: {save_path}")
        
        checkpoint = torch.load(save_path, map_location=self.device, weights_only=False)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.logs = checkpoint.get('logs', self._init_logs())
        
        print(f"Model loaded from {save_path}")
        return checkpoint.get('metadata', {})