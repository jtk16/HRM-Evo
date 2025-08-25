"""
Experiment configuration management for HRM-Evo project
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import json
import yaml
from pathlib import Path


@dataclass
class ExperimentConfig:
    """
    Main experiment configuration class.
    
    This class manages all experimental settings including:
    - Training budgets for different modes
    - Agent configurations  
    - Environment settings
    - Output and logging options
    """
    
    # Experiment modes and budgets
    mode: str = "ultra"
    seed: int = 1234
    output_csv: str = "results.csv"
    
    # Training budgets by mode
    budgets: Dict[str, Dict[str, int]] = None
    
    # Agent selection
    agents_to_run: list = None
    
    # Environment settings
    device: str = "auto"  # "auto", "cuda", "cpu"
    
    # Visualization options
    enable_visualizations: bool = True
    save_plots: bool = True
    
    # Logging options
    verbose: bool = True
    log_detailed_metrics: bool = True
    
    # Advanced configuration storage
    _full_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.budgets is None:
            self.budgets = {
                "ultra": {
                    "hrm_episodes": 15,
                    "hrm_max_steps": 50,
                    "ppo_rounds": 8,
                    "ppo_steps_per_round": 256
                },
                "lite": {
                    "hrm_episodes": 30,
                    "hrm_max_steps": 70,
                    "ppo_rounds": 15,
                    "ppo_steps_per_round": 512
                },
                "full": {
                    "hrm_episodes": 50,
                    "hrm_max_steps": 90,
                    "ppo_rounds": 25,
                    "ppo_steps_per_round": 1024
                }
            }
        
        if self.agents_to_run is None:
            self.agents_to_run = ["hrm_leanrag", "hrm_classic", "ppo"]
    
    def get_budget(self) -> Dict[str, int]:
        """Get budget configuration for current mode"""
        return self.budgets[self.mode]
    
    def get_agent_config(self, agent_name: str) -> Dict[str, Any]:
        """Get configuration for specific agent"""
        if self._full_config and 'agent_configs' in self._full_config:
            return self._full_config['agent_configs'].get(agent_name, {})
        return {}
    
    def save(self, filepath: str):
        """Save configuration to file"""
        path = Path(filepath)
        config_dict = self.__dict__.copy()
        
        if path.suffix.lower() == '.json':
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        elif path.suffix.lower() in ['.yml', '.yaml']:
            with open(path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """Create configuration from dictionary"""
        return cls(**config_dict)


def load_config(filepath: Optional[str] = None, **kwargs) -> ExperimentConfig:
    """
    Load experiment configuration from file or kwargs.
    
    Args:
        filepath: Path to configuration file (JSON or YAML)
        **kwargs: Override configuration parameters
    
    Returns:
        ExperimentConfig instance
    """
    config_dict = {}
    
    if filepath is not None:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        if path.suffix.lower() == '.json':
            with open(path, 'r') as f:
                full_config = json.load(f)
        elif path.suffix.lower() in ['.yml', '.yaml']:
            with open(path, 'r') as f:
                full_config = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        # Extract relevant sections from structured config
        config_dict = _flatten_config(full_config)
    
    # Override with kwargs
    config_dict.update(kwargs)
    
    return ExperimentConfig.from_dict(config_dict)


def _flatten_config(full_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten structured configuration to ExperimentConfig format.
    
    Args:
        full_config: Full structured configuration
    
    Returns:
        Flattened configuration dictionary
    """
    config_dict = {}
    
    # Map general settings
    if 'general' in full_config:
        general = full_config['general']
        config_dict.update({
            'mode': general.get('mode', 'ultra'),
            'seed': general.get('seed', 1234),
            'output_csv': general.get('output_csv', 'results.csv'),
            'device': general.get('device', 'auto'),
            'verbose': general.get('verbose', True),
            'enable_visualizations': general.get('enable_visualizations', True),
            'save_plots': general.get('save_plots', True),
            'log_detailed_metrics': general.get('log_detailed_metrics', True)
        })
    
    # Map agents settings
    if 'agents' in full_config:
        agents = full_config['agents']
        config_dict['agents_to_run'] = agents.get('to_run', ['hrm_leanrag', 'hrm_classic', 'ppo'])
    
    # Map training budgets
    if 'training_budgets' in full_config:
        budgets = full_config['training_budgets']
        mapped_budgets = {}
        for mode, budget in budgets.items():
            if mode in ['ultra', 'lite', 'full', 'custom']:
                mapped_budgets[mode] = {
                    'hrm_episodes': budget.get('hrm_episodes', 15),
                    'hrm_max_steps': budget.get('hrm_max_steps', 50),
                    'ppo_rounds': budget.get('ppo_rounds', 8),
                    'ppo_steps_per_round': budget.get('ppo_steps_per_round', 256)
                }
        config_dict['budgets'] = mapped_budgets
    
    # Store full config for advanced features
    config_dict['_full_config'] = full_config
    
    return config_dict


def get_default_config(mode: str = "ultra") -> ExperimentConfig:
    """Get default configuration for specified mode"""
    return ExperimentConfig(mode=mode)