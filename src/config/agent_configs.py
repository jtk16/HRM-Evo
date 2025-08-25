"""
Agent-specific configuration classes for HRM-Evo project
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class HRMLeanRAGConfig:
    """Configuration for HRM+LeanRAG agent"""
    
    # Network architecture
    d: int = 24                    # Latent dimension
    decoder_hidden_dim: int = 32   # Decoder hidden layer size
    
    # Training parameters
    lr: float = 0.01               # Learning rate
    h_period: int = 3              # High-level update period
    k_inner: int = 4               # Inner loop iterations
    
    # Retrieval parameters
    subgraph_min_size: int = 8     # Minimum subgraph size
    subgraph_max_size: int = 20    # Maximum subgraph size
    expansion_hops: int = 2        # BFS expansion hops
    
    # EMA parameters
    ema_decay: float = 0.9         # EMA decay for high-level state
    
    # Caching
    vi_stride: int = 6             # VI caching stride
    vi_iterations: int = 100       # VI iterations (increased for better convergence)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.__dict__.copy()


@dataclass
class HRMClassicConfig:
    """Configuration for HRM Classic agent"""
    
    # Network architecture
    d: int = 24                    # Latent dimension
    
    # Training parameters
    lr: float = 0.01               # Learning rate
    h_period: int = 3              # High-level update period
    k_inner: int = 4               # Inner loop iterations
    
    # Top-K selection for high-level aggregation
    top_k: int = 10                # Top-K states for high-level update
    
    # Caching
    vi_stride: int = 6             # VI caching stride
    vi_iterations: int = 100       # VI iterations (increased for better convergence)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.__dict__.copy()


@dataclass 
class PPOConfig:
    """Configuration for PPO agent"""
    
    # Training parameters
    lr: float = 1e-3               # Learning rate
    
    # PPO hyperparameters
    clip_ratio: float = 0.2        # Clipping parameter
    entropy_coeff: float = 0.01    # Entropy coefficient
    value_coeff: float = 0.5       # Value function coefficient
    gamma: float = 0.97            # Discount factor
    gae_lambda: float = 0.95       # GAE lambda
    
    # Training loop
    update_epochs: int = 4         # Epochs per PPO update
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.__dict__.copy()


# Default configurations
DEFAULT_HRM_LEANRAG_CONFIG = HRMLeanRAGConfig()
DEFAULT_HRM_CLASSIC_CONFIG = HRMClassicConfig()
DEFAULT_PPO_CONFIG = PPOConfig()

# Configuration registry
AGENT_CONFIGS = {
    "hrm_leanrag": DEFAULT_HRM_LEANRAG_CONFIG,
    "hrm_classic": DEFAULT_HRM_CLASSIC_CONFIG,
    "ppo": DEFAULT_PPO_CONFIG
}


def get_agent_config(agent_name: str, **overrides) -> Any:
    """
    Get agent configuration with optional overrides.
    
    Args:
        agent_name: Name of the agent
        **overrides: Configuration overrides
    
    Returns:
        Agent configuration object
    """
    if agent_name not in AGENT_CONFIGS:
        raise ValueError(f"Unknown agent: {agent_name}")
    
    config = AGENT_CONFIGS[agent_name]
    
    if overrides:
        config_dict = config.to_dict()
        config_dict.update(overrides)
        config_class = type(config)
        config = config_class(**config_dict)
    
    return config