"""
Main experiment runner for HRM-Evo project
Coordinates agents, environment, and evaluation
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import warnings
from tqdm import tqdm

from .config import ExperimentConfig, get_agent_config
from .environment import build_T_R, value_iteration
from .agents import HRMLeanRAG, HRMClassic, PPO
from .utils.visualization import plot_training_curves, plot_value_function

# Suppress matplotlib warning
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")


class ExperimentRunner:
    """
    Main experiment coordinator for HRM-Evo project.
    
    Handles:
    - Environment setup and ground-truth computation
    - Agent instantiation and configuration
    - Training execution
    - Results collection and visualization
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = self._setup_device()
        
        # Environment components
        self.T_true = None
        self.R_true = None
        self.V_star = None
        self.pi_star = None
        self.Q_star = None
        
        # Results storage
        self.results = {}
        
        if config.verbose:
            print(f"Initialized experiment runner with device: {self.device}")
    
    def _setup_device(self) -> torch.device:
        """Setup computation device"""
        if self.config.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.config.device)
        
        if device.type == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available, falling back to CPU")
            device = torch.device("cpu")
        
        return device
    
    def setup_environment(self):
        """Setup environment and compute ground truth"""
        if self.config.verbose:
            print("Setting up environment...")
        
        # Build transition and reward tensors
        self.T_true, self.R_true = build_T_R(device=self.device)
        
        # Compute optimal policy via value iteration
        self.V_star, self.pi_star, self.Q_star = value_iteration(
            self.T_true, self.R_true, max_iter=300, device=self.device
        )
        
        if self.config.verbose:
            print(f"Environment ready. State space: {self.T_true.shape[0]}, "
                  f"Action space: {self.T_true.shape[1]}")
    
    def _create_agent(self, agent_name: str) -> Any:
        """Create and configure agent"""
        S, A = self.T_true.shape[0], self.T_true.shape[1]
        agent_config = get_agent_config(agent_name)
        
        if agent_name == "hrm_leanrag":
            return HRMLeanRAG(
                S_=S, A_=A,
                d=agent_config.d,
                h_period=agent_config.h_period,
                lr=agent_config.lr,
                device=self.device
            )
        elif agent_name == "hrm_classic":
            return HRMClassic(
                S_=S, A_=A,
                d=agent_config.d,
                h_period=agent_config.h_period,
                lr=agent_config.lr,
                device=self.device
            )
        elif agent_name == "ppo":
            return PPO(
                S_=S, A_=A,
                lr=agent_config.lr,
                clip=agent_config.clip_ratio,
                ent=agent_config.entropy_coeff,
                vf_coef=agent_config.value_coeff,
                gamma=agent_config.gamma,
                lam=agent_config.gae_lambda,
                device=self.device
            )
        else:
            raise ValueError(f"Unknown agent: {agent_name}")
    
    def run_hrm_agent(self, agent_name: str) -> Dict[str, Any]:
        """Run HRM-style agent (HRMLeanRAG or HRMClassic)"""        
        agent = self._create_agent(agent_name)
        budget = self.config.get_budget()
        
        results = agent.run(
            episodes=budget["hrm_episodes"],
            max_steps=budget["hrm_max_steps"],
            T_true=self.T_true,
            R_true=self.R_true,
            Q_star=self.Q_star,
            pi_star=self.pi_star,
            verbose=self.config.verbose
        )
        
        # Save trained model
        model_path = f"models/{agent_name}_{self.config.mode}_seed{self.config.seed}.pt"
        agent.save_model(model_path, {
            'config': self.config.__dict__,
            'results': results,
            'agent_type': agent_name
        })
        
        return results
    
    def run_ppo_agent(self) -> Dict[str, Any]:
        """Run PPO agent with training loop"""        
        agent = self._create_agent("ppo")
        budget = self.config.get_budget()
        ppo_config = get_agent_config("ppo")
        
        # PPO training loop with progress bar
        ppo_pbar = tqdm(range(budget["ppo_rounds"]), desc="PPO training", 
                       disable=not self.config.verbose, leave=False)
        
        for i in ppo_pbar:
            data = agent.collect(
                T_true=self.T_true,
                R_true=self.R_true,
                num_steps=budget["ppo_steps_per_round"]
            )
            agent.update(data, epochs=ppo_config.update_epochs)
            
            if (i + 1) % 5 == 0 and self.config.verbose:
                print(f"PPO training round {i + 1}/{budget['ppo_rounds']}...")
        
        # Evaluation
        results = agent.evaluate(
            T_true=self.T_true,
            episodes=budget["hrm_episodes"],  # Use same episodes as HRM for comparison
            max_steps=budget["hrm_max_steps"],
            Q_star=self.Q_star,
            pi_star=self.pi_star
        )
        
        # Save trained model
        model_path = f"models/ppo_{self.config.mode}_seed{self.config.seed}.pt"
        agent.save_model(model_path, {
            'config': self.config.__dict__,
            'results': results,
            'agent_type': 'ppo'
        })
        
        return results
    
    def run_experiment(self) -> pd.DataFrame:
        """
        Run complete experiment with all configured agents.
        
        Returns:
            DataFrame with results
        """
        # Set random seeds for reproducibility
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        
        if self.config.verbose:
            print(f"Starting experiment with mode: {self.config.mode}, seed: {self.config.seed}")
        
        # Setup environment
        self.setup_environment()
        
        # Run agents
        all_results = []
        
        # Create progress bar for agents
        agent_pbar = tqdm(self.config.agents_to_run, desc="Running agents", 
                         disable=not self.config.verbose, leave=True)
        
        for agent_name in agent_pbar:
            try:
                agent_pbar.set_description(f"Running {agent_name}")
                
                if agent_name == "ppo":
                    results = self.run_ppo_agent()
                else:
                    results = self.run_hrm_agent(agent_name)
                
                all_results.append(results)
                self.results[agent_name] = results
                
                # Update progress bar with results
                success_rate = results.get("success_rate", 0)
                avg_steps = results.get("avg_steps_success", float("nan"))
                agent_pbar.set_postfix({
                    'success_rate': f'{success_rate:.3f}',
                    'avg_steps': f'{avg_steps:.1f}'
                })
                
                if self.config.verbose:
                    print(f"\n{agent_name} Results: Success rate: {success_rate:.3f}, "
                          f"Avg steps: {avg_steps:.1f}")
                
            except Exception as e:
                print(f"Error running {agent_name}: {e}")
                continue
        
        # Create results DataFrame
        df = pd.DataFrame(all_results) if all_results else pd.DataFrame()
        
        # Save results
        if not df.empty:
            df.to_csv(self.config.output_csv, index=False, float_format="%.4f")
            if self.config.verbose:
                print(f"\nResults saved to: {self.config.output_csv}")
        
        # Generate visualizations
        if self.config.enable_visualizations and self.config.save_plots:
            self._generate_visualizations(df)
        
        return df
    
    def _generate_visualizations(self, df: pd.DataFrame):
        """Generate experiment visualizations"""
        try:
            # Plot training curves
            if self.results:
                plot_training_curves(self.results, "training_curves.png")
            
            # Plot optimal value function
            if self.V_star is not None:
                plot_value_function(self.V_star, "Optimal Value Function", "optimal_value.png")
            
            if self.config.verbose:
                print("Visualizations saved")
                
        except Exception as e:
            print(f"Warning: Could not generate visualizations: {e}")
    
    def get_results(self) -> Dict[str, Any]:
        """Get experiment results"""
        return self.results
    
    def print_summary(self, df: pd.DataFrame):
        """Print experiment summary"""
        if df.empty:
            print("No results to display")
            return
        
        print("\n--- Experiment Summary ---")
        print(df.round(4))
        
        # Find best performing agent
        if "success_rate" in df.columns:
            best_idx = df["success_rate"].idxmax()
            best_agent = df.loc[best_idx, "agent"]
            best_success = df.loc[best_idx, "success_rate"]
            print(f"\nBest performer: {best_agent} (Success rate: {best_success:.3f})")