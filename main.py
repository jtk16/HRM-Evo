"""
HRM-Evo: Modular Implementation
Main entry point for running experiments

HRM + LeanRAG vs HRM Classic vs PPO (PyTorch, CUDA-enabled, Enhanced)
Key–Door–Goal gridworld with slip. Includes:
  - Environment + ground-truth VI
  - HRM+LeanRAG with adaptive structured retrieval + MLP decoder
  - HRM Classic (faithful two-timescale; no retrieval)
  - PPO (actor-critic; clipped; GAE)
  - Comprehensive metrics, CSV dump, and new visualizations.

Usage:
  python main.py --mode ultra   # fast sanity run (default)
  python main.py --mode lite    # medium
  python main.py --mode full    # heavier
  
  # Custom configuration
  python main.py --config config.json
  
  # Agent selection
  python main.py --agents hrm_leanrag hrm_classic
  
  # Override specific settings
  python main.py --mode lite --seed 42 --output results_custom.csv
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import ExperimentConfig, load_config
from src.experiment_runner import ExperimentRunner


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="HRM-Evo: Hierarchical Reasoning with LeanRAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Experiment configuration
    parser.add_argument(
        "--mode", 
        choices=["ultra", "lite", "full", "custom"], 
        default="ultra",
        help="Experiment mode (ultra=fast, lite=medium, full=heavy, custom=from config)"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        help="Path to configuration file (JSON/YAML). Use 'config_main.json', 'config_quick.json', or 'config_paper.json'"
    )
    parser.add_argument(
        "--preset",
        choices=["main", "quick", "paper"],
        help="Use preset configuration (main=default, quick=fast test, paper=full results)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=1234,
        help="Random seed"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="results.csv",
        help="Output CSV file"
    )
    
    # Agent selection
    parser.add_argument(
        "--agents", 
        nargs="+", 
        choices=["hrm_leanrag", "hrm_classic", "ppo"],
        default=["hrm_leanrag", "hrm_classic", "ppo"],
        help="Agents to run"
    )
    
    # Device selection
    parser.add_argument(
        "--device", 
        choices=["auto", "cuda", "cpu"], 
        default="auto",
        help="Computation device"
    )
    
    # Control options
    parser.add_argument(
        "--no-viz", 
        action="store_true",
        help="Disable visualizations"
    )
    parser.add_argument(
        "--quiet", 
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--no-plots", 
        action="store_true",
        help="Disable plot generation"
    )
    
    return parser.parse_args()


def main():
    """Main experiment entry point"""
    args = parse_args()
    
    try:
        # Handle preset configurations
        config_file = None
        if args.preset:
            preset_configs = {
                "main": "config_main.json",
                "quick": "config_quick.json", 
                "paper": "config_paper.json"
            }
            config_file = preset_configs[args.preset]
            print(f"Using preset configuration: {config_file}")
        elif args.config:
            config_file = args.config
        
        # Load or create configuration
        if config_file:
            config = load_config(
                config_file,
                mode=args.mode,
                seed=args.seed,
                output_csv=args.output,
                agents_to_run=args.agents,
                device=args.device,
                enable_visualizations=not args.no_viz,
                save_plots=not args.no_plots,
                verbose=not args.quiet
            )
        else:
            config = ExperimentConfig(
                mode=args.mode,
                seed=args.seed,
                output_csv=args.output,
                agents_to_run=args.agents,
                device=args.device,
                enable_visualizations=not args.no_viz,
                save_plots=not args.no_plots,
                verbose=not args.quiet
            )
        
        # Create and run experiment
        runner = ExperimentRunner(config)
        results_df = runner.run_experiment()
        
        # Print summary
        if config.verbose:
            runner.print_summary(results_df)
            print(f"\nExperiment completed successfully!")
            
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error running experiment: {e}")
        if args.config is None and not args.quiet:
            print("Try running with --quiet to reduce output, or --help for options")
        sys.exit(1)


if __name__ == "__main__":
    main()