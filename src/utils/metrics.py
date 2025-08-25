"""
Metrics and evaluation utilities for HRM-Evo project
"""

import torch


def total_variation(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """
    Compute total variation distance between two probability distributions.
    
    Args:
        p: First distribution tensor
        q: Second distribution tensor
    
    Returns:
        Total variation distance: 0.5 * ||p - q||_1
    """
    return 0.5 * (p - q).abs().sum()


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error (ECE) for prediction confidence.
    
    Args:
        probs: Predicted probabilities (batch_size, num_classes)
        labels: True labels (batch_size,)
        n_bins: Number of confidence bins
    
    Returns:
        ECE value
    """
    device = probs.device
    confidences = probs.max(dim=-1)[0]
    accuracies = (probs.argmax(dim=-1) == labels).float()
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=device)
    
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.any():
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += in_bin.float().mean() * (avg_confidence - avg_accuracy).abs()
    
    return ece.item()


def compute_regret(Q_star: torch.Tensor, pi_star: torch.Tensor, state: int, action: int) -> float:
    """
    Compute regret for a single (state, action) pair.
    
    Args:
        Q_star: Optimal Q-function
        pi_star: Optimal policy
        state: Current state
        action: Taken action
    
    Returns:
        Regret value
    """
    return (Q_star[state, pi_star[state]] - Q_star[state, action]).item()


def compute_action_match(pi_star: torch.Tensor, state: int, action: int) -> int:
    """
    Check if action matches optimal policy.
    
    Args:
        pi_star: Optimal policy
        state: Current state
        action: Taken action
    
    Returns:
        1 if action matches optimal, 0 otherwise
    """
    return int(action == pi_star[state])


def compute_brier_score(pred_probs: torch.Tensor, true_outcome: int) -> float:
    """
    Compute Brier score for probabilistic predictions.
    
    Args:
        pred_probs: Predicted probability distribution
        true_outcome: Index of true outcome
    
    Returns:
        Brier score
    """
    device = pred_probs.device
    true_dist = torch.zeros_like(pred_probs)
    true_dist[true_outcome] = 1.0
    return ((pred_probs - true_dist) ** 2).sum().item()


def compute_nll(pred_probs: torch.Tensor, true_outcome: int) -> float:
    """
    Compute negative log-likelihood for a prediction.
    
    Args:
        pred_probs: Predicted probability distribution
        true_outcome: Index of true outcome
    
    Returns:
        Negative log-likelihood
    """
    return -torch.log(pred_probs[true_outcome] + 1e-9).item()