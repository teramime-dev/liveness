"""
Prior-guided Langevin Dynamics for Stage 2 training.

Generates high-quality negative samples that maintain valid lip/chin shape
while having subtle motion abnormalities.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class PriorConfig:
    """Configuration for E_local prior"""
    # Edge group weights
    lambda_lip_outer: float = 1.0
    lambda_lip_inner: float = 1.0
    lambda_lip_outer_inner: float = 0.6
    lambda_lip_corner: float = 0.6
    lambda_chin: float = 0.2
    lambda_chin_lip: float = 0.05
    lambda_align: float = 0.3

    # Huber delta for robust loss
    huber_delta: float = 0.1

    # Range barrier for chin-lip edges
    use_range_barrier: bool = True
    barrier_lower_percentile: float = 0.05
    barrier_upper_percentile: float = 0.95


class EdgeStatistics:
    """Compute and store edge distance statistics from real data"""

    def __init__(self, edge_index: torch.Tensor, edge_groups: Optional[Dict[str, List[int]]] = None):
        """
        Args:
            edge_index: Edge indices (E, 2)
            edge_groups: Mapping from group name to edge indices
        """
        self.edge_index = edge_index
        self.edge_groups = edge_groups
        self.num_edges = edge_index.shape[0]

        # Statistics (to be computed from data)
        self.mu = None  # Mean distances per edge
        self.sigma = None  # Std distances per edge
        self.lower = None  # Lower percentile for range barrier
        self.upper = None  # Upper percentile for range barrier

    @torch.no_grad()
    def compute_from_data(
        self,
        landmarks: torch.Tensor,
        lower_percentile: float = 0.05,
        upper_percentile: float = 0.95,
    ):
        """
        Compute statistics from real landmark data.

        Args:
            landmarks: Real landmarks (N_samples, T, N_nodes, 2)
            lower_percentile: Lower percentile for barrier
            upper_percentile: Upper percentile for barrier
        """
        N_samples, T, N_nodes, _ = landmarks.shape

        # Compute distances for all edges
        all_distances = []

        for sample_idx in range(N_samples):
            for t in range(T):
                distances = []
                for i, j in self.edge_index:
                    dist = torch.norm(
                        landmarks[sample_idx, t, i] - landmarks[sample_idx, t, j]
                    ).item()
                    distances.append(dist)
                all_distances.append(distances)

        all_distances = torch.tensor(all_distances)  # (N_samples * T, E)

        # Compute statistics
        self.mu = all_distances.mean(dim=0)
        self.sigma = all_distances.std(dim=0) + 1e-6

        # Compute percentiles for range barrier
        self.lower = torch.quantile(all_distances, lower_percentile, dim=0)
        self.upper = torch.quantile(all_distances, upper_percentile, dim=0)

    def to(self, device: torch.device):
        """Move statistics to device"""
        if self.mu is not None:
            self.mu = self.mu.to(device)
            self.sigma = self.sigma.to(device)
            self.lower = self.lower.to(device)
            self.upper = self.upper.to(device)
        self.edge_index = self.edge_index.to(device)
        return self


class LocalPrior(nn.Module):
    """
    E_local: Prior energy for Langevin sampling.

    Maintains lip/chin shape while allowing motion variations.
    """

    def __init__(
        self,
        edge_index: torch.Tensor,
        edge_stats: EdgeStatistics,
        config: PriorConfig,
        edge_groups: Optional[Dict[str, List[int]]] = None,
        chin_lip_indices: Optional[List[int]] = None,
    ):
        """
        Args:
            edge_index: Edge indices (E, 2)
            edge_stats: Pre-computed edge statistics
            config: Prior configuration
            edge_groups: Mapping from group name to edge indices
            chin_lip_indices: Indices of chin-lip edges for range barrier
        """
        super().__init__()
        self.config = config
        self.edge_stats = edge_stats
        self.edge_groups = edge_groups
        self.chin_lip_indices = chin_lip_indices or []

        self.register_buffer('edge_index', edge_index)

        # Build edge weight tensor
        num_edges = edge_index.shape[0]
        self.register_buffer('edge_weights', torch.ones(num_edges))

        if edge_groups is not None:
            self._setup_edge_weights(edge_groups)

    def _setup_edge_weights(self, edge_groups: Dict[str, List[int]]):
        """Setup per-edge weights based on groups"""
        weight_map = {
            'LIP_OUTER': self.config.lambda_lip_outer,
            'LIP_INNER': self.config.lambda_lip_inner,
            'LIP_OUTER_INNER': self.config.lambda_lip_outer_inner,
            'LIP_CORNER': self.config.lambda_lip_corner,
            'CHIN': self.config.lambda_chin,
            'CHIN_LIP': self.config.lambda_chin_lip,
        }

        for group_name, edge_indices in edge_groups.items():
            if group_name in weight_map:
                for idx in edge_indices:
                    self.edge_weights[idx] = weight_map[group_name]

    def huber_loss(self, x: torch.Tensor, delta: float) -> torch.Tensor:
        """Huber loss for robust distance penalty"""
        abs_x = torch.abs(x)
        quadratic = torch.clamp(abs_x, max=delta)
        linear = abs_x - quadratic
        return 0.5 * quadratic ** 2 + delta * linear

    def range_barrier(
        self,
        distances: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ) -> torch.Tensor:
        """
        Range barrier: penalize only when outside [lower, upper].

        E_CL = sum(max(0, d - u)^2 + max(0, l - d)^2)
        """
        upper_violation = torch.relu(distances - upper) ** 2
        lower_violation = torch.relu(lower - distances) ** 2
        return upper_violation + lower_violation

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute E_local prior energy (fully differentiable).

        Args:
            landmarks: Landmarks (B, T, N, 2)

        Returns:
            Prior energy (B,)
        """
        B, T, N, _ = landmarks.shape
        E = self.edge_index.shape[0]

        # Extract edge endpoints (vectorized)
        edge_i = self.edge_index[:, 0]  # (E,)
        edge_j = self.edge_index[:, 1]  # (E,)

        # Get landmark positions for all edges: (B, T, E, 2)
        pos_i = landmarks[:, :, edge_i, :]  # (B, T, E, 2)
        pos_j = landmarks[:, :, edge_j, :]  # (B, T, E, 2)

        # Compute distances: (B, T, E)
        diff = pos_i - pos_j  # (B, T, E, 2)
        distances = torch.norm(diff, dim=-1)  # (B, T, E)

        # Normalized deviation from mean
        if self.edge_stats.mu is not None:
            mu = self.edge_stats.mu.view(1, 1, E)  # (1, 1, E)
            sigma = self.edge_stats.sigma.view(1, 1, E)  # (1, 1, E)
            normalized = (distances - mu) / (sigma + 1e-6)  # (B, T, E)
        else:
            normalized = distances

        # Edge-weighted Huber loss: (B, T, E)
        edge_weights = self.edge_weights.view(1, 1, E)  # (1, 1, E)
        edge_energy = edge_weights * self.huber_loss(normalized, self.config.huber_delta)

        # Replace chin-lip edges with range barrier if enabled
        if self.config.use_range_barrier and len(self.chin_lip_indices) > 0:
            chin_lip_mask = torch.zeros(E, device=landmarks.device, dtype=torch.bool)
            chin_lip_mask[self.chin_lip_indices] = True

            if self.edge_stats.lower is not None:
                lower = self.edge_stats.lower.view(1, 1, E)
                upper = self.edge_stats.upper.view(1, 1, E)

                # Compute barrier for chin-lip edges
                barrier = self.range_barrier(distances, lower, upper)  # (B, T, E)
                barrier_weighted = self.config.lambda_chin_lip * barrier

                # Replace edge_energy for chin-lip edges
                chin_lip_mask_expanded = chin_lip_mask.view(1, 1, E)
                edge_energy = torch.where(chin_lip_mask_expanded, barrier_weighted, edge_energy)

        # Sum over edges and time: (B,)
        frame_energy = edge_energy.sum(dim=(1, 2))  # (B,)

        # Alignment prior (translation drift)
        align_energy = self._compute_align_energy_batch(landmarks)  # (B,)

        total_energy = frame_energy + self.config.lambda_align * align_energy

        return total_energy

    def _compute_align_energy(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Alignment energy: penalize translation drift from original position.

        Args:
            landmarks: Single sample (T, N, 2)

        Returns:
            Alignment energy (scalar)
        """
        T, N, _ = landmarks.shape

        # Compute centroid per frame
        centroids = landmarks.mean(dim=1)  # (T, 2)

        # Penalize drift from first frame centroid
        drift = centroids - centroids[0:1]
        align_energy = (drift ** 2).sum()

        return align_energy

    def _compute_align_energy_batch(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Alignment energy for batch (vectorized, differentiable).

        Args:
            landmarks: Batch of samples (B, T, N, 2)

        Returns:
            Alignment energy per sample (B,)
        """
        B, T, N, _ = landmarks.shape

        # Compute centroid per frame: (B, T, 2)
        centroids = landmarks.mean(dim=2)

        # Penalize drift from first frame centroid
        first_centroid = centroids[:, 0:1, :]  # (B, 1, 2)
        drift = centroids - first_centroid  # (B, T, 2)
        align_energy = (drift ** 2).sum(dim=(1, 2))  # (B,)

        return align_energy


class LangevinSampler:
    """
    Prior-guided Langevin dynamics sampler for generating negative samples.

    x <- x - eta * grad_x(E_theta(x) + lambda * E_local(x)) + sqrt(2*eta) * noise
    """

    def __init__(
        self,
        model: nn.Module,
        prior: LocalPrior,
        step_size: float = 0.01,
        noise_scale: float = 0.005,
        num_steps: int = 20,
        prior_weight: float = 1.0,
        clip_grad: float = 0.1,
    ):
        """
        Args:
            model: EBM model
            prior: Local prior E_local
            step_size: Langevin step size (eta)
            noise_scale: Noise scale factor
            num_steps: Number of Langevin steps
            prior_weight: Weight for prior energy (lambda)
            clip_grad: Gradient clipping value
        """
        self.model = model
        self.prior = prior
        self.step_size = step_size
        self.noise_scale = noise_scale
        self.num_steps = num_steps
        self.prior_weight = prior_weight
        self.clip_grad = clip_grad

    def sample(
        self,
        init_landmarks: torch.Tensor,
        init_features: torch.Tensor,
        mask: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate negative samples via Langevin dynamics.

        Args:
            init_landmarks: Initial landmarks (B, T, N, 2) - typically real samples
            init_features: Initial features (B, T, N, C)
            mask: Valid frame mask (B, T)
            return_trajectory: Whether to return full trajectory

        Returns:
            neg_landmarks: Negative landmarks (B, T, N, 2)
            neg_features: Negative features (B, T, N, C)
        """
        B, T, N, C = init_features.shape

        # Start from real samples (with small noise)
        landmarks = init_landmarks.clone().detach()
        landmarks = landmarks + 0.001 * torch.randn_like(landmarks)
        landmarks.requires_grad_(True)

        trajectory = [landmarks.clone()] if return_trajectory else None

        for step in range(self.num_steps):
            # Rebuild features from landmarks
            features = self._landmarks_to_features(landmarks, init_features)

            # Compute model energy
            model_energy = self.model(features, mask)

            # Compute prior energy
            prior_energy = self.prior(landmarks)

            # Total energy
            total_energy = model_energy + self.prior_weight * prior_energy

            # Compute gradient w.r.t. landmarks
            grad = torch.autograd.grad(
                total_energy.sum(),
                landmarks,
                create_graph=False,
            )[0]

            # Clip gradient
            grad = torch.clamp(grad, -self.clip_grad, self.clip_grad)

            # Langevin update
            noise = torch.randn_like(landmarks) * np.sqrt(2 * self.step_size) * self.noise_scale

            with torch.no_grad():
                landmarks = landmarks - self.step_size * grad + noise

            landmarks.requires_grad_(True)

            if return_trajectory:
                trajectory.append(landmarks.clone())

        # Final features
        landmarks = landmarks.detach()
        features = self._landmarks_to_features(landmarks, init_features)

        if return_trajectory:
            return landmarks, features, trajectory
        return landmarks, features

    def _landmarks_to_features(
        self,
        landmarks: torch.Tensor,
        ref_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Rebuild features from landmarks.

        Features: [x, y, vx, vy, theta_mean]
        """
        B, T, N, C = ref_features.shape

        # Compute velocity from landmarks (fully differentiable using padding)
        # vx[t] = x[t] - x[t-1], with vx[0] = 0
        x_coords = landmarks[:, :, :, 0]  # (B, T, N)
        y_coords = landmarks[:, :, :, 1]  # (B, T, N)

        # Use diff and pad for differentiable velocity computation
        vx_diff = x_coords[:, 1:, :] - x_coords[:, :-1, :]  # (B, T-1, N)
        vy_diff = y_coords[:, 1:, :] - y_coords[:, :-1, :]  # (B, T-1, N)

        # Pad with zeros at the beginning (differentiable)
        # Use zeros_like to inherit requires_grad from the computation graph
        zero_pad = x_coords[:, 0:1, :] * 0  # (B, 1, N) - inherits grad from x_coords
        vx = torch.cat([zero_pad, vx_diff], dim=1)  # (B, T, N)
        vy = torch.cat([zero_pad, vy_diff], dim=1)  # (B, T, N)

        # Keep theta_mean from reference (detached, not differentiable)
        theta_mean = ref_features[:, :, :, 4:].detach()

        # Concatenate all features (differentiable w.r.t. landmarks)
        features = torch.cat([
            landmarks[:, :, :, 0:1],  # x
            landmarks[:, :, :, 1:2],  # y
            vx.unsqueeze(-1),          # vx
            vy.unsqueeze(-1),          # vy
            theta_mean,                # theta (from reference)
        ], dim=-1)

        return features


def create_prior_from_data(
    train_loader,
    device: torch.device,
    config: PriorConfig,
    num_samples: int = 1000,
    edge_groups: Optional[Dict[str, List[int]]] = None,
    chin_lip_indices: Optional[List[int]] = None,
) -> LocalPrior:
    """
    Create LocalPrior by computing statistics from training data.

    Args:
        train_loader: Training data loader
        device: Device
        config: Prior configuration
        num_samples: Number of samples to use for statistics
        edge_groups: Edge group mapping
        chin_lip_indices: Chin-lip edge indices

    Returns:
        Initialized LocalPrior
    """
    print("Computing edge statistics from training data...")

    all_landmarks = []
    edge_index = None
    count = 0

    for batch in train_loader:
        landmarks = batch['landmarks']  # (B, T, N, 2)
        if edge_index is None:
            edge_index = batch['edge_index'][0]

        all_landmarks.append(landmarks)
        count += landmarks.shape[0]

        if count >= num_samples:
            break

    all_landmarks = torch.cat(all_landmarks, dim=0)[:num_samples]

    # Compute statistics
    edge_stats = EdgeStatistics(edge_index, edge_groups)
    edge_stats.compute_from_data(
        all_landmarks,
        lower_percentile=config.barrier_lower_percentile,
        upper_percentile=config.barrier_upper_percentile,
    )
    edge_stats = edge_stats.to(device)

    # Create prior
    prior = LocalPrior(
        edge_index=edge_index.to(device),
        edge_stats=edge_stats,
        config=config,
        edge_groups=edge_groups,
        chin_lip_indices=chin_lip_indices,
    ).to(device)

    print(f"Prior created with {len(edge_index)} edges")
    print(f"Edge distance stats: mu_mean={edge_stats.mu.mean():.4f}, sigma_mean={edge_stats.sigma.mean():.4f}")

    return prior
