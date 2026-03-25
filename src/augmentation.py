"""
Near-negative augmentation for Warm-up stage (GPU-accelerated, vectorized)
"""
import torch
import torch.nn.functional as F
from typing import Tuple


class NearNegativeAugmentor:
    """
    Generate near-negative samples for Warm-up training.
    Fully vectorized for GPU acceleration.

    Near-negatives are samples that look normal but have subtle motion inconsistencies:
    1. Phase jitter: desync upper/lower lip or lip-chin timing
    2. Time warp: stretch/compress temporal rhythm
    3. Velocity jitter: add micro noise to velocity only
    """

    def __init__(
        self,
        phase_jitter_range: Tuple[int, int] = (1, 2),
        time_warp_range: Tuple[float, float] = (0.95, 1.05),
        velocity_jitter_std: float = 0.01,
        phase_prob: float = 0.7,
        warp_prob: float = 0.3,
        jitter_prob: float = 0.0,
    ):
        self.phase_jitter_range = phase_jitter_range
        self.time_warp_range = time_warp_range
        self.velocity_jitter_std = velocity_jitter_std

        # Normalize probabilities
        total = phase_prob + warp_prob + jitter_prob
        self.phase_prob = phase_prob / total
        self.warp_prob = warp_prob / total
        self.jitter_prob = jitter_prob / total

    def __call__(
        self,
        landmarks: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate near-negative samples (vectorized).

        Args:
            landmarks: Original landmarks (B, T, N, 2)
            features: Original features (B, T, N, C)
            mask: Valid frame mask (B, T)

        Returns:
            neg_landmarks: Near-negative landmarks (B, T, N, 2)
            neg_features: Near-negative features (B, T, N, C)
        """
        B, T, N, C = features.shape
        device = features.device

        # Randomly assign augmentation type to each sample in batch
        aug_probs = torch.tensor([self.phase_prob, self.warp_prob, self.jitter_prob], device=device)
        aug_types = torch.multinomial(aug_probs.expand(B, -1), 1).squeeze(-1)  # (B,)

        neg_landmarks = landmarks.clone()
        neg_features = features.clone()

        # Apply phase jitter to selected samples
        phase_mask = (aug_types == 0)
        if phase_mask.any():
            neg_landmarks[phase_mask], neg_features[phase_mask] = self._batch_phase_jitter(
                landmarks[phase_mask], features[phase_mask], mask[phase_mask]
            )

        # Apply time warp to selected samples
        warp_mask = (aug_types == 1)
        if warp_mask.any():
            neg_landmarks[warp_mask], neg_features[warp_mask] = self._batch_time_warp(
                landmarks[warp_mask], features[warp_mask], mask[warp_mask]
            )

        # Apply velocity jitter to selected samples
        jitter_mask = (aug_types == 2)
        if jitter_mask.any():
            neg_features[jitter_mask] = self._batch_velocity_jitter(
                features[jitter_mask], mask[jitter_mask]
            )

        return neg_landmarks, neg_features

    def _batch_phase_jitter(
        self,
        landmarks: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply phase jitter to a batch (vectorized).
        Shifts a random subset of nodes temporally.
        """
        B, T, N, _ = landmarks.shape
        device = landmarks.device

        neg_landmarks = landmarks.clone()
        neg_features = features.clone()

        # Random shift for each sample in batch
        shifts = torch.randint(
            self.phase_jitter_range[0],
            self.phase_jitter_range[1] + 1,
            (B,), device=device
        )
        # Random direction
        directions = torch.randint(0, 2, (B,), device=device) * 2 - 1  # -1 or 1
        shifts = shifts * directions

        # Random node group to shift (0=upper_lip, 1=lower_lip, 2=chin)
        node_groups = torch.randint(0, 3, (B,), device=device)

        # Define node ranges
        upper_lip_nodes = torch.arange(0, 20, device=device)
        lower_lip_nodes = torch.arange(20, 40, device=device)
        chin_nodes = torch.arange(40, 57, device=device)

        for b in range(B):
            shift = shifts[b].item()
            group = node_groups[b].item()

            if group == 0:
                nodes = upper_lip_nodes
            elif group == 1:
                nodes = lower_lip_nodes
            else:
                nodes = chin_nodes

            length = int(mask[b].sum().item())
            if length < 10 or shift == 0:
                continue

            # Apply temporal shift to selected nodes
            if shift > 0:
                neg_landmarks[b, shift:length, nodes] = landmarks[b, :length-shift, nodes]
                neg_landmarks[b, :shift, nodes] = landmarks[b, 0:1, nodes]
                neg_features[b, shift:length, nodes, :2] = features[b, :length-shift, nodes, :2]
                neg_features[b, :shift, nodes, :2] = features[b, 0:1, nodes, :2]
            else:
                shift = -shift
                neg_landmarks[b, :length-shift, nodes] = landmarks[b, shift:length, nodes]
                neg_landmarks[b, length-shift:length, nodes] = landmarks[b, length-1:length, nodes]
                neg_features[b, :length-shift, nodes, :2] = features[b, shift:length, nodes, :2]
                neg_features[b, length-shift:length, nodes, :2] = features[b, length-1:length, nodes, :2]

        # Recompute velocity
        neg_features = self._recompute_velocity_batch(neg_features, mask)

        return neg_landmarks, neg_features

    def _batch_time_warp(
        self,
        landmarks: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply time warp to a batch (vectorized using grid_sample).
        """
        B, T, N, _ = landmarks.shape
        device = landmarks.device

        # Random warp factors
        warp_factors = torch.empty(B, device=device).uniform_(
            self.time_warp_range[0], self.time_warp_range[1]
        )

        neg_landmarks = landmarks.clone()
        neg_features = features.clone()

        for b in range(B):
            length = int(mask[b].sum().item())
            if length < 10:
                continue

            warp = warp_factors[b].item()
            new_length = int(length * warp)
            new_length = max(10, min(new_length, T))

            # Create interpolation indices
            orig_indices = torch.linspace(0, length - 1, new_length, device=device)

            # Interpolate landmarks
            for n in range(N):
                for d in range(2):
                    orig_vals = landmarks[b, :length, n, d]
                    # Linear interpolation
                    idx_floor = orig_indices.long().clamp(0, length - 2)
                    idx_ceil = (idx_floor + 1).clamp(0, length - 1)
                    alpha = orig_indices - idx_floor.float()
                    interp_vals = orig_vals[idx_floor] * (1 - alpha) + orig_vals[idx_ceil] * alpha
                    neg_landmarks[b, :new_length, n, d] = interp_vals
                    neg_features[b, :new_length, n, d] = interp_vals

            # Pad if needed
            if new_length < length:
                neg_landmarks[b, new_length:length] = neg_landmarks[b, new_length-1:new_length]
                neg_features[b, new_length:length, :, :2] = neg_features[b, new_length-1:new_length, :, :2]

        # Recompute velocity
        neg_features = self._recompute_velocity_batch(neg_features, mask)

        return neg_landmarks, neg_features

    def _batch_velocity_jitter(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add noise to velocity channels (vectorized).
        """
        B, T, N, C = features.shape
        device = features.device

        neg_features = features.clone()

        # Add noise to velocity channels (indices 2, 3)
        noise = torch.randn(B, T, N, 2, device=device) * self.velocity_jitter_std

        # Apply mask
        mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
        noise = noise * mask_expanded

        neg_features[:, :, :, 2:4] = features[:, :, :, 2:4] + noise

        return neg_features

    def _recompute_velocity_batch(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Recompute velocity from x, y coordinates (vectorized)."""
        B, T, N, C = features.shape

        # vx = x[t] - x[t-1], vy = y[t] - y[t-1]
        features[:, 0, :, 2:4] = 0
        features[:, 1:, :, 2] = features[:, 1:, :, 0] - features[:, :-1, :, 0]
        features[:, 1:, :, 3] = features[:, 1:, :, 1] - features[:, :-1, :, 1]

        return features


class ScheduledAugmentor:
    """
    Augmentor with scheduled probability changes during training.

    Schedule as recommended in project_abstract:
    - Early: phase 70% / warp 30% / jitter 0%
    - Mid: phase 60% / warp 30% / jitter 10%
    - Late: phase 50% / warp 30% / jitter 20%
    """

    def __init__(
        self,
        total_epochs: int,
        phase_jitter_range: Tuple[int, int] = (1, 2),
        time_warp_range: Tuple[float, float] = (0.95, 1.05),
        velocity_jitter_std: float = 0.01,
    ):
        self.total_epochs = total_epochs
        self.phase_jitter_range = phase_jitter_range
        self.time_warp_range = time_warp_range
        self.velocity_jitter_std = velocity_jitter_std

    def get_augmentor(self, current_epoch: int) -> NearNegativeAugmentor:
        """Get augmentor with probabilities based on current epoch"""
        progress = current_epoch / self.total_epochs

        if progress < 0.33:
            phase_prob, warp_prob, jitter_prob = 0.7, 0.3, 0.001  # Small epsilon to avoid div by zero
        elif progress < 0.66:
            phase_prob, warp_prob, jitter_prob = 0.6, 0.3, 0.1
        else:
            phase_prob, warp_prob, jitter_prob = 0.5, 0.3, 0.2

        return NearNegativeAugmentor(
            phase_jitter_range=self.phase_jitter_range,
            time_warp_range=self.time_warp_range,
            velocity_jitter_std=self.velocity_jitter_std,
            phase_prob=phase_prob,
            warp_prob=warp_prob,
            jitter_prob=jitter_prob,
        )
