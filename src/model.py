"""
ST-GCN-lite model with learnable edge importance for EBM-based liveness detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class SpatialGraphConv(nn.Module):
    """Spatial Graph Convolution with learnable edge importance (vectorized)"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_nodes: int = 57,
        num_edges: int = 68,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_nodes = num_nodes
        self.num_edges = num_edges

        # Graph convolution weight
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # Learnable edge importance mask (initialized to 1)
        self.edge_importance = nn.Parameter(torch.ones(num_edges))

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, T, N)
            adjacency: Adjacency matrix (N, N)
            edge_index: Edge indices (E, 2)

        Returns:
            Output tensor (B, C', T, N)
        """
        B, C, T, N = x.shape

        # Get edge indices
        edge_i = edge_index[:, 0]
        edge_j = edge_index[:, 1]

        # Apply edge importance (vectorized)
        importance_weights = torch.sigmoid(self.edge_importance)

        # Build edge weight matrix using scatter
        all_i = torch.cat([edge_i, edge_j])
        all_j = torch.cat([edge_j, edge_i])
        all_weights = torch.cat([importance_weights, importance_weights])

        flat_indices = all_i * N + all_j
        edge_weight_flat = torch.zeros(N * N, device=adjacency.device, dtype=adjacency.dtype)
        edge_weight_flat = edge_weight_flat.scatter(0, flat_indices, all_weights)
        edge_weight_matrix = edge_weight_flat.view(N, N)

        # Apply weights: multiply adjacency by importance where edges exist
        weighted_adj = adjacency * edge_weight_matrix
        weighted_adj = weighted_adj + torch.eye(N, device=adjacency.device)  # Add self-loops

        # Normalize adjacency (D^-0.5 * A * D^-0.5)
        degree = weighted_adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree + 1e-6, -0.5)
        degree_inv_sqrt = torch.where(torch.isinf(degree_inv_sqrt), torch.zeros_like(degree_inv_sqrt), degree_inv_sqrt)
        normalized_adj = degree_inv_sqrt.unsqueeze(1) * weighted_adj * degree_inv_sqrt.unsqueeze(0)

        # Graph convolution: x' = A * x * W
        # x: (B, C, T, N) -> (B*T, N, C)
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B * T, N, C)

        # Multiply by normalized adjacency
        x_agg = torch.matmul(normalized_adj, x_reshaped)  # (B*T, N, C)

        # Reshape back
        x_agg = x_agg.reshape(B, T, N, C).permute(0, 3, 1, 2)  # (B, C, T, N)

        # Apply conv
        out = self.conv(x_agg)

        return out


class TemporalConv(nn.Module):
    """Temporal Convolution (1D conv along time axis)"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            stride=(stride, 1),
            padding=(padding, 0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, T, N)

        Returns:
            Output tensor (B, C', T, N)
        """
        return self.conv(x)


class STGCNBlock(nn.Module):
    """ST-GCN Block: Spatial GCN + Temporal Conv + Residual"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_nodes: int = 57,
        num_edges: int = 68,
        temporal_kernel: int = 5,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Spatial graph convolution
        self.spatial_conv = SpatialGraphConv(
            in_channels, out_channels, num_nodes, num_edges
        )

        # Temporal convolution
        self.temporal_conv = TemporalConv(
            out_channels, out_channels, temporal_kernel, stride
        )

        # Batch normalization
        self.bn = nn.BatchNorm2d(out_channels)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, T, N)
            adjacency: Adjacency matrix (N, N)
            edge_index: Edge indices (E, 2)

        Returns:
            Output tensor (B, C', T, N)
        """
        residual = self.residual(x)

        # Spatial convolution
        out = self.spatial_conv(x, adjacency, edge_index)

        # Temporal convolution
        out = self.temporal_conv(out)

        # Normalization and activation
        out = self.bn(out)
        out = F.relu(out + residual)
        out = self.dropout(out)

        return out


class STGCNEncoder(nn.Module):
    """ST-GCN Encoder with multiple blocks"""

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 64,
        num_blocks: int = 6,
        num_nodes: int = 57,
        num_edges: int = 68,
        temporal_kernel: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_edges = num_edges

        # Build blocks
        self.blocks = nn.ModuleList()

        # First block
        self.blocks.append(
            STGCNBlock(
                in_channels, hidden_channels,
                num_nodes, num_edges,
                temporal_kernel, stride=1, dropout=dropout
            )
        )

        # Remaining blocks
        for _ in range(num_blocks - 1):
            self.blocks.append(
                STGCNBlock(
                    hidden_channels, hidden_channels,
                    num_nodes, num_edges,
                    temporal_kernel, stride=1, dropout=dropout
                )
            )

        self.out_channels = hidden_channels

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features (B, T, N, C)
            adjacency: Adjacency matrix (N, N)
            edge_index: Edge indices (E, 2)

        Returns:
            Output features (B, T, N, D)
        """
        # Reshape: (B, T, N, C) -> (B, C, T, N)
        x = x.permute(0, 3, 1, 2)

        # Apply blocks
        for block in self.blocks:
            x = block(x, adjacency, edge_index)

        # Reshape back: (B, C, T, N) -> (B, T, N, C)
        x = x.permute(0, 2, 3, 1)

        return x

    def get_edge_importance(self) -> torch.Tensor:
        """Get edge importance weights from all blocks"""
        importance = []
        for block in self.blocks:
            importance.append(torch.sigmoid(block.spatial_conv.edge_importance))
        return torch.stack(importance)


class EnergyHead(nn.Module):
    """Energy head: pooling + MLP -> scalar energy"""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        # Input: mean + max pooled features -> 2 * in_channels
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: Encoder output (B, T, N, D)
            mask: Valid frame mask (B, T)

        Returns:
            Energy scalar (B,)
        """
        B, T, N, D = h.shape

        # Node pooling: mean over nodes
        h_node = h.mean(dim=2)  # (B, T, D)

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(-1)  # (B, T, 1)
            h_node = h_node * mask

            # Time pooling with mask
            lengths = mask.sum(dim=1)  # (B, 1)
            z_mean = (h_node.sum(dim=1)) / (lengths + 1e-6)  # (B, D)

            # Max pooling (set masked positions to -inf) - non-inplace version
            mask_expanded = mask.squeeze(-1).unsqueeze(-1).expand_as(h_node)  # (B, T, D)
            h_masked = torch.where(mask_expanded == 1, h_node, torch.full_like(h_node, float('-inf')))
            z_max = h_masked.max(dim=1)[0]  # (B, D)
            # Replace -inf with 0 (non-inplace)
            z_max = torch.where(z_max == float('-inf'), torch.zeros_like(z_max), z_max)
        else:
            z_mean = h_node.mean(dim=1)  # (B, D)
            z_max = h_node.max(dim=1)[0]  # (B, D)

        # Concatenate mean and max
        z = torch.cat([z_mean, z_max], dim=-1)  # (B, 2D)

        # MLP to energy
        energy = self.mlp(z).squeeze(-1)  # (B,)

        return energy


class LivenessEBM(nn.Module):
    """Full EBM model for liveness detection"""

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 64,
        num_blocks: int = 6,
        num_nodes: int = 57,
        num_edges: int = 68,
        temporal_kernel: int = 5,
        dropout: float = 0.1,
        energy_hidden: int = 128,
    ):
        super().__init__()

        self.encoder = STGCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            num_nodes=num_nodes,
            num_edges=num_edges,
            temporal_kernel=temporal_kernel,
            dropout=dropout,
        )

        self.energy_head = EnergyHead(
            in_channels=hidden_channels,
            hidden_dim=energy_hidden,
        )

        self.num_nodes = num_nodes
        self.num_edges = num_edges

        # Register adjacency buffer (will be set during training)
        self.register_buffer('adjacency', torch.zeros(num_nodes, num_nodes))
        self.register_buffer('edge_index', torch.zeros(num_edges, 2).long())

    def set_graph(self, edge_index: torch.Tensor):
        """Set graph structure from edge index"""
        self.edge_index = edge_index

        # Build adjacency matrix
        adj = torch.zeros(self.num_nodes, self.num_nodes, device=edge_index.device)
        for i, j in edge_index:
            adj[i, j] = 1
            adj[j, i] = 1

        # Add self-loops
        adj = adj + torch.eye(self.num_nodes, device=edge_index.device)

        self.adjacency = adj

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features (B, T, N, C)
            mask: Valid frame mask (B, T)

        Returns:
            Energy (B,)
        """
        # Encode
        h = self.encoder(x, self.adjacency, self.edge_index)

        # Compute energy
        energy = self.energy_head(h, mask)

        return energy

    def get_edge_importance(self) -> torch.Tensor:
        """Get edge importance weights"""
        return self.encoder.get_edge_importance()


def build_adjacency(edge_index: np.ndarray, num_nodes: int = 57) -> torch.Tensor:
    """Build adjacency matrix from edge index"""
    adj = torch.zeros(num_nodes, num_nodes)
    for i, j in edge_index:
        adj[i, j] = 1
        adj[j, i] = 1
    adj = adj + torch.eye(num_nodes)  # Add self-loops
    return adj
