"""
bao/tcnn.py — Tree Convolutional Neural Network (TCNN) for Bao.

Architecture matches Figure 5 of Marcus et al., SIGMOD 2021:
  Input (FEAT_DIM=23)
    → TreeConvLayer(23→256)  [concat node + left + right, then linear + LayerNorm + ReLU]
    → TreeConvLayer(256→128)
    → TreeConvLayer(128→64)
    → Dynamic pooling (element-wise max over all node outputs)  [64]
    → Linear(64→32) + LayerNorm(32) + ReLU
    → Linear(32→1)   [scalar: log-space performance prediction, seconds]

Tree convolution processes each tree in post-order (bottom-up): children are
computed before parents, so parent nodes can use their children's outputs as
contextual features.  Null nodes (binarization pads) contribute zero vectors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from bao.vectorizer import FEAT_DIM


# ------------------------------------------------------------------
# Tree convolution layer
# ------------------------------------------------------------------

class TreeConvLayer(nn.Module):
    """
    One layer of tree convolution.

    For each node, concatenates [node_feat, left_child_output, right_child_output]
    and passes it through a Linear + LayerNorm + ReLU.  Processing happens
    bottom-up along the post-order index list supplied by the caller.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        # Concat: [node (in_dim) | left_child_output (out_dim) | right_child_output (out_dim)]
        # Children use THIS layer's already-computed outputs (bottom-up post-order),
        # so their feature dimension is out_dim, not in_dim.
        self.linear  = nn.Linear(in_dim + 2 * out_dim, out_dim)
        self.norm    = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def forward(
        self,
        node_feats:  torch.Tensor,   # [N, in_dim]
        left_idxs:   torch.Tensor,   # [N]  (long, -1 = null)
        right_idxs:  torch.Tensor,   # [N]  (long, -1 = null)
        postorder:   list[int],
    ) -> torch.Tensor:               # [N, out_dim]

        N = node_feats.shape[0]
        null_out = node_feats.new_zeros(self.out_dim)
        outputs  = node_feats.new_zeros(N, self.out_dim)

        for idx in postorder:
            l = int(left_idxs[idx])
            r = int(right_idxs[idx])
            lf = outputs[l] if l >= 0 else null_out
            rf = outputs[r] if r >= 0 else null_out
            inp = torch.cat([node_feats[idx], lf, rf])          # [in_dim * 3]
            outputs[idx] = F.relu(self.norm(self.linear(inp)))

        return outputs


# ------------------------------------------------------------------
# Full BaoNet
# ------------------------------------------------------------------

class BaoNet(nn.Module):
    """
    Tree CNN for predicting query plan performance (log-space, seconds).

    Default hyperparameters match the paper:
        conv_dims = (256, 128, 64)
        fc_dims   = (32, 1)
    """

    def __init__(
        self,
        in_features:  int   = FEAT_DIM,
        conv_dims:    tuple = (256, 128, 64),
        fc_dims:      tuple = (32, 1),
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()

        # --- Tree convolution layers ---
        self.conv_layers    = nn.ModuleList()
        self.conv_dropouts  = nn.ModuleList()
        d = in_features
        for out_d in conv_dims:
            self.conv_layers.append(TreeConvLayer(d, out_d))
            self.conv_dropouts.append(nn.Dropout(p=dropout_rate))
            d = out_d

        # --- Fully connected layers (after dynamic pooling) ---
        self.fc_layers   = nn.ModuleList()
        self.fc_norms    = nn.ModuleList()
        self.fc_dropouts = nn.ModuleList()
        for i, out_d in enumerate(fc_dims):
            self.fc_layers.append(nn.Linear(d, out_d))
            if i < len(fc_dims) - 1:
                self.fc_norms.append(nn.LayerNorm(out_d))
                self.fc_dropouts.append(nn.Dropout(p=dropout_rate))
            d = out_d

    def forward(
        self,
        node_feats: torch.Tensor,   # [N, FEAT_DIM]
        left_idxs:  torch.Tensor,   # [N]
        right_idxs: torch.Tensor,   # [N]
        postorder:  list[int],
    ) -> torch.Tensor:              # scalar
        x = node_feats

        # --- Tree convolution + per-layer dropout ---
        for conv, drop in zip(self.conv_layers, self.conv_dropouts):
            x = drop(conv(x, left_idxs, right_idxs, postorder))

        # --- Dynamic pooling: element-wise max over all node outputs ---
        pooled = x.max(dim=0).values               # [last_conv_dim]

        # --- FC layers + per-hidden-layer dropout ---
        h = pooled
        drop_iter = iter(self.fc_dropouts)
        for i, fc in enumerate(self.fc_layers):
            h = fc(h)
            if i < len(self.fc_layers) - 1:
                h = next(drop_iter)(F.relu(self.fc_norms[i](h)))

        return h.squeeze()     # scalar
