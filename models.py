
"""
FCHAM Core Neural Network Architectures (PyTorch Implementation)
---------------------------------------------------------------
Implements exact model components from sn-article.pdf:
1. Fog VAE Encoder (Eq. 2-3): Feature compression into latent bottleneck (z_t).
2. Latent Pseudo-Tokenization (Eq. 1): Partitioning z_t into K sub-vectors.
3. LoRA Attention Adapter (Eq. 4): Static low-rank adaptation (r=4, alpha_l=8).
4. Fog Transformer Encoder: Spatial sequence processing at the edge.
5. Cloud Stacked LSTM Classifier (Eq. 5-6): 2-layer temporal aggregation and decision calibration.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------
# 1. Fog Layer Modules
# -------------------------------------------------------------------

class FrozenVAEEncoder(nn.Module):
    """
    Eq. (2-3): Variational Autoencoder Encoder Bottleneck.
    Deterministic inference at the edge: z_t = mu_phi(x_tilde) in R^{d_z}.
    """
    def __init__(self, input_dim: int = 116, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        # Freeze VAE parameters for online edge deployment
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x_tilde: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z_t = self.encoder(x_tilde)
        return z_t


class LatentPseudoTokenization(nn.Module):
    """
    Eq. (1): Splits latent vector z_t in R^{d_z} into K sub-vectors (tokens)
    and projects each to embedding dimension d_model.
    """
    def __init__(self, latent_dim: int = 32, d_model: int = 64, K: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.K = K
        self.sub_dim = latent_dim // K
        
        self.projections = nn.ModuleList([
            nn.Linear(self.sub_dim, d_model) for _ in range(K)
        ])
        self.pos_embedding = nn.Parameter(torch.randn(1, K, d_model) * 0.02)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        tokens = []
        for k in range(self.K):
            tau_k = z_t[:, k * self.sub_dim : (k + 1) * self.sub_dim]
            e_k = self.projections[k](tau_k)
            tokens.append(e_k)
            
        T_t = torch.stack(tokens, dim=1) + self.pos_embedding
        return T_t


class LoRALinearProjection(nn.Module):
    """
    Eq. (4): Static LoRA Adaptation Layer: W' = W0 + (alpha_l / r) * B * A
    Applied to Query (W_Q) and Value (W_V) projection matrices.
    """
    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha_l: int = 8):
        super().__init__()
        self.r = r
        self.scaling = alpha_l / r
        
        # Frozen base projection matrix W0
        self.W0 = nn.Linear(in_features, out_features)
        self.W0.weight.requires_grad = False
        if self.W0.bias is not None:
            self.W0.bias.requires_grad = False

        # Trainable low-rank adapters B in R^{d x r}, A in R^{r x d}
        if r > 0:
            self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.W0(x)
        if self.r > 0:
            lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
            return base_out + lora_out
        return base_out


class FogTransformerEncoder(nn.Module):
    """
    Fog-side Edge Transformer Encoder with static LoRA (r=4, alpha_l=8).
    """
    def __init__(self, input_dim: int = 116, latent_dim: int = 32, d_model: int = 64, r: int = 4):
        super().__init__()
        self.vae_encoder = FrozenVAEEncoder(input_dim=input_dim, latent_dim=latent_dim)
        self.tokenizer = LatentPseudoTokenization(latent_dim=latent_dim, d_model=d_model, K=4)
        
        # LoRA Multi-Head Attention components
        self.W_Q = LoRALinearProjection(d_model, d_model, r=r, alpha_l=8)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_K.weight.requires_grad = False
        self.W_V = LoRALinearProjection(d_model, d_model, r=r, alpha_l=8)
        
        self.d_model = d_model

    def forward(self, x_tilde: torch.Tensor):
        # 1. Frozen VAE encoding
        z_t = self.vae_encoder(x_tilde)
        
        # 2. Pseudo-tokenization
        T_t = self.tokenizer(z_t)
        
        # 3. Attention projection
        Q = self.W_Q(T_t)
        K_mat = self.W_K(T_t)
        V = self.W_V(T_t)
        
        attn_scores = F.softmax(Q @ K_mat.transpose(-2, -1) / math.sqrt(self.d_model), dim=-1)
        h_t = (attn_scores @ V).mean(dim=1)
        
        return z_t, h_t


# -------------------------------------------------------------------
# 2. Cloud Layer Modules
# -------------------------------------------------------------------

class CloudStackedLSTMClassifier(nn.Module):
    """
    Eq. (5-6): Cloud-side 2-layer Stacked LSTM with Logit Calibration Offset (delta_f).
    Input shape: [Batch, w=32, d_z=32]
    """
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, num_classes: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        self.W_cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, z_seq: torch.Tensor, delta_f: torch.Tensor = None):
        # Process temporal sequence window (w=32)
        lstm_out, _ = self.lstm(z_seq)
        s_t = lstm_out[:, -1, :]  # Take last sequence state
        
        logits = self.W_cls(s_t)
        
        # Apply output logit calibration vector delta_f in R^C (Eq. 6)
        if delta_f is not None:
            logits = logits + delta_f
            
        probs = F.softmax(logits, dim=-1)
        return logits, probs
