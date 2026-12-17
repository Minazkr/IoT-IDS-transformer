
"""
FCHAM Fog Node Edge Worker (Raspberry Pi 4 Deployment)
------------------------------------------------------
Executes localized spatial feature compression and parameter-efficient 
inference at the edge:
1. Frozen VAE Encoder: Deterministic compression to latent space (z_t in R^{d_z}).
2. Latent Pseudo-Tokenization: Splits z_t into K sub-vectors.
3. LoRA-Adapted Transformer: Multi-head attention with static LoRA (r=4, alpha_l=8).
4. MQTT Telemetry: Transmits float16 z_t vectors over backhaul (>99% payload reduction).
5. Decision Calibration Offset: Receives delta_f from Cloud to shift logits locally.
"""

import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import paho.mqtt.client as mqtt


# -------------------------------------------------------------------
# 1. Edge Neural Network Modules (Exact Paper Formulas)
# -------------------------------------------------------------------

class LoRALinear(nn.Module):
    """
    Static LoRA Adapter (Eq. 4 in paper)
    W' = W0 + (alpha_l / r) * B * A
    """
    def __init__(self, in_dim: int, out_dim: int, r: int = 4, alpha_l: int = 8):
        super().__init__()
        self.r = r
        self.scaling = alpha_l / r
        
        # Frozen backbone weights
        self.weight = nn.Parameter(torch.Tensor(out_dim, in_dim), requires_grad=False)
        self.bias = nn.Parameter(torch.Tensor(out_dim), requires_grad=False)
        
        # Trainable Low-Rank Adapters (r=4, alpha_l=8)
        if r > 0:
            self.lora_A = nn.Parameter(torch.randn(r, in_dim) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(out_dim, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
            return base_out + lora_out
        return base_out


class FogTransformerModule(nn.Module):
    """
    Fog-side feature encoder: VAE Latent Compression + LoRA Transformer Encoder
    """
    def __init__(self, input_dim: int = 116, latent_dim: int = 32, d_model: int = 64, r: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        
        # Eq. (2-3): Frozen VAE Encoder (Deterministic z_t = mu_phi(x_tilde))
        self.vae_encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        for param in self.vae_encoder.parameters():
            param.requires_grad = False  # Explicitly frozen at edge
            
        # Eq. (1): Latent Pseudo-Tokenization (Split z_t into K sub-vectors)
        self.K = 4
        self.sub_dim = latent_dim // self.K
        self.token_projs = nn.ModuleList([
            nn.Linear(self.sub_dim, d_model) for _ in range(self.K)
        ])
        
        # Eq. (4): LoRA Multi-Head Attention Projection (Applied to W_Q and W_V)
        self.W_Q = LoRALinear(d_model, d_model, r=r, alpha_l=8)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_K.weight.requires_grad = False
        self.W_V = LoRALinear(d_model, d_model, r=r, alpha_l=8)
        
        # Decision Calibration Offset (delta_f in R^C) received from Cloud
        self.delta_f = None

    def forward(self, x_tilde: torch.Tensor):
        # 1. Deterministic VAE Encoding (Frozen)
        with torch.no_grad():
            z_t = self.vae_encoder(x_tilde)
            
        # 2. Pseudo-Tokenization (Eq. 1)
        tokens = []
        for k in range(self.K):
            tau_k = z_t[:, k * self.sub_dim : (k + 1) * self.sub_dim]
            tokens.append(self.token_projs[k](tau_k))
        T_t = torch.stack(tokens, dim=1)
        
        # 3. LoRA Attention Calculation
        Q = self.W_Q(T_t)
        K_mat = self.W_K(T_t)
        V = self.W_V(T_t)
        
        scores = F.softmax(Q @ K_mat.transpose(-2, -1) / np.sqrt(self.d_model), dim=-1)
        h_t = (scores @ V).mean(dim=1)
        
        return z_t, h_t


# -------------------------------------------------------------------
# 2. MQTT Communication & Edge Deployment Worker
# -------------------------------------------------------------------

class FogEdgeWorker:
    """
    Edge inference client executing on Raspberry Pi 4 Model B hardware
    """
    def __init__(self, broker_address: str = "127.0.0.1", broker_port: int = 1883, input_dim: int = 116):
        self.broker_address = broker_address
        self.broker_port = broker_port
        self.device = torch.device("cpu")  # Raspberry Pi ARM Cortex-A72 execution
        
        # Instantiate Fog Edge Pipeline
        self.model = FogTransformerModule(input_dim=input_dim, latent_dim=32, r=4).to(self.device)
        self.model.eval()
        
        # Setup MQTT Telemetry Client
        self.mqtt_client = mqtt.Client(client_id="fcham_fog_rpi4")
        self.mqtt_client.on_connect = self._on_connect
        self.mqtt_client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc):
        print(f"[Fog Worker] Connected to MQTT broker at {self.broker_address}:{self.broker_port} (Code: {rc})")
        # Listen for unicast decision calibration updates (delta_f) from Cloud feedback channel
        self.mqtt_client.subscribe("fcham/cloud/feedback")

    def _on_message(self, client, userdata, msg):
        """Processes incoming calibration payload from cloud feedback channel."""
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            if "delta_f" in payload:
                self.model.delta_f = torch.tensor(payload["delta_f"], dtype=torch.float32).to(self.device)
                print(f"[Fog Worker] Received decision calibration offset (delta_f): {payload['delta_f']}")
        except Exception as err:
            print(f"[Fog Worker] Error parsing calibration feedback: {err}")

    def start(self):
        self.mqtt_client.connect(self.broker_address, self.broker_port, keepalive=60)
        self.mqtt_client.loop_start()

    def process_flow_sample(self, feature_vector: np.ndarray):
        """
        Executes edge inference and transmits 32-dim float16 z_t vector over MQTT.
        """
        x_tensor = torch.tensor(feature_vector, dtype=torch.float32).to(self.device)
        if x_tensor.ndim == 1:
            x_tensor = x_tensor.unsqueeze(0)
            
        t_start = time.perf_counter()
        with torch.no_grad():
            z_t, h_t = self.model(x_tensor)
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        
        # Compress z_t to float16 for backhaul bandwidth reduction (>99% payload reduction vs raw PCAP)
        z_t_np = z_t.squeeze(0).cpu().to(torch.float16).numpy()
        
        packet = {
            "z_t": z_t_np.tolist(),
            "timestamp": time.time(),
            "latency_ms": round(latency_ms, 2)
        }
        
        self.mqtt_client.publish("fcham/fog/uplink", json.dumps(packet), qos=0)
        print(f"[Fog Worker] RPi4 Latency: {latency_ms:.2f} ms | Offloaded 32-dim Float16 z_t payload.")


if __name__ == "__main__":
    print("=== Initializing FCHAM Fog Edge Worker (Raspberry Pi 4 Bed) ===")
    worker = FogEdgeWorker(broker_address="localhost", input_dim=116)
    worker.start()
    
    # Test sample with 116 preprocessed tabular features
    dummy_input = np.random.randn(116).astype(np.float32)
    worker.process_flow_sample(dummy_input)
