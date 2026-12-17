
"""
FCHAM Cloud Aggregator Node Worker (GPU Server Environment)
-----------------------------------------------------------
Executes temporal sequence aggregation, threat classification, and feedback control:
1. Stacked LSTM Aggregator (Eq. 5): 2-layer LSTM (hidden_dim=64) over sliding sequence windows (w=32).
2. Calibrated Softmax Classification (Eq. 6): W_cls * s_t + b_cls + delta_f.
3. Closed-Loop Feedback Controller (Algorithm 1): Monitors block prediction confidence (C_f).
   If C_f < tau (0.85), dispatches unicast decision calibration offset (delta_f) via MQTT.
"""

import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import paho.mqtt.client as mqtt


# -------------------------------------------------------------------
# 1. Cloud Temporal Model (Exact Paper Formulas)
# -------------------------------------------------------------------

class CloudStackedLSTM(nn.Module):
    """
    Two-layer Stacked LSTM Classifier (Eq. 5 & Eq. 6 in sn-article.pdf)
    Input shape: [Batch, w=32, d_z=32]
    Hidden dim: 64, Layers: 2
    """
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        
        # Eq. (5): 2-Layer Stacked LSTM for temporal dependency modeling
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        # Output Linear Projection Layer W_cls
        self.W_cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, z_sequence: torch.Tensor, delta_f: torch.Tensor = None) -> tuple:
        # z_sequence shape: [Batch, Sequence_Window=32, Latent_Dim=32]
        lstm_out, (hn, cn) = self.lstm(z_sequence)
        
        # Take final temporal state s_t in R^(h_lstm)
        s_t = lstm_out[:, -1, :]
        
        # Base classification logits
        logits = self.W_cls(s_t)
        
        # Apply decision calibration offset if active (Eq. 6)
        if delta_f is not None:
            logits = logits + delta_f
            
        probs = F.softmax(logits, dim=-1)
        return logits, probs


# -------------------------------------------------------------------
# 2. Closed-Loop Feedback Controller & MQTT Subscriber
# -------------------------------------------------------------------

class CloudFeedbackController:
    """
    Monitors inference confidence C_f and triggers unicast delta_f updates (Algorithm 1)
    """
    def __init__(self, confidence_threshold: float = 0.85, block_size: int = 32, num_classes: int = 5):
        self.tau = confidence_threshold
        self.block_size = block_size
        self.num_classes = num_classes
        self.confidence_history = []

    def evaluate_confidence(self, probs: torch.Tensor) -> float:
        """Calculates window block confidence C_f (Algorithm 1, Line 3)."""
        max_probs, _ = torch.max(probs, dim=-1)
        mean_conf = max_probs.mean().item()
        self.confidence_history.append(mean_conf)
        
        if len(self.confidence_history) > self.block_size:
            self.confidence_history.pop(0)
            
        return float(np.mean(self.confidence_history))

    def compute_calibration_offset(self, pred_class: int) -> list:
        """
        Computes localized decision offset vector delta_f in R^C (Section 3.1.5).
        Adjusts logit offsets to stabilize decision boundary under localized shifts.
        """
        delta_f = np.zeros(self.num_classes, dtype=np.float32)
        # Shift logit score for uncertain target class
        delta_f[pred_class] += 0.25
        return delta_f.tolist()


class CloudServerWorker:
    """
    Cloud GPU worker listening for incoming fog z_t vectors over MQTT telemetry
    """
    def __init__(self, broker_address: str = "127.0.0.1", broker_port: int = 1883, 
                 latent_dim: int = 32, window_size: int = 32, num_classes: int = 5):
        
        self.broker_address = broker_address
        self.broker_port = broker_port
        self.window_size = window_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model & Controller Initialization
        self.model = CloudStackedLSTM(input_dim=latent_dim, hidden_dim=64, num_classes=num_classes).to(self.device)
        self.model.eval()
        self.controller = CloudFeedbackController(confidence_threshold=0.85, num_classes=num_classes)
        
        # Sliding sequence window buffer per fog node
        self.fog_buffers = {}
        
        # MQTT Telemetry Setup
        self.mqtt_client = mqtt.Client(client_id="fcham_cloud_server")
        self.mqtt_client.on_connect = self._on_connect
        self.mqtt_client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc):
        print(f"[Cloud Server] Connected to MQTT Broker at {self.broker_address}:{self.broker_port} (Code: {rc})")
        # Subscribe to fog telemetry channel
        self.mqtt_client.subscribe("fcham/fog/uplink")

    def _on_message(self, client, userdata, msg):
        """Processes incoming 32-dim z_t vector from Fog node."""
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            z_t = payload.get("z_t", [])
            node_id = payload.get("node_id", "default_fog_node")
            
            if len(z_t) > 0:
                self._process_latent_vector(node_id, z_t)
        except Exception as err:
            print(f"[Cloud Server] Error parsing fog telemetry packet: {err}")

    def _process_latent_vector(self, node_id: str, z_t: list):
        if node_id not in self.fog_buffers:
            self.fog_buffers[node_id] = []
            
        self.fog_buffers[node_id].append(z_t)
        
        # Execute Stacked LSTM inference when sliding window (w=32) is ready
        if len(self.fog_buffers[node_id]) >= self.window_size:
            seq_data = np.array(self.fog_buffers[node_id][-self.window_size:], dtype=np.float32)
            seq_tensor = torch.tensor(seq_data, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            t_start = time.perf_counter()
            with torch.no_grad():
                logits, probs = self.model(seq_tensor)
            gpu_latency_ms = (time.perf_counter() - t_start) * 1000.0
            
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = self.controller.evaluate_confidence(probs)
            
            print(f"[Cloud Server] Node: {node_id} | Class: {pred_class} | Confidence C_f: {confidence:.4f} | Latency: {gpu_latency_ms:.3f} ms")
            
            # Check Algorithm 1 trigger condition: C_f < tau
            if confidence < self.controller.tau:
                delta_f = self.controller.compute_calibration_offset(pred_class)
                feedback_packet = {
                    "delta_f": delta_f,
                    "target_node": node_id,
                    "timestamp": time.time()
                }
                # Unicast decision calibration offset vector to fog node (~128 bytes payload)
                self.mqtt_client.publish("fcham/cloud/feedback", json.dumps(feedback_packet), qos=1)
                print(f"[Cloud Server] Low confidence alert (C_f = {confidence:.3f} < {self.controller.tau})! Dispatched delta_f calibration offset.")

    def start(self):
        self.mqtt_client.connect(self.broker_address, self.broker_port, keepalive=60)
        print(f"[Cloud Server] Listening for fog telemetry on GPU ({self.device})...")
        self.mqtt_client.loop_forever()


if __name__ == "__main__":
    print("=== Starting FCHAM Cloud Aggregator Server Worker ===")
    cloud_worker = CloudServerWorker(broker_address="localhost", latent_dim=32, window_size=32, num_classes=5)
    cloud_worker.start()
