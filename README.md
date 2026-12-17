# IoT-IDS-transformer
A Transformer-Based Deep Learning Sequential Model for Intrusion Detection on the Internet of Things
## Overview
FCHAM is a hierarchical, resource-efficient network intrusion detection system (NIDS) designed for Internet of Things (IoT) networks. It addresses the computational constraints of edge devices and the bandwidth limits of backhaul networks through a decoupled fog-cloud design.

The fog layer executes localized spatial feature compression using a frozen variational autoencoder (VAE) and lightweight sequence encoding via a loRA-adapted transformer (r = 4, 4,096 trainable adapter parameters).
- Backhaul communication: Transmits 32-dimensional float16 latent embeddings (z_t ⊂ R³²) over MQTT, achieving over 99% payload reduction compared to raw packet streams and a 15–20× reduction compared to raw tabular feature vectors.
- Cloud Layer: Performs temporal aggregation across sliding sequence windows (w = 32) using a two-layer stacked long short-term memory (LSTM) network and issues unicast decision calibration offsets (δ_f ⊂ R^C) during localized prediction confidence drops.

## Repository Structure

```text
.
├── preprocess.py      # Zero-leakage preprocessing pipeline (fitted strictly on train split)
├── models.py          # PyTorch implementations of Fog VAE, LoRA Transformer, and Cloud LSTM
├── fog_node.py        # Edge inference worker and MQTT publisher for Raspberry Pi 4
├── cloud_node.py      # Cloud temporal aggregation worker and MQTT feedback controller
├── requirements.txt   # Core Python dependencies
└── README.md          # Project documentation
```

## Hardware & Environment Setup
System Requirements
Fog Node (Physical Evaluation): Raspberry Pi 4 Model B (8 GB RAM, Quad-core ARM Cortex-A72 @ 1.5 GHz).
Cloud Node: GPU-enabled environment (tested on NVIDIA Tesla T4 GPU, 16 GB VRAM).
Python Version: Python 3.10+
MQTT Broker: Eclipse Mosquitto (or any standard MQTT broker).
## Dependencies
Install the required packages using pip:
pip install -r requirements.txt
## Data Pipeline & Preprocessing
To prevent data leakage, all feature transformations (imputation, standardization, and one-hot encoding) are fitted strictly on the training split (preprocess.py).
Exact-Duplicate Filtering: Conflicting duplicate records are resolved prior to partitioning.
Data Partitioning: Evaluated under a fixed 60% training, 10% validation, 10% feedback calibration, and 20% test split.
No Resampling on Test Data: SMOTE and feature selection are omitted from held-out test splits to preserve real-world traffic distributions.
## Execution Workflow
1. Start the MQTT Broker
Ensure Mosquitto is running on your network:
mosquitto -v
2. Run the Cloud Aggregator Node
On the server/GPU environment, start the cloud listener:
python cloud_node.py
3. Run the Fog Inference Node
On the Raspberry Pi 4 (or local testbed), execute the fog worker:
python fog_node.py
## 🍓 Raspberry Pi 4 Deployment Guide

To deploy and benchmark the FCHAM Fog Node on physical Raspberry Pi 4 Model B hardware:

### 1. Prerequisites & System Setup
- **OS:** Raspberry Pi OS (64-bit recommended).
- **Network:** Ensure the Raspberry Pi and Cloud Server are on the same local network or reachable via IP.

### 2. Install System Dependencies & MQTT Broker
Run the following commands in the Raspberry Pi terminal:

```bash
# Update package list and install system libraries
sudo apt update && sudo apt install -y python3-pip mosquitto mosquitto-clients

# Start Mosquitto MQTT service
sudo systemctl enable mosquitto
sudo systemctl start mosquitto
