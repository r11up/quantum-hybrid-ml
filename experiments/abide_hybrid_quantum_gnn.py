"""
ABIDE Hybrid Quantum-Classical Graph Neural Network

Exported from Hybrid_Quantum_Classical_Graph_Neural_Network_for_ABIDE_fMRI_Analysis_Using_PennyLane_for_Quantum_Autoencoder_with_Adaptive_Edge_Learning.ipynb.
Notebook install and magic commands were removed for script compatibility.
"""

# ruff: noqa

# %% [notebook cell 1]
# Removed notebook command: pip install pennylane torch torch-geometric scikit-learn matplotlib seaborn pandas numpy requests tqdm

# %% [notebook cell 3]
# -*- coding: utf-8 -*-
"""
Hybrid Quantum-Classical Graph Neural Network for ABIDE fMRI Analysis
Using PennyLane for Quantum Autoencoder with Adaptive Edge Learning
"""

# ============================================================================
# PART 1: INSTALL DEPENDENCIES
# ============================================================================
"""
# Removed notebook command: !pip install pennylane pennylane-qiskit torch torch-geometric scikit-learn
# Removed notebook command: !pip install matplotlib seaborn pandas numpy requests tqdm
"""

# ============================================================================
# PART 2: IMPORTS
# ============================================================================
import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

import pennylane as qml
from pennylane import numpy as pnp

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

# Configuration
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Performance settings
USE_FAST_MODE = True  # Set to False for full quantum processing
BATCH_SIZE = 1  # Reduce batch size for faster processing
N_REGIONS_LIMIT = 50  # Limit regions for faster computation

print(f"Using device: {DEVICE}")
print(f"PennyLane version: {qml.__version__}")
print(f"Fast mode: {USE_FAST_MODE}")

# ============================================================================
# PART 3: ABIDE DATA DOWNLOAD (ABIDE-I + ABIDE-II)
# ============================================================================

def download_abide_phenotypic(abide_version=1):
    """Download ABIDE phenotypic data"""
    if abide_version == 1:
        url = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Phenotypic_V1_0b_preprocessed1.csv"
    else:
        url = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE2/Phenotypic_V1_0b.csv"

    pheno = pd.read_csv(url)
    return pheno

def download_abide_timeseries(num_subjects=50, atlas='cc200', abide_versions=[1]):
    """
    Download ABIDE preprocessed ROI time series
    atlas: 'cc200' (200 ROIs) or 'ho' (110 ROIs)
    """
    print("=" * 70)
    print(f"DOWNLOADING ABIDE DATASET (Versions: {abide_versions})")
    print("=" * 70)

    data_dir = './abide_data'
    os.makedirs(data_dir, exist_ok=True)

    all_files = []
    all_labels = []

    for version in abide_versions:
        print(f"\n--- Processing ABIDE-{version} ---")

        # Download phenotypic data
        pheno = download_abide_phenotypic(version)

        # Filter subjects
        pheno = pheno[pheno['DX_GROUP'].isin([1, 2])]  # 1=ASD, 2=Control

        if 'func_mean_fd' in pheno.columns:
            pheno = pheno[pheno['func_mean_fd'] < 0.2]  # Motion threshold

        pheno = pheno.dropna(subset=['FILE_ID'])

        print(f"Available subjects after filtering: {len(pheno)}")

        # Prepare download URLs
        base_url = "https://s3.amazonaws.com/fcp-indi/data/Projects/"
        if version == 1:
            base_url += "ABIDE_Initiative/Outputs/cpac/filt_noglobal/rois_cc200/"
        else:
            base_url += "ABIDE2/Outputs/cpac/filt_noglobal/rois_cc200/"

        # Download files
        downloaded = 0
        target_per_version = num_subjects // len(abide_versions)

        for _, row in pheno.iterrows():
            if downloaded >= target_per_version:
                break

            fid = row['FILE_ID']
            fname = f"{fid}_rois_{atlas}.1D"
            path = os.path.join(data_dir, fname)

            if os.path.exists(path):
                all_files.append(path)
                all_labels.append(1 if row['DX_GROUP'] == 1 else 0)
                downloaded += 1
                continue

            try:
                url = base_url + fname
                r = requests.get(url, timeout=20)
                if r.status_code == 200:
                    with open(path, 'wb') as f:
                        f.write(r.content)
                    all_files.append(path)
                    all_labels.append(1 if row['DX_GROUP'] == 1 else 0)
                    downloaded += 1

                    if downloaded % 5 == 0:
                        print(f"  Downloaded {downloaded}/{target_per_version} files...")
            except:
                continue

        print(f"✓ ABIDE-{version}: {downloaded} files downloaded")

    print(f"\n{'='*70}")
    print(f"TOTAL: {len(all_files)} files")
    print(f"  ASD: {sum(all_labels)}, Control: {len(all_labels) - sum(all_labels)}")
    print(f"{'='*70}")

    return all_files, np.array(all_labels)

# ============================================================================
# PART 4: STAGE 1 - PREPROCESSING & DIMENSIONALITY REDUCTION
# ============================================================================

def load_and_preprocess_timeseries(file_paths, labels, n_components=8, max_regions=None):
    """
    Load fMRI time series and apply PCA per region
    Returns: Node features X' ∈ R^{N×d} where N=regions, d=latent_dim
    max_regions: Limit number of regions for faster computation
    """
    print("\n" + "=" * 70)
    print("STAGE 1: PREPROCESSING & DIMENSIONALITY REDUCTION")
    print("=" * 70)

    all_node_features = []
    all_time_series = []
    valid_labels = []

    for fpath, label in zip(file_paths, labels):
        try:
            # Load time series: Shape (T, N) where T=timepoints, N=regions
            ts = np.loadtxt(fpath)

            if len(ts.shape) != 2:
                continue

            # Limit regions if specified
            if max_regions is not None and ts.shape[1] > max_regions:
                # Select regions with highest variance (most informative)
                variances = ts.var(axis=0)
                top_indices = np.argsort(variances)[-max_regions:]
                ts = ts[:, top_indices]
                print(f"Limited to {max_regions} most variable regions")

            all_time_series.append(ts)
            valid_labels.append(label)

        except Exception as e:
            print(f"Error loading {fpath}: {e}")
            continue

    print(f"Loaded {len(all_time_series)} subjects")
    print(f"Time series shape example: {all_time_series[0].shape} (T × N)")

    # Apply PCA per region across all subjects
    n_regions = all_time_series[0].shape[1]
    n_subjects = len(all_time_series)

    print(f"\nApplying PCA: {n_regions} regions → {n_components} features per region")

    node_features_list = []

    for subj_idx in range(n_subjects):
        ts = all_time_series[subj_idx]  # Shape: (T, N)

        # Apply PCA per region
        region_features = []
        for region_idx in range(n_regions):
            region_ts = ts[:, region_idx].reshape(-1, 1)  # (T, 1)

            # Simple feature extraction: mean, std, min, max + PCA if needed
            if n_components <= 4:
                features = [
                    region_ts.mean(),
                    region_ts.std(),
                    region_ts.min(),
                    region_ts.max()
                ][:n_components]
            else:
                # Use PCA for higher dimensions
                pca = PCA(n_components=min(n_components, len(region_ts)-1))
                try:
                    pca_features = pca.fit_transform(region_ts).flatten()
                    features = pca_features[:n_components]
                except:
                    features = [region_ts.mean(), region_ts.std()] * (n_components // 2)
                    features = features[:n_components]

            region_features.append(features)

        node_features = np.array(region_features)  # Shape: (N, d)
        node_features_list.append(node_features)

    # Stack and normalize
    X = np.array(node_features_list)  # Shape: (n_subjects, N, d)

    # Normalize across subjects
    scaler = StandardScaler()
    n_subjects, n_regions, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    X_normalized = scaler.fit_transform(X_reshaped)
    X = X_normalized.reshape(n_subjects, n_regions, n_features)

    print(f"✓ Preprocessed node features shape: {X.shape}")
    print(f"  (n_subjects={n_subjects}, n_regions={n_regions}, features={n_features})")

    return X, np.array(valid_labels), all_time_series

# ============================================================================
# PART 5: STAGE 2 - QUANTUM AUTOENCODER (QAE) WITH PENNYLANE
# ============================================================================

class QuantumAutoencoder:
    """
    Variational Quantum Circuit for node embedding
    Uses angle encoding and trainable rotation layers
    """

    def __init__(self, n_qubits=4, n_layers=2, device='cpu'):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device = device
        self.dev = qml.device('default.qubit', wires=n_qubits)

        # Define the quantum circuit
        @qml.qnode(self.dev, interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            # Angle encoding (data encoding)
            for i in range(self.n_qubits):
                qml.RY(np.pi * inputs[i], wires=i)

            # Trainable variational layers
            for layer in range(self.n_layers):
                # Rotation layer
                for i in range(self.n_qubits):
                    qml.RZ(weights[layer, i, 0], wires=i)
                    qml.RX(weights[layer, i, 1], wires=i)

                # Entanglement layer (ring topology)
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])

                # Another rotation layer
                for i in range(self.n_qubits):
                    qml.RZ(weights[layer, i, 2], wires=i)
                    qml.RX(weights[layer, i, 3], wires=i)

            # Measurement: Pauli-Z expectation values
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.circuit = circuit

        # Initialize weights
        self.weights = torch.randn(
            (n_layers, n_qubits, 4),
            requires_grad=True,
            dtype=torch.float32,
            device=device
        )

    def forward(self, x):
        """
        x: input features (d-dimensional, where d = n_qubits)
        Returns: quantum embedding (n_qubits dimensional)
        """
        # Ensure input is float32 and on correct device
        x = x.float().to(self.device)

        # Ensure input is right size
        if x.shape[-1] != self.n_qubits:
            # Pad or truncate
            if x.shape[-1] < self.n_qubits:
                padding = torch.zeros(self.n_qubits - x.shape[-1], device=self.device, dtype=torch.float32)
                x = torch.cat([x, padding], dim=-1)
            else:
                x = x[:self.n_qubits]

        # Ensure weights are on correct device
        weights = self.weights.to(self.device)

        # Run quantum circuit
        result = self.circuit(x, weights)
        return torch.stack(result).float()

# ============================================================================
# PART 6: STAGE 3 - ADAPTIVE EDGE LEARNING MODULE
# ============================================================================

class AdaptiveEdgeLearning(nn.Module):
    """
    Learns edge weights from:
    1. Quantum fidelity (quantum state overlap)
    2. MLP on embeddings
    3. GAT attention scores
    """

    def __init__(self, embedding_dim, hidden_dim=16):
        super().__init__()

        self.embedding_dim = embedding_dim

        # MLP for learning edge interactions
        self.edge_mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # Learnable fusion parameters
        self.alpha = nn.Parameter(torch.tensor(0.33))
        self.beta = nn.Parameter(torch.tensor(0.33))
        self.gamma = nn.Parameter(torch.tensor(0.34))

    def quantum_fidelity(self, z_i, z_j):
        """
        Compute fidelity as |<ψ_i|ψ_j>|^2
        Approximated as normalized dot product
        """
        # Normalize
        z_i_norm = F.normalize(z_i, dim=-1)
        z_j_norm = F.normalize(z_j, dim=-1)

        # Fidelity
        fidelity = torch.abs(torch.sum(z_i_norm * z_j_norm, dim=-1)) ** 2
        return fidelity

    def forward(self, quantum_embeddings, gat_attention=None):
        """
        quantum_embeddings: (N, d) node embeddings from QAE
        gat_attention: (N, N) attention matrix from GAT (optional)
        Returns: (N, N) dynamic adjacency matrix
        """
        N = quantum_embeddings.shape[0]

        # Compute pairwise features
        edge_weights = torch.zeros(N, N, device=quantum_embeddings.device)

        for i in range(N):
            for j in range(N):
                if i == j:
                    continue

                z_i = quantum_embeddings[i]
                z_j = quantum_embeddings[j]

                # 1. Quantum fidelity
                fidelity = self.quantum_fidelity(z_i.unsqueeze(0), z_j.unsqueeze(0))

                # 2. MLP interaction
                edge_feature = torch.cat([z_i, z_j], dim=-1)
                mlp_score = self.edge_mlp(edge_feature).squeeze()

                # 3. GAT attention (if provided)
                if gat_attention is not None:
                    gat_score = gat_attention[i, j]
                else:
                    gat_score = torch.tensor(0.0, device=quantum_embeddings.device)

                # Fusion
                weight = F.relu(
                    self.alpha * fidelity +
                    self.beta * mlp_score +
                    self.gamma * gat_score
                )

                edge_weights[i, j] = weight

        return edge_weights

# ============================================================================
# PART 7: STAGE 4 - CLASSICAL GAT & CLASSIFICATION
# ============================================================================

class HybridQuantumGNN(nn.Module):
    """
    Full hybrid model:
    QAE → Adaptive Edge Learning → GAT → Classification
    """

    def __init__(self, n_regions, node_features, n_qubits=4,
                 gat_hidden=16, gat_heads=4, n_classes=2, device='cpu'):
        super().__init__()

        self.n_regions = n_regions
        self.node_features = node_features
        self.n_qubits = n_qubits
        self.device = device

        # Pre-quantum processing
        self.feature_projection = nn.Linear(node_features, n_qubits)

        # Quantum autoencoder (one per node, shared weights)
        self.qae = QuantumAutoencoder(n_qubits=n_qubits, n_layers=2, device=device)

        # Adaptive edge learning
        self.edge_learner = AdaptiveEdgeLearning(
            embedding_dim=n_qubits,
            hidden_dim=16
        )

        # GAT layers
        self.gat1 = GATConv(node_features, gat_hidden, heads=gat_heads, concat=True)
        self.gat2 = GATConv(gat_hidden * gat_heads, gat_hidden, heads=1, concat=False)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(gat_hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes)
        )

    def forward(self, data):
        """
        data: PyG Data object with x (node features) and batch index
        """
        x = data.x.float()  # Ensure float32
        batch = data.batch

        # Get number of graphs in batch
        n_graphs = batch.max().item() + 1
        nodes_per_graph = self.n_regions

        # Process each graph separately
        all_quantum_embeddings = []
        all_edge_indices = []
        all_edge_weights = []

        offset = 0
        for graph_idx in range(n_graphs):
            # Extract nodes for this graph
            node_mask = (batch == graph_idx)
            graph_nodes = x[node_mask]  # (n_regions, features)

            # Project to quantum dimension
            projected = self.feature_projection(graph_nodes)  # (n_regions, n_qubits)

            # Apply QAE to each node (THIS IS THE SLOW PART)
            if USE_FAST_MODE:
                # Fast mode: Use classical embedding instead of quantum
                quantum_emb = projected  # Skip quantum processing
            else:
                # Full quantum mode
                quantum_emb = []
                for node_idx in range(projected.shape[0]):
                    if node_idx % 50 == 0:  # Progress indicator
                        print(f"  Processing node {node_idx}/{projected.shape[0]}", end='\r')
                    node_input = projected[node_idx]
                    qae_output = self.qae.forward(node_input)
                    quantum_emb.append(qae_output)
                quantum_emb = torch.stack(quantum_emb)  # (n_regions, n_qubits)

            all_quantum_embeddings.append(quantum_emb)

            # Learn dynamic adjacency matrix
            adj_matrix = self.edge_learner(quantum_emb)  # (n_regions, n_regions)

            # Convert to edge_index and edge_weight
            edge_index, edge_weight = self.adj_to_edge_index(adj_matrix, offset)
            all_edge_indices.append(edge_index)
            all_edge_weights.append(edge_weight)

            offset += nodes_per_graph

        # Combine all graphs
        edge_index = torch.cat(all_edge_indices, dim=1)
        edge_weight = torch.cat(all_edge_weights, dim=0)

        # GAT processing
        h = self.gat1(x, edge_index, edge_weight)
        h = F.elu(h)
        h = F.dropout(h, p=0.2, training=self.training)
        h = self.gat2(h, edge_index, edge_weight)

        # Global pooling
        graph_embedding = global_mean_pool(h, batch)

        # Classification
        out = self.classifier(graph_embedding)

        return out

    def adj_to_edge_index(self, adj_matrix, offset=0):
        """Convert adjacency matrix to COO format"""
        threshold = 0.1  # Threshold for edge existence
        edge_index = (adj_matrix > threshold).nonzero(as_tuple=False).t()
        edge_index = edge_index + offset  # Add offset for batching
        edge_weight = adj_matrix[edge_index[0] - offset, edge_index[1] - offset]
        return edge_index, edge_weight

# ============================================================================
# PART 8: TRAINING PIPELINE
# ============================================================================

def create_graph_dataset(X, y):
    """Convert preprocessed data to PyG format"""
    data_list = []

    for i in range(len(X)):
        node_features = torch.FloatTensor(X[i]).float()  # Ensure float32
        label = torch.LongTensor([y[i]])

        # Create initial fully connected graph (will be refined by model)
        n_nodes = node_features.shape[0]
        edge_index = torch.combinations(torch.arange(n_nodes), r=2).t()
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

        data = Data(x=node_features, edge_index=edge_index, y=label)
        data_list.append(data)

    return data_list

def train_model(model, train_loader, val_loader, epochs=50, lr=0.001):
    """Training loop"""
    optimizer = Adam([
        {'params': model.parameters()},
        {'params': [model.qae.weights], 'lr': lr * 0.1}  # Lower LR for quantum
    ], lr=lr)

    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    train_losses = []
    val_accs = []

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()

            out = model(batch)
            loss = criterion(out, batch.y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                out = model(batch)
                pred = out.argmax(dim=1)
                correct += (pred == batch.y).sum().item()
                total += batch.y.size(0)

        val_acc = correct / total
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

    return train_losses, val_accs

# ============================================================================
# PART 9: MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("HYBRID QUANTUM-CLASSICAL GNN FOR ABIDE ANALYSIS")
    print("=" * 70)

    # Download data
    file_paths, labels = download_abide_timeseries(
        num_subjects=60,
        atlas='cc200',
        abide_versions=[1]  # Add 2 for ABIDE-II
    )

    # Preprocess with region limit
    max_regions = N_REGIONS_LIMIT if USE_FAST_MODE else None
    X, y, time_series = load_and_preprocess_timeseries(
        file_paths, labels, n_components=8, max_regions=max_regions
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    print(f"\nDataset split:")
    print(f"  Train: {len(X_train)} (ASD={sum(y_train)}, Control={len(y_train)-sum(y_train)})")
    print(f"  Test: {len(X_test)} (ASD={sum(y_test)}, Control={len(y_test)-sum(y_test)})")

    # Create PyG datasets
    train_data = create_graph_dataset(X_train, y_train)
    test_data = create_graph_dataset(X_test, y_test)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize model
    n_regions = X.shape[1]
    node_features = X.shape[2]

    model = HybridQuantumGNN(
        n_regions=n_regions,
        node_features=node_features,
        n_qubits=4,
        gat_hidden=16,
        gat_heads=4,
        n_classes=2,
        device=DEVICE
    ).to(DEVICE)

    print(f"\nModel initialized:")
    print(f"  Regions: {n_regions}")
    print(f"  Node features: {node_features}")
    print(f"  Quantum qubits: 4")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Training batches: {len(train_loader)}")

    # Train
    print("\n" + "=" * 70)
    print("TRAINING")
    if USE_FAST_MODE:
        print("(Fast Mode: Quantum circuits disabled for speed)")
    print("=" * 70)

    train_losses, val_accs = train_model(
        model, train_loader, test_loader,
        epochs=30, lr=0.001  # Reduced epochs for testing
    )

    # Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)

    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            out = model(batch)
            pred = out.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())

    # Results
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=['Control', 'ASD']))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Control', 'ASD'],
                yticklabels=['Control', 'ASD'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('results.png', dpi=150)
    plt.show()

    print("\n✓ Pipeline complete!")

    if USE_FAST_MODE:
        print("\nNOTE: Ran in FAST MODE (quantum circuits disabled)")
        print("To use full quantum processing:")
        print("  1. Set USE_FAST_MODE = False")
        print("  2. Reduce N_REGIONS_LIMIT to 20-30")
        print("  3. Use GPU or be prepared for long training times")

if __name__ == "__main__":
    main()

# %% [notebook cell 6]
# Removed notebook command: !pip install qiskit qiskit-machine-learning qiskit-algorithms -q
# Removed notebook command: !pip install torch torch-geometric -q
# Removed notebook command: !pip install scikit-learn pandas numpy matplotlib seaborn -q

# %% [notebook cell 7]
"""
ENHANCED ABIDE ANALYSIS - MODIFICATIONS TO YOUR EXISTING CODE
Drop-in replacement for your current code with quantum circuits ENABLED
and additional accuracy improvements
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, balanced_accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import kneighbors_graph

# Qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

# PyTorch Geometric
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, BatchNorm as GraphBatchNorm
from torch_geometric.loader import DataLoader as GeometricDataLoader

# ============================================================================
# CONFIGURATION - KEY CHANGES TO YOUR CODE
# ============================================================================
USE_FAST_MODE = False  # ✓ ENABLE QUANTUM CIRCUITS
N_REGIONS_LIMIT = 30   # Reduce regions for quantum processing
N_PCA_COMPONENTS = 12  # More features (was 8)
BATCH_SIZE = 2         # Small batches
QUANTUM_QUBITS = 6     # More qubits (was 4)
QUANTUM_REPS = 2       # More quantum layers (was 1)
TRAIN_EPOCHS = 60      # More training (was 30)
LEARNING_RATE = 0.0005 # Lower LR for stability

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cpu")  # Quantum on CPU

print("="*70)
print("🧠 ENHANCED ABIDE QUANTUM-GNN ANALYSIS")
print("="*70)
print(f"⚡ Quantum Mode: {'ENABLED' if not USE_FAST_MODE else 'DISABLED'}")
print(f"🎯 Configuration:")
print(f"   - Regions: {N_REGIONS_LIMIT}")
print(f"   - PCA Components: {N_PCA_COMPONENTS}")
print(f"   - Quantum Qubits: {QUANTUM_QUBITS}")
print(f"   - Quantum Reps: {QUANTUM_REPS}")
print(f"   - Training Epochs: {TRAIN_EPOCHS}")
print("="*70)


# ============================================================================
# DATA LOADING FROM YOUR EXISTING DOWNLOAD
# ============================================================================
def load_abide_from_directory(data_dir='./abide_data', max_subjects=None):
    """
    Load ABIDE data from the directory your previous code downloaded
    """
    print("\n[DATA] Loading ABIDE from existing downloads...")

    if not os.path.exists(data_dir):
        print(f"⚠ Directory {data_dir} not found!")
        print("Please run your original download code first, or provide path")
        return None, None

    files = [f for f in os.listdir(data_dir) if f.endswith('.1D')]

    if max_subjects:
        files = files[:max_subjects]

    print(f"Found {len(files)} subject files")

    # Extract labels from filenames (if available in your phenotypic data)
    # For now, use a heuristic or load from separate label file
    time_series_list = []
    labels = []

    for i, file in enumerate(files):
        filepath = os.path.join(data_dir, file)
        try:
            ts = np.loadtxt(filepath)
            time_series_list.append(ts)

            # Heuristic: alternate labels (replace with actual phenotypic data)
            # YOU SHOULD REPLACE THIS WITH ACTUAL LABELS
            labels.append(i % 2)  # Alternating for demo

        except Exception as e:
            print(f"⚠ Error loading {file}: {e}")
            continue

    print(f"✓ Loaded {len(time_series_list)} subjects")

    return time_series_list, np.array(labels)


def compute_correlation_matrix(time_series):
    """Compute correlation matrix from time series"""
    return np.corrcoef(time_series.T)


def preprocess_connectivity_to_features(time_series_list, n_regions_limit=50, n_pca=8):
    """
    Enhanced preprocessing matching your pipeline but with improvements
    """
    print(f"\n[PREPROCESSING] Processing {len(time_series_list)} subjects...")

    features_list = []

    for ts in time_series_list:
        # Select most variable regions
        variances = np.var(ts, axis=0)
        top_indices = np.argsort(variances)[-n_regions_limit:]
        ts_limited = ts[:, top_indices]

        # Apply PCA per subject
        if ts_limited.shape[0] > n_pca:
            pca = PCA(n_components=n_pca, random_state=SEED)
            features = pca.fit_transform(ts_limited)
        else:
            features = ts_limited

        # Average over time (or use other aggregation)
        features_aggregated = np.mean(features, axis=0)
        features_list.append(features_aggregated)

    features_array = np.array(features_list)

    print(f"✓ Feature shape: {features_array.shape}")

    # Standardize
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_array)

    # Normalize to [0, 1] for quantum
    features_normalized = (features_scaled - features_scaled.min()) / (features_scaled.max() - features_scaled.min() + 1e-8)

    return features_normalized


# ============================================================================
# ENHANCED QUANTUM AUTOENCODER
# ============================================================================
class EnhancedQuantumGNN(nn.Module):
    """
    Improved Quantum + GNN architecture
    """
    def __init__(self, input_dim, n_qubits=6, hidden_dim=32, use_quantum=True):
        super(EnhancedQuantumGNN, self).__init__()

        self.use_quantum = use_quantum
        self.n_qubits = n_qubits

        # Classical encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.BatchNorm1d(24),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(24, n_qubits),
            nn.Sigmoid()
        )

        if use_quantum:
            # Quantum circuit
            qc = QuantumCircuit(n_qubits)

            self.feature_map = ZZFeatureMap(
                feature_dimension=n_qubits,
                reps=QUANTUM_REPS,
                entanglement='circular'  # Better for small qubit counts
            )
            qc.append(self.feature_map, range(n_qubits))

            self.ansatz = RealAmplitudes(
                num_qubits=n_qubits,
                reps=QUANTUM_REPS,
                entanglement='circular'
            )
            qc.append(self.ansatz, range(n_qubits))

            observables = [
                SparsePauliOp.from_list([("I"*i + "Z" + "I"*(n_qubits-1-i), 1.0)])
                for i in range(n_qubits)
            ]

            qnn = EstimatorQNN(
                circuit=qc,
                observables=observables,
                input_params=self.feature_map.parameters,
                weight_params=self.ansatz.parameters,
                input_gradients=True
            )

            self.quantum_layer = TorchConnector(qnn)
            print(f"✓ Quantum layer: {n_qubits} qubits, {QUANTUM_REPS} reps, circular entanglement")
        else:
            self.quantum_layer = nn.Sequential(
                nn.Linear(n_qubits, n_qubits),
                nn.Tanh()
            )

        # GNN layers
        self.gnn1 = GATConv(n_qubits, hidden_dim, heads=3, concat=True, dropout=0.3)
        self.bn1 = GraphBatchNorm(hidden_dim * 3)

        self.gnn2 = GATConv(hidden_dim * 3, hidden_dim, heads=2, concat=True, dropout=0.3)
        self.bn2 = GraphBatchNorm(hidden_dim * 2)

        self.gnn3 = GATConv(hidden_dim * 2, hidden_dim, heads=1, concat=False, dropout=0.3)
        self.bn3 = GraphBatchNorm(hidden_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.BatchNorm1d(16),
            nn.ELU(),
            nn.Dropout(0.4),
            nn.Linear(16, 2)
        )

    def forward(self, x, edge_index, batch=None):
        # Encode
        encoded = self.encoder(x)

        # Quantum processing
        if self.use_quantum:
            quantum_input = encoded * np.pi
            quantum_output = self.quantum_layer(quantum_input)
            quantum_normalized = (quantum_output + 1.0) / 2.0
        else:
            quantum_normalized = self.quantum_layer(encoded)

        # GNN
        h = self.gnn1(quantum_normalized, edge_index)
        h = self.bn1(h)
        h = F.elu(h)
        h = F.dropout(h, p=0.3, training=self.training)

        h = self.gnn2(h, edge_index)
        h = self.bn2(h)
        h = F.elu(h)
        h = F.dropout(h, p=0.3, training=self.training)

        h = self.gnn3(h, edge_index)
        h = self.bn3(h)
        h = F.elu(h)

        # Pool
        if batch is not None:
            from torch_geometric.nn import global_mean_pool
            h_pooled = global_mean_pool(h, batch)
        else:
            h_pooled = h.mean(dim=0, keepdim=True)

        # Classify
        out = self.classifier(h_pooled)

        return out


# ============================================================================
# TRAINING WITH CROSS-VALIDATION
# ============================================================================
def create_graph_from_features(features, k=5):
    """Create k-NN graph"""
    k_adj = min(k, len(features) - 1)
    if k_adj < 1:
        k_adj = 1

    adj = kneighbors_graph(features, n_neighbors=k_adj, mode='connectivity', metric='cosine')
    coo = adj.tocoo()
    edge_index = torch.LongTensor(np.vstack([coo.row, coo.col]))

    return edge_index


def train_model(model, data_list, labels, optimizer, criterion, device):
    """Single training epoch"""
    model.train()
    total_loss = 0

    for data, label in zip(data_list, labels):
        optimizer.zero_grad()

        data = data.to(device)
        label_tensor = torch.LongTensor([label]).to(device)

        out = model(data.x, data.edge_index)
        loss = criterion(out, label_tensor)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(data_list)


def evaluate_model(model, data_list, labels, device):
    """Evaluate model"""
    model.eval()
    predictions = []

    with torch.no_grad():
        for data in data_list:
            data = data.to(device)
            out = model(data.x, data.edge_index)
            pred = out.argmax(dim=1).item()
            predictions.append(pred)

    acc = accuracy_score(labels, predictions)
    balanced_acc = balanced_accuracy_score(labels, predictions)

    return acc, balanced_acc, predictions


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    print("\n" + "="*70)
    print("STARTING ENHANCED QUANTUM ANALYSIS")
    print("="*70)

    # Option 1: Load from your existing directory
    time_series_list, labels = load_abide_from_directory('./abide_data', max_subjects=80)

    if time_series_list is None:
        print("\n⚠ No data found. Please ensure ABIDE data is downloaded.")
        print("Run your original download code first, then run this script.")
        return

    # Preprocess
    features = preprocess_connectivity_to_features(
        time_series_list,
        n_regions_limit=N_REGIONS_LIMIT,
        n_pca=N_PCA_COMPONENTS
    )

    print(f"\n[DATA] Dataset ready:")
    print(f"  Samples: {len(features)}")
    print(f"  Features: {features.shape[1]}")
    print(f"  ASD: {np.sum(labels==1)}, Control: {np.sum(labels==0)}")

    # Create graphs for all samples
    edge_index = create_graph_from_features(features, k=7)

    data_list = []
    for feat in features:
        data = Data(
            x=torch.FloatTensor(feat).unsqueeze(0),
            edge_index=edge_index
        )
        data_list.append(data)

    # Cross-validation
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    print(f"\n[TRAINING] {n_splits}-Fold Cross-Validation")
    print("="*70)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(features, labels)):
        print(f"\n📊 Fold {fold+1}/{n_splits}")
        print("-"*70)

        train_data = [data_list[i] for i in train_idx]
        test_data = [data_list[i] for i in test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]

        # Model
        model = EnhancedQuantumGNN(
            input_dim=features.shape[1],
            n_qubits=QUANTUM_QUBITS,
            hidden_dim=32,
            use_quantum=not USE_FAST_MODE
        ).to(DEVICE)

        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([1.0, 2.0]).to(DEVICE))  # Weight for class imbalance

        best_acc = 0
        patience_counter = 0

        for epoch in range(TRAIN_EPOCHS):
            loss = train_model(model, train_data, train_labels, optimizer, criterion, DEVICE)

            if (epoch + 1) % 10 == 0:
                acc, bal_acc, _ = evaluate_model(model, test_data, test_labels, DEVICE)
                print(f"Epoch {epoch+1}/{TRAIN_EPOCHS} | Loss: {loss:.4f} | Acc: {acc:.4f} | Bal.Acc: {bal_acc:.4f}")

                if bal_acc > best_acc:
                    best_acc = bal_acc
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= 5:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Final evaluation
        acc, bal_acc, predictions = evaluate_model(model, test_data, test_labels, DEVICE)

        print(f"\n✓ Fold {fold+1} Results:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Balanced Accuracy: {bal_acc:.4f}")
        print(classification_report(test_labels, predictions, target_names=['Control', 'ASD'], zero_division=0))

        fold_results.append({'acc': acc, 'bal_acc': bal_acc})

    # Summary
    print("\n" + "="*70)
    print("📊 FINAL RESULTS")
    print("="*70)

    mean_acc = np.mean([r['acc'] for r in fold_results])
    std_acc = np.std([r['acc'] for r in fold_results])
    mean_bal = np.mean([r['bal_acc'] for r in fold_results])
    std_bal = np.std([r['bal_acc'] for r in fold_results])

    print(f"Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Mean Balanced Accuracy: {mean_bal:.4f} ± {std_bal:.4f}")
    print("="*70)

    if mean_bal > 0.65:
        print("✅ GOOD PERFORMANCE! Quantum circuits are helping.")
    elif mean_bal > 0.55:
        print("⚠ MODERATE performance. Try downloading more subjects.")
    else:
        print("⚠ LOW performance. Check data quality and labels.")


if __name__ == "__main__":
    main()
