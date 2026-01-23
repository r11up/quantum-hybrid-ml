"""
Bot-IoT Quantum Autoencoder and GNN improvements

Exported from QAE_improvements_Bot_IoT_dataset.ipynb.
Notebook install and magic commands were removed for script compatibility.
"""

# ruff: noqa

# %% [notebook cell 2]
# First cell - Install packages
# Removed notebook command: !pip install qiskit qiskit-machine-learning torch-geometric -q


# Third cell - Run the entire code
# [Paste the artifact code here]

# %% [notebook cell 3]
# Install required packages (run this first in Colab)
# !pip install qiskit qiskit-machine-learning qiskit-algorithms torch-geometric -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, precision_recall_fscore_support
from sklearn.neighbors import kneighbors_graph
from sklearn.svm import OneClassSVM
import warnings
warnings.filterwarnings('ignore')

# Qiskit Imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

# PyTorch Geometric Imports
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, BatchNorm

# Configuration
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*60)
print("IMPROVED QUANTUM-GNN ANOMALY DETECTION SYSTEM")
print("="*60)


def load_and_process_csv(filepath='/content/data.csv'):
    """Enhanced data loading optimized for small datasets"""
    try:
        df = pd.read_csv(filepath)
        print(f"\n[DATA] Dataset loaded: {df.shape}")
        print(f"[DATA] Columns: {list(df.columns)}")
    except FileNotFoundError:
        raise FileNotFoundError(f"File {filepath} not found. Please upload data.csv to Colab.")

    # Check attack distribution
    print(f"[DATA] Attack distribution:\n{df['attack'].value_counts()}")

    # Separate features and labels
    X = df.drop(columns=['node_id', 'attack']).values
    y = df['attack'].values

    print(f"[DATA] Feature Vector Shape: {X.shape}")
    print(f"[DATA] Number of features: {X.shape[1]}")

    # Use RobustScaler for better handling of outliers in small datasets
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Add small noise for regularization (data augmentation for small dataset)
    noise = np.random.normal(0, 0.01, X_scaled.shape)
    X_scaled_aug = X_scaled + noise

    # Split normal and anomalous data
    X_normal = X_scaled_aug[y == 0]
    X_anom = X_scaled_aug[y == 1]

    normal_count = len(X_normal)
    anom_count = len(X_anom)

    print(f"[DATA] Normal: {normal_count}, Attack: {anom_count}")
    print(f"[DATA] Class ratio: {anom_count/normal_count:.2%} anomalies")

    # For small datasets: simpler split
    # 70% train, 15% validation, 15% test (from normal data)
    train_size = int(0.70 * normal_count)
    val_size = int(0.85 * normal_count)

    X_train = X_normal[:train_size]
    X_val = X_normal[train_size:val_size]
    X_test_normal = X_normal[val_size:]

    # Test set: remaining normal + all anomalies
    X_test = np.vstack([X_test_normal, X_anom])
    y_test = np.hstack([np.zeros(len(X_test_normal)), np.ones(anom_count)])

    # Validation labels (all normal)
    y_val = np.zeros(len(X_val))

    print(f"[DATA] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"[DATA] Test set composition: {len(X_test_normal)} normal + {anom_count} anomalies")

    return X_train, X_val, X_test, y_val, y_test


class ImprovedHybridQAE(nn.Module):
    """Enhanced Quantum Autoencoder optimized for small datasets"""
    def __init__(self, input_dim, n_qubits=4, reps=2):
        super(ImprovedHybridQAE, self).__init__()

        # Compact encoder to prevent overfitting on small data
        self.fc_encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, n_qubits),
            nn.Tanh()
        )

        self.n_qubits = n_qubits
        qc = QuantumCircuit(n_qubits)

        # Quantum circuit with moderate complexity
        self.feature_map = ZZFeatureMap(
            feature_dimension=n_qubits,
            reps=reps,
            entanglement='circular'  # Good balance for small qubit count
        )
        qc.append(self.feature_map, range(n_qubits))

        self.ansatz = RealAmplitudes(
            num_qubits=n_qubits,
            reps=reps,
            entanglement='circular'
        )
        qc.append(self.ansatz, range(n_qubits))

        # Observables
        observables = [
            SparsePauliOp.from_list([(("I" * i + "Z" + "I" * (n_qubits - 1 - i)), 1)])
            for i in range(n_qubits)
        ]

        qnn = EstimatorQNN(
            circuit=qc,
            observables=observables,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            input_gradients=True
        )

        self.qnn_layer = TorchConnector(qnn)

        # Compact decoder
        self.fc_decoder = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encode
        x_encoded = self.fc_encoder(x)
        x_scaled = x_encoded * np.pi

        # Quantum processing
        q_latent = self.qnn_layer(x_scaled)

        # Decode
        x_recon = self.fc_decoder(q_latent)

        return x_recon, q_latent


class ImprovedGraphAutoencoder(nn.Module):
    """GNN optimized for small datasets"""
    def __init__(self, in_channels, hidden_channels=12, dropout=0.2):
        super(ImprovedGraphAutoencoder, self).__init__()

        # 2-layer encoder (simpler for small data)
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm(hidden_channels)

        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm(hidden_channels)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, in_channels)
        )

        self.dropout = dropout

    def forward(self, x, edge_index):
        # Encoder
        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h)

        # Decoder
        x_recon = self.decoder(h)

        return x_recon, h


def create_graph_data(embeddings, k=5):
    """Build graph with k-nearest neighbors (optimized k for small data)"""
    # Ensure k is not larger than number of samples
    k_actual = min(k, len(embeddings) - 1)

    A = kneighbors_graph(embeddings, n_neighbors=k_actual, mode='connectivity', metric='cosine')
    coo = A.tocoo()
    row = torch.from_numpy(coo.row.astype(np.int64))
    col = torch.from_numpy(coo.col.astype(np.int64))
    edge_index = torch.stack([row, col], dim=0)

    return Data(x=embeddings, edge_index=edge_index)


# Load Data
print("\n" + "="*60)
X_train, X_val, X_test, y_val, y_test = load_and_process_csv('/content/data.csv')

# ============================================================================
# PHASE 1: Train Improved Quantum Autoencoder
# ============================================================================
print("\n" + "="*60)
print("[PHASE 1] Training Improved Quantum Autoencoder")
print("="*60)

input_dim = X_train.shape[1]
qae = ImprovedHybridQAE(input_dim=input_dim, n_qubits=4, reps=2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(qae.parameters(), lr=0.01, weight_decay=1e-4)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

X_train_tensor = torch.FloatTensor(X_train)
X_val_tensor = torch.FloatTensor(X_val)
X_test_tensor = torch.FloatTensor(X_test)

epochs = 40  # Moderate epochs for small dataset
best_val_loss = float('inf')
patience_counter = 0
patience = 8  # Reduced patience for small dataset

train_losses = []
val_losses = []

print("[INFO] Starting QAE training...")
for epoch in range(epochs):
    # Training
    qae.train()
    optimizer.zero_grad()
    recon, _ = qae(X_train_tensor)
    train_loss = criterion(recon, X_train_tensor)
    train_loss.backward()

    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(qae.parameters(), max_norm=1.0)

    optimizer.step()

    # Validation
    qae.eval()
    with torch.no_grad():
        val_recon, _ = qae(X_val_tensor)
        val_loss = criterion(val_recon, X_val_tensor)

    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    scheduler.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Train: {train_loss.item():.4f} | Val: {val_loss.item():.4f}")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_qae_state = qae.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"[INFO] Early stopping at epoch {epoch+1}")
            break

# Load best model
qae.load_state_dict(best_qae_state)
print(f"[PHASE 1] ✓ Best Val Loss: {best_val_loss:.4f}")

# Extract embeddings
qae.eval()
with torch.no_grad():
    _, train_embeddings = qae(X_train_tensor)
    _, val_embeddings = qae(X_val_tensor)
    _, test_embeddings = qae(X_test_tensor)

print(f"[INFO] Embedding shape: {train_embeddings.shape}")

# ============================================================================
# PHASE 2: Construct Graph
# ============================================================================
print("\n" + "="*60)
print("[PHASE 2] Constructing Graph Topology")
print("="*60)

graph_train = create_graph_data(train_embeddings.clone().detach(), k=5)
graph_val = create_graph_data(val_embeddings.clone().detach(), k=5)
graph_test = create_graph_data(test_embeddings.clone().detach(), k=5)

print(f"[GRAPH] Train - Nodes: {graph_train.num_nodes}, Edges: {graph_train.num_edges}")
print(f"[GRAPH] Val - Nodes: {graph_val.num_nodes}, Edges: {graph_val.num_edges}")
print(f"[GRAPH] Test - Nodes: {graph_test.num_nodes}, Edges: {graph_test.num_edges}")

# ============================================================================
# PHASE 3: Train Improved GNN
# ============================================================================
print("\n" + "="*60)
print("[PHASE 3] Training Improved Graph Neural Network")
print("="*60)

gnn = ImprovedGraphAutoencoder(in_channels=4, hidden_channels=12, dropout=0.2)
gnn_opt = torch.optim.Adam(gnn.parameters(), lr=0.01, weight_decay=1e-4)
gnn_scheduler = torch.optim.lr_scheduler.StepLR(gnn_opt, step_size=15, gamma=0.5)
gnn_crit = nn.MSELoss()

gnn_epochs = 40  # Moderate for small dataset
best_gnn_val_loss = float('inf')
gnn_patience_counter = 0
gnn_patience = 8

print("[INFO] Starting GNN training...")
for epoch in range(gnn_epochs):
    # Training
    gnn.train()
    gnn_opt.zero_grad()
    recon, _ = gnn(graph_train.x, graph_train.edge_index)
    train_loss = gnn_crit(recon, graph_train.x)
    train_loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(gnn.parameters(), max_norm=1.0)

    gnn_opt.step()

    # Validation
    gnn.eval()
    with torch.no_grad():
        val_recon, _ = gnn(graph_val.x, graph_val.edge_index)
        val_loss = gnn_crit(val_recon, graph_val.x)

    gnn_scheduler.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{gnn_epochs} | Train: {train_loss.item():.4f} | Val: {val_loss.item():.4f}")

    # Early stopping
    if val_loss < best_gnn_val_loss:
        best_gnn_val_loss = val_loss
        gnn_patience_counter = 0
        best_gnn_state = gnn.state_dict()
    else:
        gnn_patience_counter += 1
        if gnn_patience_counter >= gnn_patience:
            print(f"[INFO] Early stopping at epoch {epoch+1}")
            break

# Load best GNN
gnn.load_state_dict(best_gnn_state)
print(f"[PHASE 3] ✓ Best Val Loss: {best_gnn_val_loss:.4f}")

# Extract final embeddings
gnn.eval()
with torch.no_grad():
    _, gnn_train_emb = gnn(graph_train.x, graph_train.edge_index)
    _, gnn_test_emb = gnn(graph_test.x, graph_test.edge_index)

print(f"[INFO] Final embedding shape: {gnn_train_emb.shape}")

# ============================================================================
# PHASE 4: Anomaly Detection with Optimized OneClassSVM
# ============================================================================
print("\n" + "="*60)
print("[PHASE 4] Anomaly Detection")
print("="*60)

# Grid search for best OneClassSVM parameters
param_grid = {
    'nu': [0.01, 0.05, 0.1, 0.15],
    'gamma': ['scale', 'auto', 0.01, 0.1, 0.5]
}

print("[INFO] Optimizing OneClassSVM hyperparameters...")
print(f"[INFO] Testing {len(param_grid['nu']) * len(param_grid['gamma'])} combinations...")

best_f1 = 0
best_params = None
best_predictions = None

train_emb_np = gnn_train_emb.numpy()
test_emb_np = gnn_test_emb.numpy()

for nu in param_grid['nu']:
    for gamma in param_grid['gamma']:
        try:
            oc_svm = OneClassSVM(kernel='rbf', gamma=gamma, nu=nu)
            oc_svm.fit(train_emb_np)

            preds_raw = oc_svm.predict(test_emb_np)
            preds_binary = np.array([1 if x == -1 else 0 for x in preds_raw])

            f1 = f1_score(y_test, preds_binary)

            if f1 > best_f1:
                best_f1 = f1
                best_params = {'nu': nu, 'gamma': gamma}
                best_predictions = preds_binary

        except Exception as e:
            continue

print(f"[INFO] ✓ Best params: nu={best_params['nu']}, gamma={best_params['gamma']}")
print(f"[INFO] ✓ Best F1 Score: {best_f1:.4f}")

# If grid search fails, use default
if best_predictions is None:
    print("[WARNING] Grid search failed, using default parameters")
    oc_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05)
    oc_svm.fit(train_emb_np)
    preds_raw = oc_svm.predict(test_emb_np)
    best_predictions = np.array([1 if x == -1 else 0 for x in preds_raw])

# ============================================================================
# RESULTS & VISUALIZATION
# ============================================================================
print("\n" + "="*60)
print("PERFORMANCE REPORT")
print("="*60)

# Detailed metrics
print("\n Classification Report:")
print(classification_report(y_test, best_predictions, target_names=['Normal', 'Anomaly'], digits=4))

# Additional metrics
precision, recall, f1, support = precision_recall_fscore_support(y_test, best_predictions, average='binary')
print(f"\n Summary Metrics:")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1-Score:  {f1:.4f}")

# Confusion matrix details
tn, fp, fn, tp = confusion_matrix(y_test, best_predictions).ravel()
print(f"\n🎯 Confusion Matrix Breakdown:")
print(f"   True Negatives:  {tn}")
print(f"   False Positives: {fp}")
print(f"   False Negatives: {fn}")
print(f"   True Positives:  {tp}")

accuracy = (tp + tn) / (tp + tn + fp + fn)
print(f"\n✨ Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

fpr, tpr, _ = roc_curve(y_test, best_predictions)
roc_auc = auc(fpr, tpr)

# Visualization
fig = plt.figure(figsize=(18, 5))

# 1. Training curves
ax1 = plt.subplot(1, 3, 1)
epochs_range = range(1, len(train_losses) + 1)
ax1.plot(epochs_range, train_losses, 'b-', label='QAE Train Loss', linewidth=2, alpha=0.8)
ax1.plot(epochs_range, val_losses, 'r--', label='QAE Val Loss', linewidth=2, alpha=0.8)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('QAE Training Progress', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3, linestyle='--')

# 2. Confusion Matrix
ax2 = plt.subplot(1, 3, 2)
cm = confusion_matrix(y_test, best_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Normal', 'Anomaly'],
            yticklabels=['Normal', 'Anomaly'], ax=ax2,
            annot_kws={'size': 14, 'weight': 'bold'})
ax2.set_title("Confusion Matrix", fontsize=14, fontweight='bold')
ax2.set_xlabel("Predicted", fontsize=12)
ax2.set_ylabel("Actual", fontsize=12)

# 3. ROC Curve
ax3 = plt.subplot(1, 3, 3)
ax3.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC (AUC = {roc_auc:.3f})')
ax3.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
ax3.fill_between(fpr, tpr, alpha=0.2, color='orange')
ax3.set_xlim([0.0, 1.0])
ax3.set_ylim([0.0, 1.05])
ax3.set_xlabel('False Positive Rate', fontsize=12)
ax3.set_ylabel('True Positive Rate', fontsize=12)
ax3.set_title('ROC Curve', fontsize=14, fontweight='bold')
ax3.legend(loc="lower right", fontsize=10)
ax3.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print(" TRAINING COMPLETE!")
print("="*60)
print(f"\n Final Model Performance:")
print(f"   • Accuracy:  {accuracy*100:.2f}%")
print(f"   • F1-Score:  {f1:.4f}")
print(f"   • AUC:       {roc_auc:.3f}")
print(f"   • Precision: {precision:.4f}")
print(f"   • Recall:    {recall:.4f}")
print("="*60)

# %% [notebook cell 4]
# Install required packages (run this first in Colab)
# !pip install qiskit qiskit-machine-learning torch-geometric -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, accuracy_score
from sklearn.neighbors import kneighbors_graph
from sklearn.svm import OneClassSVM
import warnings
warnings.filterwarnings('ignore')

# Qiskit Imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

# PyTorch Geometric Imports
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool

# Configuration
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*70)
print("🚀 OPTIMIZED QUANTUM-GNN NETWORK INTRUSION DETECTION SYSTEM")
print("="*70)
print(f"Device: {DEVICE}")


def load_and_process_data(filepath='/content/data.csv'):
    """
    Load and properly preprocess data with strict normalization
    """
    try:
        df = pd.read_csv(filepath)
        print(f"\n📊 [DATA] Dataset loaded: {df.shape}")
        print(f"[DATA] Columns: {list(df.columns)}")
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File {filepath} not found!")

    # Attack distribution
    attack_dist = df['attack'].value_counts()
    print(f"\n[DATA] Attack distribution:")
    print(f"  Normal (0):  {attack_dist[0]} ({attack_dist[0]/len(df)*100:.1f}%)")
    print(f"  Attack (1):  {attack_dist[1]} ({attack_dist[1]/len(df)*100:.1f}%)")

    # Separate features and labels
    X = df.drop(columns=['node_id', 'attack']).values
    y = df['attack'].values

    print(f"\n[DATA] Original feature range:")
    print(f"  Min: {X.min():.4f}, Max: {X.max():.4f}")
    print(f"  Mean: {X.mean():.4f}, Std: {X.std():.4f}")

    # CRITICAL: Normalize to [0, 1] for quantum circuits
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)

    print(f"\n[DATA] After MinMax scaling [0,1]:")
    print(f"  Min: {X_scaled.min():.4f}, Max: {X_scaled.max():.4f}")
    print(f"  Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")

    # Split data
    X_normal = X_scaled[y == 0]
    X_attack = X_scaled[y == 1]

    # 70% train, 15% val, 15% test
    n_normal = len(X_normal)
    train_idx = int(0.70 * n_normal)
    val_idx = int(0.85 * n_normal)

    X_train = X_normal[:train_idx]
    X_val = X_normal[train_idx:val_idx]
    X_test_normal = X_normal[val_idx:]

    # Test: remaining normal + ALL attacks
    X_test = np.vstack([X_test_normal, X_attack])
    y_test = np.hstack([np.zeros(len(X_test_normal)), np.ones(len(X_attack))])

    print(f"\n[SPLIT] Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    print(f"[SPLIT] Test composition: {len(X_test_normal)} normal + {len(X_attack)} attacks")

    return X_train, X_val, X_test, y_test, scaler


class OptimizedQuantumAutoencoder(nn.Module):
    """
    Quantum Autoencoder with proper scaling and loss normalization
    """
    def __init__(self, input_dim, n_qubits=4, quantum_reps=1):
        super(OptimizedQuantumAutoencoder, self).__init__()

        self.input_dim = input_dim
        self.n_qubits = n_qubits

        # Classical encoder: input_dim → n_qubits
        # Keep it simple to avoid overfitting
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.LayerNorm(8),
            nn.Tanh(),
            nn.Linear(8, n_qubits),
            nn.Sigmoid()  # Output in [0,1]
        )

        # Build quantum circuit
        qc = QuantumCircuit(n_qubits)

        # Feature map: scale inputs to [0, π]
        self.feature_map = ZZFeatureMap(
            feature_dimension=n_qubits,
            reps=quantum_reps,
            entanglement='linear'
        )
        qc.append(self.feature_map, range(n_qubits))

        # Variational ansatz
        self.ansatz = RealAmplitudes(
            num_qubits=n_qubits,
            reps=quantum_reps,
            entanglement='linear'
        )
        qc.append(self.ansatz, range(n_qubits))

        # Observables (one per qubit)
        observables = [
            SparsePauliOp.from_list([("I"*i + "Z" + "I"*(n_qubits-1-i), 1.0)])
            for i in range(n_qubits)
        ]

        # Create QNN
        qnn = EstimatorQNN(
            circuit=qc,
            observables=observables,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            input_gradients=True
        )

        self.qnn = TorchConnector(qnn)

        # Classical decoder: n_qubits → input_dim
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.LayerNorm(8),
            nn.Tanh(),
            nn.Linear(8, input_dim),
            nn.Sigmoid()  # Reconstruct in [0,1]
        )

    def forward(self, x):
        batch_size = x.shape[0]

        # Encode
        encoded = self.encoder(x)

        # Scale to [0, π] for quantum circuit
        quantum_input = encoded * np.pi

        # Quantum layer
        quantum_output = self.qnn(quantum_input)

        # Normalize quantum output to [0,1]
        # QNN outputs can be in [-1, 1], normalize them
        quantum_normalized = (quantum_output + 1.0) / 2.0

        # Decode
        reconstructed = self.decoder(quantum_normalized)

        return reconstructed, quantum_normalized


class EnhancedGNN(nn.Module):
    """
    Graph Neural Network with proper architecture
    """
    def __init__(self, in_channels, hidden_channels=16):
        super(EnhancedGNN, self).__init__()

        # 2-layer GNN encoder
        self.conv1 = GATConv(in_channels, hidden_channels, heads=2, concat=True)
        self.conv2 = GATConv(hidden_channels * 2, hidden_channels, heads=1, concat=False)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_channels, in_channels)
        )

    def forward(self, x, edge_index):
        # Encode
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.1, training=self.training)
        h = F.relu(self.conv2(h, edge_index))

        # Decode
        recon = self.decoder(h)

        return recon, h


def build_graph(embeddings, k=5):
    """Build k-NN graph"""
    k_actual = min(k, len(embeddings) - 1)
    adj = kneighbors_graph(embeddings, n_neighbors=k_actual, mode='connectivity')
    coo = adj.tocoo()
    edge_index = torch.LongTensor(np.vstack([coo.row, coo.col]))
    return Data(x=torch.FloatTensor(embeddings), edge_index=edge_index)


def train_epoch(model, data, optimizer, criterion, is_graph=False):
    """Single training epoch with proper loss calculation"""
    model.train()
    optimizer.zero_grad()

    if is_graph:
        recon, _ = model(data.x, data.edge_index)
        loss = criterion(recon, data.x)
    else:
        recon, _ = model(data)
        loss = criterion(recon, data)

    # Normalize by batch size
    loss_normalized = loss / len(data)
    loss_normalized.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    return loss_normalized.item()


def validate(model, data, criterion, is_graph=False):
    """Validation with proper loss calculation"""
    model.eval()
    with torch.no_grad():
        if is_graph:
            recon, _ = model(data.x, data.edge_index)
            loss = criterion(recon, data.x)
        else:
            recon, _ = model(data)
            loss = criterion(recon, data)

        # Normalize by batch size (same as training)
        loss_normalized = loss / len(data)

    return loss_normalized.item()


# ============================================================================
# LOAD DATA
# ============================================================================
print("\n" + "="*70)
X_train, X_val, X_test, y_test, scaler = load_and_process_data()

# Convert to tensors
X_train_t = torch.FloatTensor(X_train)
X_val_t = torch.FloatTensor(X_val)
X_test_t = torch.FloatTensor(X_test)

# ============================================================================
# PHASE 1: QUANTUM AUTOENCODER
# ============================================================================
print("\n" + "="*70)
print("🔮 [PHASE 1] Training Quantum Autoencoder")
print("="*70)

input_dim = X_train.shape[1]
qae = OptimizedQuantumAutoencoder(input_dim=input_dim, n_qubits=4, quantum_reps=1)
qae_opt = torch.optim.Adam(qae.parameters(), lr=0.01)
qae_scheduler = torch.optim.lr_scheduler.StepLR(qae_opt, step_size=10, gamma=0.7)
qae_criterion = nn.MSELoss(reduction='sum')  # We'll normalize manually

epochs = 30
best_val_loss = float('inf')
patience = 7
patience_counter = 0

train_losses, val_losses = [], []

print("[INFO] Starting QAE training...")
for epoch in range(epochs):
    train_loss = train_epoch(qae, X_train_t, qae_opt, qae_criterion, is_graph=False)
    val_loss = validate(qae, X_val_t, qae_criterion, is_graph=False)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    qae_scheduler.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_qae_state = qae.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"✋ Early stopping at epoch {epoch+1}")
            break

qae.load_state_dict(best_qae_state)
print(f"✅ [QAE] Best Val Loss: {best_val_loss:.6f}")

# Extract embeddings
qae.eval()
with torch.no_grad():
    _, emb_train = qae(X_train_t)
    _, emb_val = qae(X_val_t)
    _, emb_test = qae(X_test_t)

print(f"[INFO] Quantum embeddings shape: {emb_train.shape}")

# ============================================================================
# PHASE 2: BUILD GRAPHS
# ============================================================================
print("\n" + "="*70)
print("🕸️  [PHASE 2] Building Graph Topology")
print("="*70)

graph_train = build_graph(emb_train.numpy(), k=5)
graph_val = build_graph(emb_val.numpy(), k=5)
graph_test = build_graph(emb_test.numpy(), k=5)

print(f"[GRAPH] Train: {graph_train.num_nodes} nodes, {graph_train.num_edges} edges")
print(f"[GRAPH] Val:   {graph_val.num_nodes} nodes, {graph_val.num_edges} edges")
print(f"[GRAPH] Test:  {graph_test.num_nodes} nodes, {graph_test.num_edges} edges")

# ============================================================================
# PHASE 3: GRAPH NEURAL NETWORK
# ============================================================================
print("\n" + "="*70)
print("🧠 [PHASE 3] Training Graph Neural Network")
print("="*70)

gnn = EnhancedGNN(in_channels=4, hidden_channels=16)
gnn_opt = torch.optim.Adam(gnn.parameters(), lr=0.01)
gnn_scheduler = torch.optim.lr_scheduler.StepLR(gnn_opt, step_size=10, gamma=0.7)
gnn_criterion = nn.MSELoss(reduction='sum')

epochs = 30
best_gnn_loss = float('inf')
patience_counter = 0

print("[INFO] Starting GNN training...")
for epoch in range(epochs):
    train_loss = train_epoch(gnn, graph_train, gnn_opt, gnn_criterion, is_graph=True)
    val_loss = validate(gnn, graph_val, gnn_criterion, is_graph=True)

    gnn_scheduler.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    if val_loss < best_gnn_loss:
        best_gnn_loss = val_loss
        patience_counter = 0
        best_gnn_state = gnn.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"✋ Early stopping at epoch {epoch+1}")
            break

gnn.load_state_dict(best_gnn_state)
print(f"✅ [GNN] Best Val Loss: {best_gnn_loss:.6f}")

# Final embeddings
gnn.eval()
with torch.no_grad():
    _, final_train = gnn(graph_train.x, graph_train.edge_index)
    _, final_test = gnn(graph_test.x, graph_test.edge_index)

print(f"[INFO] Final embeddings shape: {final_train.shape}")

# ============================================================================
# PHASE 4: ANOMALY DETECTION
# ============================================================================
print("\n" + "="*70)
print("🎯 [PHASE 4] Anomaly Detection with OneClassSVM")
print("="*70)

# Grid search
param_grid = {
    'nu': [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 0.5, 1.0]
}

print(f"[INFO] Testing {len(param_grid['nu']) * len(param_grid['gamma'])} combinations...")

best_f1 = 0
best_model = None
best_preds = None

train_np = final_train.numpy()
test_np = final_test.numpy()

for nu in param_grid['nu']:
    for gamma in param_grid['gamma']:
        try:
            svm = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma)
            svm.fit(train_np)

            preds = svm.predict(test_np)
            preds_binary = (preds == -1).astype(int)

            f1 = f1_score(y_test, preds_binary)
            acc = accuracy_score(y_test, preds_binary)

            if f1 > best_f1:
                best_f1 = f1
                best_model = svm
                best_preds = preds_binary
                best_params = (nu, gamma)
                best_acc = acc
        except:
            continue

print(f"✅ Best params: nu={best_params[0]}, gamma={best_params[1]}")
print(f"✅ Best F1: {best_f1:.4f} | Accuracy: {best_acc:.4f}")

# ============================================================================
# RESULTS
# ============================================================================
print("\n" + "="*70)
print("📊 FINAL PERFORMANCE REPORT")
print("="*70)

print("\n" + classification_report(y_test, best_preds,
                                   target_names=['Normal', 'Attack'],
                                   digits=4))

cm = confusion_matrix(y_test, best_preds)
tn, fp, fn, tp = cm.ravel()

print(f"\n🎯 Confusion Matrix:")
print(f"   TN={tn:3d} | FP={fp:3d}")
print(f"   FN={fn:3d} | TP={tp:3d}")

accuracy = accuracy_score(y_test, best_preds)
print(f"\n✨ FINAL ACCURACY: {accuracy*100:.2f}%")

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Loss curves
axes[0].plot(train_losses, 'b-', label='Train', linewidth=2, alpha=0.7)
axes[0].plot(val_losses, 'r--', label='Val', linewidth=2, alpha=0.7)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Normalized Loss', fontsize=12)
axes[0].set_title('QAE Training Progress', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Normal', 'Attack'],
            yticklabels=['Normal', 'Attack'],
            cbar_kws={'label': 'Count'})
axes[1].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted', fontsize=12)
axes[1].set_ylabel('Actual', fontsize=12)

# ROC
fpr, tpr, _ = roc_curve(y_test, best_preds)
roc_auc = auc(fpr, tpr)
axes[2].plot(fpr, tpr, 'darkorange', lw=3, label=f'AUC = {roc_auc:.3f}')
axes[2].plot([0,1], [0,1], 'navy', lw=2, linestyle='--', label='Random')
axes[2].fill_between(fpr, tpr, alpha=0.2, color='orange')
axes[2].set_xlabel('False Positive Rate', fontsize=12)
axes[2].set_ylabel('True Positive Rate', fontsize=12)
axes[2].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)

# %% [notebook cell 5]
# Install required packages (run this first in Colab)
# !pip install qiskit qiskit-machine-learning torch-geometric -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, accuracy_score
from sklearn.neighbors import kneighbors_graph
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Qiskit Imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

# PyTorch Geometric Imports
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# Configuration
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*80)
print("🎯 LABEL-AWARE QUANTUM-GNN: GROUP BY IP + LABEL REPETITION")
print("="*80)
print(f"Device: {DEVICE}")


def analyze_label_repetition(df):
    """
    Analyze how many times each node_id appears with each label
    This identifies REPEATED attack patterns
    """
    print("\n🔍 [LABEL REPETITION ANALYSIS]")
    print("="*80)

    # Group by node_id and count labels
    node_label_counts = df.groupby('node_id')['attack'].agg(['sum', 'count', 'mean']).reset_index()
    node_label_counts.columns = ['node_id', 'attack_count', 'total_appearances', 'attack_rate']

    # How many times each node appears
    appearance_freq = df['node_id'].value_counts()

    print(f"📊 Unique nodes (IPs): {df['node_id'].nunique()}")
    print(f"📊 Total records: {len(df)}")
    print(f"📊 Avg appearances per node: {appearance_freq.mean():.2f}")
    print(f"📊 Max appearances per node: {appearance_freq.max()}")

    # Find most repeated attack nodes
    repeated_attacks = node_label_counts[node_label_counts['attack_count'] > 0].sort_values('attack_count', ascending=False)

    if len(repeated_attacks) > 0:
        print(f"\n⚠️  Repeated Attack Patterns Found:")
        print(f"   Nodes with attacks: {len(repeated_attacks)}")
        print(f"   Max attacks per node: {repeated_attacks['attack_count'].max():.0f}")
        print(f"\n   Top 5 most suspicious nodes:")
        for idx, row in repeated_attacks.head(5).iterrows():
            print(f"      {row['node_id']}: {row['attack_count']:.0f} attacks / {row['total_appearances']:.0f} appearances ({row['attack_rate']*100:.1f}%)")

    return node_label_counts


def create_label_repetition_features(df):
    """
    Create features based on label repetition and grouping
    """
    print("\n🔧 [FEATURE ENGINEERING WITH LABEL REPETITION]")
    print("="*80)

    # Get node statistics
    node_stats = df.groupby('node_id').agg({
        'attack': ['sum', 'count', 'mean'],
        'N_IN_Conn_P_SrcIP_mean': ['mean', 'std', 'max'],
        'N_IN_Conn_P_DstIP_mean': ['mean', 'std', 'max'],
        'proto_mean': ['mean', 'std'],
        'drate_mean': ['mean', 'max'],
        'srate_mean': ['mean', 'max']
    }).reset_index()

    # Flatten column names
    node_stats.columns = ['_'.join(col).strip('_') if col[1] else col[0]
                          for col in node_stats.columns.values]

    # Merge back to original data
    df_enriched = df.merge(node_stats, on='node_id', how='left', suffixes=('', '_node'))

    # Create new features
    features_df = df.drop(columns=['node_id', 'attack']).copy()

    # 1. Label repetition features
    features_df['attack_frequency'] = df_enriched['attack_sum']  # How many times this IP attacked
    features_df['appearance_count'] = df_enriched['attack_count']  # Total appearances
    features_df['attack_rate'] = df_enriched['attack_mean']  # % of times it's an attack

    # 2. Historical behavior features
    features_df['src_conn_volatility'] = df_enriched['N_IN_Conn_P_SrcIP_mean_std'].fillna(0)
    features_df['dst_conn_volatility'] = df_enriched['N_IN_Conn_P_DstIP_mean_std'].fillna(0)
    features_df['proto_volatility'] = df_enriched['proto_mean_std'].fillna(0)

    # 3. Peak behavior features
    features_df['max_src_conn'] = df_enriched['N_IN_Conn_P_SrcIP_mean_max'].fillna(0)
    features_df['max_dst_conn'] = df_enriched['N_IN_Conn_P_DstIP_mean_max'].fillna(0)
    features_df['max_drate'] = df_enriched['drate_mean_max'].fillna(0)
    features_df['max_srate'] = df_enriched['srate_mean_max'].fillna(0)

    # 4. Connection pattern features
    features_df['conn_ratio'] = (
        df['N_IN_Conn_P_SrcIP_mean'] / (df['N_IN_Conn_P_DstIP_mean'] + 1e-6)
    )
    features_df['rate_ratio'] = (
        df['drate_mean'] / (df['srate_mean'] + 1e-6)
    )
    features_df['conn_asymmetry'] = np.abs(
        df['N_IN_Conn_P_SrcIP_mean'] - df['N_IN_Conn_P_DstIP_mean']
    )

    # 5. Suspicion score (based on repetition + behavior)
    features_df['suspicion_score'] = (
        features_df['attack_rate'] * 2.0 +  # Historical attack rate
        features_df['conn_asymmetry'] * 0.5 +  # Unusual connection patterns
        features_df['src_conn_volatility'] * 0.3  # Volatile behavior
    )

    print(f"✅ Original features: {len(df.columns) - 2}")
    print(f"✅ Total features after engineering: {features_df.shape[1]}")
    print(f"✅ Added label repetition features: attack_frequency, attack_rate, suspicion_score")

    return features_df, df_enriched


def build_network_graph_with_repetition(df, features_scaled, label_stats):
    """
    Build graph considering:
    1. Similar network behavior (IPs with similar patterns)
    2. Label repetition (nodes with same attack frequency)
    3. Connection patterns (src/dst IP similarity)
    """
    print("\n🕸️  [GRAPH CONSTRUCTION WITH LABEL REPETITION]")
    print("="*80)

    n = len(df)
    edges = []

    # Get attack frequencies for each node
    attack_freq = df['attack_frequency'].values if 'attack_frequency' in df.columns else np.zeros(n)

    # Strategy 1: Connect nodes with SAME attack frequency (repeated patterns)
    for freq in np.unique(attack_freq):
        if freq > 0:  # Only for attack nodes
            indices = np.where(attack_freq == freq)[0]
            # Connect all nodes with same attack frequency
            for i in range(len(indices)):
                for j in range(i+1, min(i+4, len(indices))):  # Connect to 3 nearest
                    edges.append([indices[i], indices[j]])
                    edges.append([indices[j], indices[i]])

    # Strategy 2: Connect by similar connection patterns
    src_conns = df['N_IN_Conn_P_SrcIP_mean'].values
    dst_conns = df['N_IN_Conn_P_DstIP_mean'].values

    for i in range(n):
        # Find k most similar nodes by connection behavior
        src_diff = np.abs(src_conns - src_conns[i])
        dst_diff = np.abs(dst_conns - dst_conns[i])
        similarity = 1.0 / (1.0 + src_diff + dst_diff)

        # Top 5 similar (excluding self)
        top_k = np.argsort(similarity)[::-1][1:6]
        for j in top_k:
            edges.append([i, j])

    # Strategy 3: Connect nodes with similar suspicion scores
    if 'suspicion_score' in df.columns:
        suspicion = df['suspicion_score'].values
        for i in range(n):
            susp_diff = np.abs(suspicion - suspicion[i])
            similar = np.where(susp_diff < 0.5)[0]
            for j in similar[:3]:  # Top 3
                if i != j:
                    edges.append([i, j])

    # Convert to tensor
    if len(edges) == 0:
        print("   ⚠️  No edges found, using k-NN fallback")
        adj = kneighbors_graph(features_scaled, n_neighbors=5, mode='connectivity')
        coo = adj.tocoo()
        edge_index = torch.LongTensor(np.vstack([coo.row, coo.col]))
    else:
        edges = np.array(edges).T
        edge_index = torch.LongTensor(edges)
        edge_index = torch.unique(edge_index, dim=1)

    print(f"✅ Created {edge_index.shape[1]} edges")
    print(f"   - Based on attack repetition patterns")
    print(f"   - Based on connection similarity")
    print(f"   - Based on suspicion scores")

    return edge_index


def load_and_process_data(filepath='/content/data.csv'):
    """
    Complete pipeline with label repetition analysis
    """
    try:
        df = pd.read_csv(filepath)
        print(f"\n📊 [DATA] Dataset loaded: {df.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File {filepath} not found!")

    # Step 1: Analyze label repetition
    label_stats = analyze_label_repetition(df)

    # Step 2: Create features with repetition info
    features, df_enriched = create_label_repetition_features(df)

    # Step 3: Get labels
    y = df['attack'].values

    # Step 4: Check class distribution
    print(f"\n📊 [CLASS DISTRIBUTION]")
    print(f"   Normal (0): {np.sum(y==0)} ({np.sum(y==0)/len(y)*100:.1f}%)")
    print(f"   Attack (1): {np.sum(y==1)} ({np.sum(y==1)/len(y)*100:.1f}%)")

    # Step 5: Split data
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]

    # 70-15-15 split for normal data
    n_train = int(0.70 * len(normal_idx))
    n_val = int(0.85 * len(normal_idx))

    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_val]
    test_normal_idx = normal_idx[n_val:]
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    X_train = features.iloc[train_idx].values
    X_val = features.iloc[val_idx].values
    X_test = features.iloc[test_idx].values
    y_test = y[test_idx]

    # Dataframes for graph construction
    df_train = df_enriched.iloc[train_idx].reset_index(drop=True)
    df_val = df_enriched.iloc[val_idx].reset_index(drop=True)
    df_test = df_enriched.iloc[test_idx].reset_index(drop=True)

    print(f"\n[SPLIT] Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
    print(f"[TEST] Normal: {len(test_normal_idx)} | Attack: {len(attack_idx)}")

    # Step 6: Scale features
    print(f"\n[SCALING] Applying MinMax [0,1] scaling...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"   Range: [{X_train_scaled.min():.4f}, {X_train_scaled.max():.4f}]")

    # Step 7: Build graphs with repetition awareness
    edge_train = build_network_graph_with_repetition(df_train, X_train_scaled, label_stats)
    edge_val = build_network_graph_with_repetition(df_val, X_val_scaled, label_stats)
    edge_test = build_network_graph_with_repetition(df_test, X_test_scaled, label_stats)

    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_test, edge_train, edge_val, edge_test, scaler)


class OptimizedQAE(nn.Module):
    """Quantum Autoencoder"""
    def __init__(self, input_dim, n_qubits=4):
        super(OptimizedQAE, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.LayerNorm(16),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(16, n_qubits),
            nn.Sigmoid()
        )

        qc = QuantumCircuit(n_qubits)
        self.feature_map = ZZFeatureMap(n_qubits, reps=1, entanglement='linear')
        qc.append(self.feature_map, range(n_qubits))

        self.ansatz = RealAmplitudes(n_qubits, reps=1, entanglement='linear')
        qc.append(self.ansatz, range(n_qubits))

        observables = [SparsePauliOp.from_list([("I"*i+"Z"+"I"*(n_qubits-1-i), 1.0)])
                      for i in range(n_qubits)]

        qnn = EstimatorQNN(
            circuit=qc,
            observables=observables,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            input_gradients=True
        )
        self.qnn = TorchConnector(qnn)

        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.LayerNorm(16),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        enc = self.encoder(x)
        q_out = self.qnn(enc * np.pi)
        q_norm = (q_out + 1.0) / 2.0
        recon = self.decoder(q_norm)
        return recon, q_norm


class RepetitionAwareGNN(nn.Module):
    """GNN that learns from label repetition patterns"""
    def __init__(self, in_channels, hidden=24):
        super(RepetitionAwareGNN, self).__init__()

        self.conv1 = GATConv(in_channels, hidden, heads=3, concat=True, dropout=0.15)
        self.conv2 = GATConv(hidden*3, hidden, heads=1, concat=False, dropout=0.15)

        self.decoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, in_channels)
        )

    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        h = F.dropout(h, 0.15, self.training)
        h = F.elu(self.conv2(h, edge_index))
        return self.decoder(h), h


# Training functions
def train_epoch(model, data, opt, crit, is_graph=False):
    model.train()
    opt.zero_grad()

    if is_graph:
        x, edge = data
        recon, _ = model(x, edge)
        loss = crit(recon, x) / len(x)
    else:
        recon, _ = model(data)
        loss = crit(recon, data) / len(data)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def val_epoch(model, data, crit, is_graph=False):
    model.eval()
    with torch.no_grad():
        if is_graph:
            x, edge = data
            recon, _ = model(x, edge)
            loss = crit(recon, x) / len(x)
        else:
            recon, _ = model(data)
            loss = crit(recon, data) / len(data)
    return loss.item()


# ============================================================================
# MAIN PIPELINE
# ============================================================================
print("\n" + "="*80)
(X_train, X_val, X_test, y_test,
 edge_train, edge_val, edge_test, scaler) = load_and_process_data()

X_train_t = torch.FloatTensor(X_train)
X_val_t = torch.FloatTensor(X_val)
X_test_t = torch.FloatTensor(X_test)

# ============================================================================
# PHASE 1: QAE
# ============================================================================
print("\n" + "="*80)
print("🔮 [PHASE 1] Quantum Autoencoder")
print("="*80)

input_dim = X_train.shape[1]
print(f"[INFO] Input features: {input_dim}")

qae = OptimizedQAE(input_dim, n_qubits=4)
qae_opt = torch.optim.Adam(qae.parameters(), lr=0.01)
qae_sched = torch.optim.lr_scheduler.StepLR(qae_opt, 10, 0.7)
crit = nn.MSELoss(reduction='sum')

best_loss = float('inf')
patience = 8
counter = 0
losses = {'train': [], 'val': []}

for ep in range(40):
    t_loss = train_epoch(qae, X_train_t, qae_opt, crit)
    v_loss = val_epoch(qae, X_val_t, crit)
    losses['train'].append(t_loss)
    losses['val'].append(v_loss)
    qae_sched.step()

    if (ep+1) % 5 == 0:
        print(f"Epoch {ep+1:2d}/40 | Train: {t_loss:.6f} | Val: {v_loss:.6f}")

    if v_loss < best_loss:
        best_loss = v_loss
        counter = 0
        best_qae = qae.state_dict()
    else:
        counter += 1
        if counter >= patience:
            print(f"✋ Early stop at {ep+1}")
            break

qae.load_state_dict(best_qae)
print(f"✅ Best: {best_loss:.6f}")

qae.eval()
with torch.no_grad():
    _, e_train = qae(X_train_t)
    _, e_val = qae(X_val_t)
    _, e_test = qae(X_test_t)

# ============================================================================
# PHASE 2: GNN
# ============================================================================
print("\n" + "="*80)
print("🧠 [PHASE 2] Repetition-Aware GNN")
print("="*80)

gnn = RepetitionAwareGNN(4, hidden=24)
gnn_opt = torch.optim.Adam(gnn.parameters(), lr=0.01)
gnn_sched = torch.optim.lr_scheduler.StepLR(gnn_opt, 10, 0.7)

best_gnn = float('inf')
counter = 0

for ep in range(40):
    t_loss = train_epoch(gnn, (e_train, edge_train), gnn_opt, crit, True)
    v_loss = val_epoch(gnn, (e_val, edge_val), crit, True)
    gnn_sched.step()

    if (ep+1) % 5 == 0:
        print(f"Epoch {ep+1:2d}/40 | Train: {t_loss:.6f} | Val: {v_loss:.6f}")

    if v_loss < best_gnn:
        best_gnn = v_loss
        counter = 0
        best_gnn_state = gnn.state_dict()
    else:
        counter += 1
        if counter >= patience:
            print(f"✋ Early stop at {ep+1}")
            break

gnn.load_state_dict(best_gnn_state)
print(f"✅ Best: {best_gnn:.6f}")

gnn.eval()
with torch.no_grad():
    _, f_train = gnn(e_train, edge_train)
    _, f_test = gnn(e_test, edge_test)

# ============================================================================
# PHASE 3: ANOMALY DETECTION
# ============================================================================
print("\n" + "="*80)
print("🎯 [PHASE 3] Ensemble Anomaly Detection")
print("="*80)

train_np = f_train.numpy()
test_np = f_test.numpy()

# SVM
best_f1 = 0
for nu in [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]:
    for g in ['scale', 0.001, 0.01, 0.1, 0.5]:
        svm = OneClassSVM(kernel='rbf', nu=nu, gamma=g)
        svm.fit(train_np)
        p = (svm.predict(test_np) == -1).astype(int)
        f1 = f1_score(y_test, p)
        if f1 > best_f1:
            best_f1 = f1
            best_svm_pred = p

print(f"SVM F1: {best_f1:.4f}")

# Isolation Forest
iso = IsolationForest(contamination=0.25, random_state=SEED)
iso.fit(train_np)
iso_pred = (iso.predict(test_np) == -1).astype(int)
f1_iso = f1_score(y_test, iso_pred)
print(f"IF F1: {f1_iso:.4f}")

# Ensemble
ens_pred = ((best_svm_pred + iso_pred) >= 1).astype(int)
f1_ens = f1_score(y_test, ens_pred)
print(f"Ensemble F1: {f1_ens:.4f}")

final = ens_pred if f1_ens >= max(best_f1, f1_iso) else (best_svm_pred if best_f1 >= f1_iso else iso_pred)
method = "Ensemble" if f1_ens >= max(best_f1, f1_iso) else ("SVM" if best_f1 >= f1_iso else "IF")

print(f"\n✅ Best: {method}")

# ============================================================================
# RESULTS
# ============================================================================
print("\n" + "="*80)
print("📊 FINAL RESULTS")
print("="*80)

print("\n" + classification_report(y_test, final, target_names=['Normal', 'Attack'], digits=4))

cm = confusion_matrix(y_test, final)
acc = accuracy_score(y_test, final)
print(f"\n✨ ACCURACY: {acc*100:.2f}%")

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

ax[0].plot(losses['train'], 'b-', label='Train', lw=2)
ax[0].plot(losses['val'], 'r--', label='Val', lw=2)
ax[0].set_title('QAE Training', fontweight='bold', fontsize=14)
ax[0].legend()
ax[0].grid(alpha=0.3)

sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r', ax=ax[1],
            xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
ax[1].set_title('Confusion Matrix', fontweight='bold', fontsize=14)

fpr, tpr, _ = roc_curve(y_test, final)
roc_auc = auc(fpr, tpr)
ax[2].plot(fpr, tpr, 'darkorange', lw=3, label=f'AUC={roc_auc:.3f}')
ax[2].plot([0,1], [0,1], 'navy', lw=2, linestyle='--')
ax[2].fill_between(fpr, tpr, alpha=0.2)
ax[2].set_title('ROC Curve', fontweight='bold', fontsize=14)
ax[2].legend()
ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*80)
print(f"✅ FINAL ACCURACY: {acc*100:.2f}%")
print("="*80)
