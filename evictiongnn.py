
!pip -q install torch numpy pandas scipy
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from torch.utils.data import Dataset, DataLoader

from pathlib import Path
import pandas as pd
import scipy.sparse as sp



# Load your files

NPZ_PATH   = BASE_DIR + "tract_windows_12to1.npz"
H_CSV      = BASE_DIR + "Indiana_County_by_Tract_Mapping_Matrix.csv"
A_TRACT_CSV= BASE_DIR + "AdjMatrix/A_tract_clean_labels.csv"  #  tract adjacency
COUNTY_NPZ_PATH   = BASE_DIR + "county_windows_12to1eviction.npz"
# COUNTY_NPZ_PATH   = BASE_DIR + "county_windows_12to1.npz"
A_COUNTY_CSV      = BASE_DIR + "AdjMatrix/A_county_clean_labels.csv"    # your county adjacency CSV

COUNTY_LABELS_CSV = BASE_DIR + "CountyLabels.csv"  # set to None if you don't have it


def scale_tract_features(X):
    S, T_steps, T, F = X.shape  # [S,12,T,F]

    # reshape to [S*12*T, F]
    X_flat = X.reshape(-1, F)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)

    # reshape back
    X_scaled = X_scaled.reshape(S, T_steps, T, F)

    return X_scaled.astype(np.float32), scaler

def scale_county_features(X_county):
    S, T_steps, C, Fc = X_county.shape  # [S,12,C,Fc]

    X_flat = X_county.reshape(-1, Fc)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)

    X_scaled = X_scaled.reshape(S, T_steps, C, Fc)

    return X_scaled.astype(np.float32), scaler

# load input features
def load_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    nodes = data["nodes"].astype(object).tolist()
    target_months = data["target_months"].astype(object).tolist()
    y = data["y"] if "y" in data.files else None
    if y is not None and y.size == 0:
        y = None
    return X, y, nodes, target_months


# Reorder to match tract nodes
def load_H_align(H_csv, tract_nodes):
    H_df = pd.read_csv(H_csv, index_col=0)
    # columns should be full tract names
    missing = [t for t in tract_nodes if t not in H_df.columns]
    if missing:
        raise ValueError(f"H is missing {len(missing)} tract columns. Example missing: {missing[0]}")
    H_aligned = H_df[tract_nodes]  # reorder columns to match tract nodes
    return H_aligned



def smoothness_loss(
    pred_tract: torch.Tensor,      # [B,T] or [B,T,1]
    X_tract: torch.Tensor,         # [B,12,T,F]
    sim_threshold: float = 0.5,    # only pairs with cosine sim >= threshold
    use_last_step: bool = True,    # True: use month 12 features, False: mean over 12 months
    per_batch: bool = False,       # False: compute one global similarity matrix using batch-mean features
    max_pairs: int | None = 200000,# subsample pairs if too many (prevents O(T^2) blowup)
    eps: float = 1e-8
) -> torch.Tensor:
    
    # pred: [B,T]
    if pred_tract.dim() == 3:
        pred_tract = pred_tract.squeeze(-1)
    B, T = pred_tract.shape

    # ---- get feature representation per tract ----
    # X_tract: [B,12,T,F]
    if use_last_step:
        feat = X_tract[:, -1, :, :]          # [B,T,F]
    else:
        feat = X_tract.mean(dim=1)           # [B,T,F]

    if not per_batch:
        # use batch-mean feature per tract -> [T,F]
        feat = feat.mean(dim=0)

        # cosine similarity: [T,T]
        feat = feat / (feat.norm(dim=1, keepdim=True) + eps)
        sim = feat @ feat.T  # [T,T]

        # mask pairs >= threshold, exclude diagonal
        mask = (sim >= sim_threshold)
        mask.fill_diagonal_(False)

        idx = mask.nonzero(as_tuple=False)  # [P,2]
        if idx.numel() == 0:
            return pred_tract.new_tensor(0.0)

        # optional subsample
        if max_pairs is not None and idx.shape[0] > max_pairs:
            perm = torch.randperm(idx.shape[0], device=idx.device)[:max_pairs]
            idx = idx[perm]

        i, j = idx[:, 0], idx[:, 1]  # [P]

        # weight by similarity (optional but nice): higher sim => stronger penalty
        w = sim[i, j].clamp(min=0.0)          # [P]

        diff2 = (pred_tract[:, i] - pred_tract[:, j]).pow(2)  # [B,P]
        loss = (w.unsqueeze(0) * diff2).sum() / (w.sum() * B + eps)
        return loss

    else:
        
        # feat: [B,T,F] -> normalize
        feat = feat / (feat.norm(dim=2, keepdim=True) + eps)  # [B,T,F]
        # sim: [B,T,T]
        sim = torch.einsum("btf,buf->btu", feat, feat)

        # mask: [B,T,T]
        mask = sim >= sim_threshold
        eye = torch.eye(T, device=sim.device, dtype=torch.bool).unsqueeze(0)
        mask = mask & (~eye)

        # collect indices per batch (can be large). We'll sample pairs globally if needed.
        idx = mask.nonzero(as_tuple=False)  # [K,3] with columns [b,i,j]
        if idx.numel() == 0:
            return pred_tract.new_tensor(0.0)

        if max_pairs is not None and idx.shape[0] > max_pairs:
            perm = torch.randperm(idx.shape[0], device=idx.device)[:max_pairs]
            idx = idx[perm]

        b = idx[:, 0]
        i = idx[:, 1]
        j = idx[:, 2]

        w = sim[b, i, j].clamp(min=0.0)       # [K]
        diff2 = (pred_tract[b, i] - pred_tract[b, j]).pow(2)  # [K]
        loss = (w * diff2).sum() / (w.sum() + eps)
        return loss

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    def __init__(self, c_in, num_nodes, tem_size):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, 1, kernel_size=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(num_nodes, 1, kernel_size=(1, 1), bias=False)

        self.w = nn.Parameter(torch.randn(num_nodes, c_in))
        nn.init.xavier_uniform_(self.w)

        self.b = nn.Parameter(torch.zeros(tem_size, tem_size))
        self.v = nn.Parameter(torch.randn(tem_size, tem_size))
        nn.init.xavier_uniform_(self.v)

        self.bn = nn.BatchNorm1d(tem_size)

    def forward(self, x):
        # x: [B, C, N, L]
        c1 = x.permute(0, 1, 3, 2)          # [B, C, L, N]
        f1 = self.conv1(c1).squeeze(1)      # [B, L, N]

        c2 = x.permute(0, 2, 1, 3)          # [B, N, C, L]
        f2 = self.conv2(c2).squeeze(1)      # [B, C, L]

        logits = torch.sigmoid(torch.matmul(torch.matmul(f1, self.w), f2) + self.b)
        logits = torch.matmul(self.v, logits)              # [B, L, L]
        logits = logits.permute(0, 2, 1).contiguous()
        logits = self.bn(logits).permute(0, 2, 1).contiguous()

        attn = torch.softmax(logits, dim=-1)               # [B, L, L]
        return attn


class SimpleGraphConv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.lin = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), bias=True)

    def forward(self, x, A):
        # x: [B, C, N, L]
        # A: [N, N]
        Ax = torch.einsum('bcnl,nq->bcql', x, A)
        out = self.lin(Ax)
        return out


class STBlockGCNPoolStyle(nn.Module):
    def __init__(self, c_in, c_out, num_nodes, tem_size, Kt=3):
        super().__init__()
        self.c_out = c_out

        self.time_conv = nn.Conv2d(
            c_in, 2 * c_out,
            kernel_size=(1, Kt),
            padding=(0, Kt // 2),
            bias=True
        )

        self.graph_conv = SimpleGraphConv(c_out, 2 * c_out)
        self.temporal_attention = TemporalAttention(c_out, num_nodes, tem_size)

        self.residual = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), bias=True)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x, A):
        residual = self.residual(x)

        # Temporal gate convolution
        x = self.time_conv(x)
        x1, x2 = torch.split(x, [self.c_out, self.c_out], dim=1)
        x = torch.tanh(x1) * torch.sigmoid(x2)

        # Spatial gate graph convolution
        x = self.graph_conv(x, A)
        x1, x2 = torch.split(x, [self.c_out, self.c_out], dim=1)
        x = torch.tanh(x1) * torch.sigmoid(x2)

        # Temporal attention
        T_coef = self.temporal_attention(x)
        T_coef = T_coef.transpose(-1, -2)
        x = torch.einsum('bcnl,blq->bcnq', x, T_coef)

        out = self.bn(x + residual)
        return out
class HGCN_STGCNPoolStyle(nn.Module):
    def __init__(
        self,
        tract_feat_dim,
        county_feat_dim,
        hidden_dim,
        num_tracts,
        num_counties,
        tem_size=12,
        Kt=3
    ):
        super().__init__()

        self.tract_block = STBlockGCNPoolStyle(
            c_in=tract_feat_dim,
            c_out=hidden_dim,
            num_nodes=num_tracts,
            tem_size=tem_size,
            Kt=Kt
        )

        self.county_block = STBlockGCNPoolStyle(
            c_in=county_feat_dim,
            c_out=hidden_dim,
            num_nodes=num_counties,
            tem_size=tem_size,
            Kt=Kt
        )

        self.predict_tract = nn.Linear(hidden_dim * 2, 1)
        # self.predict_tract = nn.Linear(hidden_dim, 1)
        self.predict_county = nn.Linear(hidden_dim, 1)

    def forward(self, X_tract, X_county, A_tract, A_county, H_transpose):
        Xt = X_tract.permute(0, 3, 2, 1)   # [B, Ft, T, 12]
        Xc = X_county.permute(0, 3, 2, 1)  # [B, Fc, C, 12]

        tract_h = self.tract_block(Xt, A_tract)      # [B, H, T, 12]
        county_h = self.county_block(Xc, A_county)   # [B, H, C, 12]

        tract_last = tract_h[:, :, :, -1].permute(0, 2, 1)     # [B, T, H]
        county_last = county_h[:, :, :, -1].permute(0, 2, 1)   # [B, C, H]

        county_to_tract = torch.einsum('tc,bch->bth', H_transpose, county_last)
        # With Heirarchy
        fused_tract = torch.cat([tract_last, county_to_tract], dim=-1)   # [B, T, 2H]
        # Remove Heirarchy
        # fused_tract = torch.cat([tract_last], dim=-1)
        pred_tract = self.predict_tract(fused_tract).squeeze(-1)         # [B, T]
        pred_county = self.predict_county(county_last).squeeze(-1)       # [B, C]

        return pred_tract, pred_county

class TractCountyDataset(Dataset):
    def __init__(self, X_tract, X_county, y_tract=None, y_county=None):
        self.Xt = torch.from_numpy(X_tract)
        self.Xc = torch.from_numpy(X_county)
        self.yt = None if y_tract is None else torch.from_numpy(y_tract.astype(np.float32))
        self.yc = None if y_county is None else torch.from_numpy(y_county.astype(np.float32))

    def __len__(self):
        return self.Xt.shape[0]

    def __getitem__(self, idx):
        out = {"X_tract": self.Xt[idx], "X_county": self.Xc[idx]}
        if self.yt is not None:
            out["y_tract"] = self.yt[idx]
        if self.yc is not None:
            out["y_county"] = self.yc[idx]
        return out

def _county_key(x: str) -> str:

    s = str(x).strip()

    # remove trailing state tags
    s = re.sub(r",\s*(Indiana|IN)\s*$", "", s, flags=re.IGNORECASE)

    # remove trailing "County"
    s = re.sub(r"\s+County\s*$", "", s, flags=re.IGNORECASE)

    # remove all non-letters (spaces, hyphens, dots, apostrophes)
    s = re.sub(r"[^A-Za-z]", "", s)

    # lowercase
    return s.lower()


def load_county_labels_align(county_csv, target_months, county_names):
    df = pd.read_csv(county_csv)

    if "name" not in df.columns or "date" not in df.columns or "filings_count" not in df.columns:
        raise ValueError("CountyLabels.csv must contain columns: name, date, filings_count")

    df["name_key"] = df["name"].apply(_county_key)
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()

    tm = [pd.to_datetime(m).to_period("M").to_timestamp() for m in target_months]

    df_wide = df.pivot(index="month", columns="name_key", values="filings_count")

    county_names_key = [_county_key(c) for c in county_names]

    missing = [c for c in county_names_key if c not in df_wide.columns]
    if missing:
        example_cols = list(df_wide.columns)[:20]
        raise ValueError(
            f"Missing counties in CountyLabels.csv after normalization. Example missing: {missing[0]}\n"
            f"Example label county keys: {example_cols}"
        )

    df_wide = df_wide[county_names_key]

    # Create full [S, C] matrix, fill missing months with NaN
    y_full = np.full((len(tm), len(county_names_key)), np.nan, dtype=np.float32)

    for i, m in enumerate(tm):
        if m in df_wide.index:
            y_full[i] = df_wide.loc[m].to_numpy(dtype=np.float32)

    return y_full

class EvictionHGCNStaticWrapper(nn.Module):
    def __init__(self, hgcn_core, out_dim=1):
        super().__init__()
        self.core = hgcn_core
        self.out_dim = out_dim

    def forward(self, X_tract, X_county):
        """
        X_tract:  [B,12,T,F]
        X_county: [B,12,C,Fc]
        returns:  [B,T]
        """
        # to [B,F,T,12]
        x = X_tract.permute(0, 3, 2, 1).contiguous()
        xc = X_county.permute(0, 3, 2, 1).contiguous()

        y, _, _ = self.core(x, xc)  # y: [B,out_dim,T,?] (often last dim is 1)

        # make it [B,T]
        if y.dim() == 4 and y.size(-1) == 1:
            y = y.squeeze(-1)  # [B,out_dim,T]
        # if out_dim==1, squeeze channel
        if y.dim() == 3 and y.size(1) == 1:
            y = y.squeeze(1)   # [B,T]
        return y

# adding new coe after X, y_tract, tract_nodes
# -------------------------
# Load everything
# -------------------------
X, y_tract, tract_nodes, target_months = load_npz(NPZ_PATH)

def normalize_tract_label(s: str) -> str:
    if s is None:
        return None
    s0 = str(s).strip().replace(";", ",")
    s0 = " ".join(s0.split())

    m = re.search(r"\bCensus\s+Tract\s+([0-9]+(?:\.[0-9]+)?)\b", s0, flags=re.IGNORECASE)
    if not m:
        return None
    tract = m.group(1)

    after = s0[m.end():]
    m2 = re.search(r"\b([^,]+?)\s+County\b", after, flags=re.IGNORECASE)
    if not m2:
        m2 = re.search(r"\b([^,]+?)\s+County\b", s0, flags=re.IGNORECASE)
        if not m2:
            return None

    county = re.sub(r"\s+", " ", m2.group(1).strip()).lower()
    return f"census tract {tract.lower()} | {county} county"


def load_A_align(A_csv: str, tract_nodes: list):
    A_df = pd.read_csv(A_csv, index_col=0)

    # normalize adjacency labels
    A_df.index   = [normalize_tract_label(x) for x in A_df.index]
    A_df.columns = [normalize_tract_label(x) for x in A_df.columns]

    if any(v is None for v in A_df.index) or any(v is None for v in A_df.columns):
        bad_i = [i for i,v in enumerate(A_df.index) if v is None][:10]
        bad_c = [i for i,v in enumerate(A_df.columns) if v is None][:10]
        raise ValueError(f"Adjacency has un-normalizable labels. Bad index rows: {bad_i}, bad cols: {bad_c}")

    # normalize tract nodes
    tract_nodes_norm = [normalize_tract_label(x) for x in tract_nodes]
    if any(v is None for v in tract_nodes_norm):
        bad = [tract_nodes[i] for i,v in enumerate(tract_nodes_norm) if v is None][:10]
        raise ValueError(f"NPZ nodes have un-normalizable labels. Examples: {bad}")

    # ensure all nodes exist in A
    missing = [n for n in tract_nodes_norm if n not in A_df.index]
    if missing:
        raise ValueError(f"A_tract is missing some tract labels after normalization. Example missing: {missing[0]}")

    # align
    A_aligned = A_df.loc[tract_nodes_norm, tract_nodes_norm]
    return A_aligned


data = np.load(NPZ_PATH, allow_pickle=True)
tract_nodes = data["nodes"].tolist()

A_df = load_A_align(A_TRACT_CSV, tract_nodes)
print("A aligned:", A_df.shape)
print("Example label:", A_df.index[0])

import random
import numpy as np
import torch


# -------------------------
# Random Seed
# -------------------------
SEED = 46

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# For reproducibility
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import copy

H_df = load_H_align(H_CSV, tract_nodes)
A_df = load_A_align(A_TRACT_CSV, tract_nodes)

# Torch tensors
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def build_county_mean_aggregator(H_bin: torch.Tensor):
    """
    H_bin: [C, T] binary matrix
           H_bin[c, t] = 1 if tract t belongs to county c

    Returns:
        H_mean: [C, T]
        so that pred_county = pred_tract @ H_mean.T gives county mean prediction
    """
    counts = H_bin.sum(dim=1, keepdim=True).clamp(min=1.0)   # [C,1]
    H_mean = H_bin / counts
    return H_mean
H_bin = torch.tensor(H_df.to_numpy(dtype=np.float32), device=device)  # [C, T]
transmit = H_bin.T
H_mean = build_county_mean_aggregator(H_bin)                          # [C, T]

# A_bin = torch.tensor(A_df.to_numpy(dtype=np.float32), device=device)  # [T, T]
A_tract = torch.tensor(A_df.to_numpy(dtype=np.float32), device=device)  # [T,T]
county_names = H_df.index.tolist()


def load_npz_X_only(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    X = d["X"].astype(np.float32)  # [S,12,C,Fc]
    nodes = d["nodes"].astype(object).tolist()  # county names
    target_months = d["target_months"].astype(object).tolist()
    return X, nodes, target_months

X_county, county_nodes_npz, target_months_c = load_npz_X_only(COUNTY_NPZ_PATH)

# ensure same county order as H_df.index
if county_nodes_npz != county_names:
    # reorder to match H_df.index
    idx = [county_nodes_npz.index(c) for c in county_names]
    X_county = X_county[:, :, idx, :]

def load_A_county_align(A_csv, county_names):
    A = pd.read_csv(A_csv, index_col=0)
    # align rows/cols to county_names
    missing_r = [c for c in county_names if c not in A.index]
    missing_c = [c for c in county_names if c not in A.columns]
    if missing_r or missing_c:
        ex = (missing_r[0] if missing_r else missing_c[0])
        raise ValueError(f"County adjacency missing county label example: {ex}")
    return A.loc[county_names, county_names]

A_county_df = load_A_county_align(A_COUNTY_CSV, county_names)
A_county = torch.tensor(A_county_df.to_numpy(dtype=np.float32), device=device)  # [C,C]

print("target_months:", target_months)
# print("county CSV months:", df["month"].unique()[:10])
print("COUNTY_LABELS_CSV path:", COUNTY_LABELS_CSV)

df_check = pd.read_csv(COUNTY_LABELS_CSV)
print(df_check.head())
print(df_check.columns)
print(df_check["date"].head(20).tolist())
print(df_check["date"].tail(20).tolist())
# Optional county labels
# y_county = None
if COUNTY_LABELS_CSV is not None and Path(COUNTY_LABELS_CSV).exists():
  y_county = load_county_labels_align(COUNTY_LABELS_CSV, target_months, county_names)  # [S, C]
  print(y_county)

# Build dataset/loader
X, scaler_tract = scale_tract_features(X)
X_county, scaler_county = scale_county_features(X_county)

dataset = TractCountyDataset(
    X,
    X_county,
    y_tract=y_tract,
    y_county=y_county
)
# X, scaler_tract = scale_tract_features(X)
# X_county, scaler_county = scale_county_features(X_county)
# dataset = TractCountyDataset(X, X_county, y_tract=y_tract, y_county=y_county)


H_bin = torch.tensor(H_df.to_numpy(dtype=np.float32), device=device)
A_tract = torch.tensor(A_df.to_numpy(dtype=np.float32), device=device)
A_county = torch.tensor(A_county_df.to_numpy(dtype=np.float32), device=device)


# Simple time split (adjust as you like)
n = len(dataset)
# n_train = int(0.7 * n)
# n_val   = int(0.15 * n)
# n_test  = n - n_train - n_val

n_train = 5
n_val    =4
n_test   =4

# train_ds, val_ds, test_ds = torch.utils.data.random_split(
#     dataset, [n_train, n_val, n_test],
#     generator=torch.Generator().manual_seed(42)
# )

train_ds = torch.utils.data.Subset(dataset, list(range(0, n_train)))
val_ds   = torch.utils.data.Subset(dataset, list(range(n_train, n_train + n_val)))
test_ds  = torch.utils.data.Subset(dataset, list(range(n_train + n_val, n)))

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=False)
test_loader  = DataLoader(test_ds, batch_size=16, shuffle=False, drop_last=False)


H_transpose = H_bin.T  # [T,C]

MODEL = HGCN_STGCNPoolStyle(
    tract_feat_dim=X.shape[-1],
    county_feat_dim=X_county.shape[-1],
    hidden_dim=128,
    num_tracts=X.shape[2],
    num_counties=X_county.shape[2],
    tem_size=X.shape[1],
    Kt=3
).to(device)


# -------------------------
# Loss weights
# -------------------------
alpha_coarse = 0.2   # weight for coarse loss
lambda_county = 0.4
lambda_smooth = 0 # weight for smoothness loss

opt = torch.optim.Adam(MODEL.parameters(), lr=1e-1)

def compute_losses(batch):
    Xt = batch["X_tract"].to(device)     # [B,12,T,F]
    Xc = batch["X_county"].to(device)    # [B,12,C,Fc]

    pred_tract, pred_county_direct = MODEL(
        Xt, Xc, A_tract, A_county, H_transpose
    )  # pred_tract:[B,T], pred_county_direct:[B,C]

    losses = {}
    total = pred_tract.new_tensor(0.0)

    # -------------------------
    # County supervision
    # -------------------------
    if "y_county" in batch:
        yc = batch["y_county"].to(device)   # [B,C]
        mask = ~torch.isnan(yc)

        # coarse loss: county = sum of tracts
        pred_county_from_tract = pred_tract @ H_bin.T   # [B,C]

        if mask.sum() > 0:
            coarse = F.mse_loss(pred_county_from_tract[mask], yc[mask])
            county = F.mse_loss(pred_county_direct[mask], yc[mask])

            losses["coarse"] = coarse
            losses["county"] = county

            total = total + alpha_coarse * coarse + lambda_county * county
        else:
            losses["coarse"] = pred_tract.new_tensor(0.0)
            losses["county"] = pred_tract.new_tensor(0.0)
    else:
        losses["coarse"] = pred_tract.new_tensor(0.0)
        losses["county"] = pred_tract.new_tensor(0.0)

    # -------------------------
    # Smoothness loss
    # -------------------------
    smooth = smoothness_loss(
        pred_tract=pred_tract,
        X_tract=Xt,
        sim_threshold=0.75,
        use_last_step=True,
        per_batch=False,
        max_pairs=200000
    )

    if torch.isnan(smooth) or torch.isinf(smooth):
        smooth = pred_tract.new_tensor(0.0)

    losses["smooth"] = smooth
    total = total + lambda_smooth * smooth

    losses["total"] = total
    return losses, pred_tract, pred_county_direct

@torch.no_grad()
def evaluate(loader):
    MODEL.eval()
    agg = {"total": 0.0, "coarse": 0.0, "county": 0.0, "smooth": 0.0}
    count = 0

    for batch in loader:
        losses, _, _ = compute_losses(batch)
        bsz = batch["X_tract"].shape[0]
        count += bsz

        for k in agg:
            if k in losses:
                agg[k] += float(losses[k]) * bsz

    for k in agg:
        agg[k] = agg[k] / max(count, 1)

    return agg

# -------------------------
# Train
# -------------------------
# EPOCHS = 100

# for epoch in range(1, EPOCHS + 1):
#     MODEL.train()
#     for batch in train_loader:
#         opt.zero_grad()
#         losses, _, _ = compute_losses(batch)
#         losses["total"].backward()
#         opt.step()

#     val_metrics = evaluate(val_loader)
#     print(f"Epoch {epoch:03d} | val total={val_metrics['total']:.4f} "
#       f"| coarse={val_metrics['coarse']:.4f} "
#       f"| county={val_metrics['county']:.4f} "
#       f"| smooth={val_metrics['smooth']:.4f}")

EPOCHS = 1000
PATIENCE = 10

best_val_loss = float("inf")
best_epoch = 0
epochs_no_improve = 0
best_model_state = None

for epoch in range(1, EPOCHS + 1):
    MODEL.train()
    train_loss_sum = 0.0
    train_count = 0

    for batch in train_loader:
        opt.zero_grad()
        losses, _, _ = compute_losses(batch)
        losses["total"].backward()
        opt.step()

        bsz = batch["X_tract"].shape[0]
        train_loss_sum += float(losses["total"].item()) * bsz
        train_count += bsz

    train_loss_avg = train_loss_sum / max(train_count, 1)

    val_metrics = evaluate(val_loader)
    val_total = val_metrics["total"]

    print(
        f"Epoch {epoch:03d} "
        f"| train total={train_loss_avg:.4f} "
        f"| val total={val_metrics['total']:.4f} "
        f"| coarse={val_metrics['coarse']:.4f} "
        f"| county={val_metrics['county']:.4f} "
        f"| smooth={val_metrics['smooth']:.4f}"
    )

    # Early stopping check
    if val_total < best_val_loss:
        best_val_loss = val_total
        best_epoch = epoch
        epochs_no_improve = 0
        best_model_state = copy.deepcopy(MODEL.state_dict())
        print(f"  -> New best model saved at epoch {epoch}")
    else:
        epochs_no_improve += 1
        print(f"  -> No improvement for {epochs_no_improve}/{PATIENCE} epoch(s)")

    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping triggered at epoch {epoch}")
        print(f"Best epoch was {best_epoch} with val total = {best_val_loss:.4f}")
        break

# Load best model back after training
if best_model_state is not None:
    MODEL.load_state_dict(best_model_state)
    print(f"Loaded best model from epoch {best_epoch} with val total = {best_val_loss:.4f}")
    # -------------------------
    # Save best model
    # -------------------------


    SAVE_PATH = f"/content/drive/My Drive/Eviction Project/Data/DatawithAll/Indiana/models/hgcn_coarse{alpha_coarse}_county{lambda_county}_smooth{lambda_smooth}_seed{SEED}.pth"

    torch.save({
        "model_state_dict": MODEL.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }, SAVE_PATH)

    print(f"Model saved to: {SAVE_PATH}")

# Check on Test
import pandas as pd
import numpy as np
import torch
import math
import re
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

CSV_PATH = "/content/drive/My Drive/Eviction Project/Data/DatawithAll/Indiana/InputFeaturesLabel/Label/formatted_output_with_county.csv"

def normalize_month(x):
    x = str(x).strip()
    try:
        return pd.to_datetime(x, format="%b-%y").to_period("M").to_timestamp()
    except:
        return pd.to_datetime(x).to_period("M").to_timestamp()

def normalize_tract_label(s: str):
    if s is None:
        return None

    s0 = str(s).strip()
    s0 = " ".join(s0.split())

    m = re.search(r"Census\s+Tract\s+([0-9]+(?:\.[0-9]+)?)", s0, flags=re.IGNORECASE)
    if not m:
        return None

    tract = m.group(1)

    m2 = re.search(r",\s*([^,]+?)\s+County", s0, flags=re.IGNORECASE)
    if not m2:
        return None

    county = m2.group(1).strip().lower()

    return f"census tract {tract.lower()} | {county} county"


# -------------------------
# Load tract-level ground truth
# -------------------------
df = pd.read_csv(CSV_PATH)

# First column is month
df = df.rename(columns={df.columns[0]: "month"})

# Normalize months
df["month_norm"] = df["month"].apply(normalize_month)

# Convert wide tract columns into long format
df_long = df.melt(
    id_vars=["month", "month_norm"],
    var_name="tract_name",
    value_name="y_true"
)

# Normalize tract names
df_long["tract_norm"] = df_long["tract_name"].apply(normalize_tract_label)

# Drop missing labels / bad tract names
df_long = df_long.dropna(subset=["y_true", "tract_norm"])

# Build lookup: (month, tract) -> true value
gt_lookup = df_long.set_index(["month_norm", "tract_norm"])["y_true"].to_dict()

print("GT pairs:", len(gt_lookup))


# -------------------------
# Normalize model node/month labels
# -------------------------
tract_nodes_norm = [normalize_tract_label(x) for x in tract_nodes]
target_months_norm = [
    pd.to_datetime(m).to_period("M").to_timestamp()
    for m in target_months
]


# -------------------------
# Predict function
# -------------------------
@torch.no_grad()
def predict_dataset(loader):
    MODEL.eval()
    preds_all = []

    for batch in loader:
        Xt = batch["X_tract"].to(device)
        Xc = batch["X_county"].to(device)

        pred_tract, pred_county = MODEL(
            Xt, Xc, A_tract, A_county, H_transpose
        )

        preds_all.append(pred_tract.cpu().numpy())

    return np.concatenate(preds_all, axis=0)


# -------------------------
# Test-only prediction
# -------------------------
test_loader_rmse = DataLoader(test_ds, batch_size=16, shuffle=False)
pred_test = predict_dataset(test_loader_rmse)

print("Test pred shape:", pred_test.shape)  # [n_test, T]



# -------------------------
# Original test indices
# -------------------------
test_indices = list(range(n_train + n_val, n_train + n_val + n_test))


print("Test months:")
for i in test_indices:
    print(i, target_months_norm[i])


# -------------------------
# Compute test tract-level RMSE
# -------------------------
y_true_list = []
y_pred_list = []

for local_s, original_s in enumerate(test_indices):
    month_s = target_months_norm[original_s]

    for t in range(pred_test.shape[1]):
        tract_t = tract_nodes_norm[t]

        if tract_t is None:
            continue

        key = (month_s, tract_t)

        if key in gt_lookup:
            y_true_list.append(float(gt_lookup[key]))
            y_pred_list.append(float(pred_test[local_s, t]))

y_true_test = np.array(y_true_list)
y_pred_test = np.array(y_pred_list)

print("Test matched pairs:", len(y_true_test))

if len(y_true_test) == 0:
    print("No test matches found — likely month or tract normalization mismatch")
else:
    test_rmse = math.sqrt(np.mean((y_pred_test - y_true_test) ** 2))

    # Spearman correlation
    spearman_corr, spearman_pvalue = spearmanr(y_true_test, y_pred_test)

    print("Test tract-level RMSE:", test_rmse)
    print("Test tract-level Spearman correlation:", spearman_corr)

# Check on Validation
import pandas as pd
import numpy as np
import torch
import math
import re
from torch.utils.data import DataLoader

CSV_PATH = "/content/drive/My Drive/Eviction Project/Data/DatawithAll/Indiana/InputFeaturesLabel/Label/formatted_output_with_county.csv"

def normalize_month(x):
    x = str(x).strip()
    try:
        return pd.to_datetime(x, format="%b-%y").to_period("M").to_timestamp()
    except:
        return pd.to_datetime(x).to_period("M").to_timestamp()

def normalize_tract_label(s: str):
    if s is None:
        return None

    s0 = str(s).strip()
    s0 = " ".join(s0.split())

    m = re.search(r"Census\s+Tract\s+([0-9]+(?:\.[0-9]+)?)", s0, flags=re.IGNORECASE)
    if not m:
        return None

    tract = m.group(1)

    m2 = re.search(r",\s*([^,]+?)\s+County", s0, flags=re.IGNORECASE)
    if not m2:
        return None

    county = m2.group(1).strip().lower()

    return f"census tract {tract.lower()} | {county} county"


# -------------------------
# Load tract-level ground truth
# -------------------------
df = pd.read_csv(CSV_PATH)

# First column is month
df = df.rename(columns={df.columns[0]: "month"})

# Normalize months
df["month_norm"] = df["month"].apply(normalize_month)

# Convert wide tract columns into long format
df_long = df.melt(
    id_vars=["month", "month_norm"],
    var_name="tract_name",
    value_name="y_true"
)

# Normalize tract names
df_long["tract_norm"] = df_long["tract_name"].apply(normalize_tract_label)

# Drop missing labels / bad tract names
df_long = df_long.dropna(subset=["y_true", "tract_norm"])

# Build lookup: (month, tract) -> true value
gt_lookup = df_long.set_index(["month_norm", "tract_norm"])["y_true"].to_dict()

print("GT pairs:", len(gt_lookup))


# -------------------------
# Normalize model node/month labels
# -------------------------
tract_nodes_norm = [normalize_tract_label(x) for x in tract_nodes]
target_months_norm = [
    pd.to_datetime(m).to_period("M").to_timestamp()
    for m in target_months
]


# -------------------------
# Predict function
# -------------------------
@torch.no_grad()
def predict_dataset(loader):
    MODEL.eval()
    preds_all = []

    for batch in loader:
        Xt = batch["X_tract"].to(device)
        Xc = batch["X_county"].to(device)

        pred_tract, pred_county = MODEL(
            Xt, Xc, A_tract, A_county, H_transpose
        )

        preds_all.append(pred_tract.cpu().numpy())

    return np.concatenate(preds_all, axis=0)


# -------------------------
# Validation-only prediction
# -------------------------
val_loader_rmse = DataLoader(val_ds, batch_size=16, shuffle=False)
pred_val = predict_dataset(val_loader_rmse)

print("Validation pred shape:", pred_val.shape)  # [n_val, T]


# -------------------------
# Original validation indices
# -------------------------
val_indices = list(range(n_train, n_train + n_val))

print("Validation months:")
for i in val_indices:
    print(i, target_months_norm[i])


# -------------------------
# Compute validation tract-level RMSE
# -------------------------
y_true_list = []
y_pred_list = []

for local_s, original_s in enumerate(val_indices):
    month_s = target_months_norm[original_s]

    for t in range(pred_val.shape[1]):
        tract_t = tract_nodes_norm[t]

        if tract_t is None:
            continue

        key = (month_s, tract_t)

        if key in gt_lookup:
            y_true_list.append(float(gt_lookup[key]))
            y_pred_list.append(float(pred_val[local_s, t]))

y_true_val = np.array(y_true_list)
y_pred_val = np.array(y_pred_list)

print("Validation matched pairs:", len(y_true_val))

if len(y_true_val) == 0:
    print("No validation matches found — likely month or tract normalization mismatch")
else:
    val_rmse = math.sqrt(np.mean((y_pred_val - y_true_val) ** 2))
    print("Validation tract-level RMSE:", val_rmse)

import pandas as pd
import numpy as np
import torch
import math
import re
from torch.utils.data import DataLoader
CSV_PATH = "/content/drive/My Drive/Eviction Project/Data/DatawithAll/Indiana/InputFeaturesLabel/Label/formatted_output_with_county.csv"
def normalize_month(x):
    x = str(x).strip()
    try:
        return pd.to_datetime(x, format="%b-%y").to_period("M").to_timestamp()
    except:
        return pd.to_datetime(x).to_period("M").to_timestamp()

def normalize_tract_label(s: str):
    if s is None:
        return None
    s0 = str(s).strip()
    s0 = " ".join(s0.split())

    m = re.search(r"Census\s+Tract\s+([0-9]+(?:\.[0-9]+)?)", s0, flags=re.IGNORECASE)
    if not m:
        return None
    tract = m.group(1)

    m2 = re.search(r",\s*([^,]+?)\s+County", s0, flags=re.IGNORECASE)
    if not m2:
        return None

    county = m2.group(1).strip().lower()
    return f"census tract {tract.lower()} | {county} county"

df = pd.read_csv(CSV_PATH)

# First column is month
df = df.rename(columns={df.columns[0]: "month"})

# Normalize months
df["month_norm"] = df["month"].apply(normalize_month)

# Melt to long format
df_long = df.melt(
    id_vars=["month", "month_norm"],
    var_name="tract_name",
    value_name="y_true"
)

# Normalize tract names
df_long["tract_norm"] = df_long["tract_name"].apply(normalize_tract_label)

# Drop missing
df_long = df_long.dropna(subset=["y_true", "tract_norm"])

# Build lookup
gt_lookup = df_long.set_index(["month_norm", "tract_norm"])["y_true"].to_dict()

print("GT pairs:", len(gt_lookup))

tract_nodes_norm = [normalize_tract_label(x) for x in tract_nodes]
target_months_norm = [pd.to_datetime(m).to_period("M").to_timestamp() for m in target_months]

@torch.no_grad()
def predict_dataset(loader):
    MODEL.eval()
    preds_all = []

    for batch in loader:
        Xt = batch["X_tract"].to(device)
        Xc = batch["X_county"].to(device)

        pred_tract, pred_county = MODEL(Xt, Xc, A_tract, A_county, H_transpose)
        preds_all.append(pred_tract.cpu().numpy())

    return np.concatenate(preds_all, axis=0)

full_loader = DataLoader(dataset, batch_size=16, shuffle=False)
pred_all = predict_dataset(full_loader)

print("Pred shape:", pred_all.shape)  # [S, T]

y_true_list = []
y_pred_list = []

for s in range(pred_all.shape[0]):
    month_s = target_months_norm[s]

    for t in range(pred_all.shape[1]):
        tract_t = tract_nodes_norm[t]
        if tract_t is None:
            continue

        key = (month_s, tract_t)

        if key in gt_lookup:
            y_true_list.append(float(gt_lookup[key]))
            y_pred_list.append(float(pred_all[s, t]))

y_true = np.array(y_true_list)
y_pred = np.array(y_pred_list)

print("Matched pairs:", len(y_true))

if len(y_true) == 0:
    print(" No matches found — likely normalization mismatch")
else:
    rmse = math.sqrt(np.mean((y_pred - y_true) ** 2))
    print(" RMSE:", rmse)

