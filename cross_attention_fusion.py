# Multimodal Cross-Attention Fusion Framework
import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    matthews_corrcoef
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


mol_df = pd.read_csv(
    "Molformer_embeddings_768.csv"
)

sel_df = pd.read_csv(
    "SELFormer_embeddings_768.csv"
)

uni_df = pd.read_csv(
    "UniMol2_embeddings_512.csv"
)


print("\nOriginal Shapes")

print("MolFormer :", mol_df.shape)

print("SELFormer :", sel_df.shape)

print("UniMol2   :", uni_df.shape)


merge_keys = [
    "SMILES"
]

mol_df = mol_df.drop_duplicates(
    subset=merge_keys
)

sel_df = sel_df.drop_duplicates(
    subset=merge_keys
)

uni_df = uni_df.drop_duplicates(
    subset=merge_keys
)

print("\nShapes After Duplicate Removal")

print("MolFormer :", mol_df.shape)

print("SELFormer :", sel_df.shape)

print("UniMol2   :", uni_df.shape)

mol_cols = [
    c for c in mol_df.columns
    if c.startswith("emb_no.")
]

sel_cols = [
    c for c in sel_df.columns
    if c.startswith("selformer_emb.")
]

uni_cols = [
    c for c in uni_df.columns
    if c.startswith("unimol_emb.")
]

df = mol_df[
    merge_keys + mol_cols
].copy()

df = df.merge(
    sel_df[merge_keys + sel_cols],
    on=merge_keys,
    how="inner"
)

df = df.merge(
    uni_df[merge_keys + uni_cols],
    on=merge_keys,
    how="inner"
)

print("\nMerged Shape:", df.shape)


X_mol = df[mol_cols].values

X_sel = df[sel_cols].values

X_uni = df[uni_cols].values

y = df["Target"].values.astype(np.float32)

scaler_mol = StandardScaler()

scaler_sel = StandardScaler()

scaler_uni = StandardScaler()

X_mol = scaler_mol.fit_transform(X_mol)

X_sel = scaler_sel.fit_transform(X_sel)

X_uni = scaler_uni.fit_transform(X_uni)


indices = np.arange(len(y))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.15,
    stratify=y,
    random_state=42
)

train_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.1765,
    stratify=y[train_idx],
    random_state=42
)

print("\nDataset Split")

print("Train:", len(train_idx))

print("Validation:", len(val_idx))

print("Test:", len(test_idx))

class FusionDataset(Dataset):

    def __init__(
        self,
        mol,
        sel,
        uni,
        y,
        indices
    ):

        self.mol = mol[indices]
        self.sel = sel[indices]
        self.uni = uni[indices]
        self.y = y[indices]

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (

            torch.tensor(
                self.mol[idx],
                dtype=torch.float32
            ),

            torch.tensor(
                self.sel[idx],
                dtype=torch.float32
            ),

            torch.tensor(
                self.uni[idx],
                dtype=torch.float32
            ),

            torch.tensor(
                self.y[idx],
                dtype=torch.float32
            )
        )

train_dataset = FusionDataset(
    X_mol,
    X_sel,
    X_uni,
    y,
    train_idx
)

val_dataset = FusionDataset(
    X_mol,
    X_sel,
    X_uni,
    y,
    val_idx
)

test_dataset = FusionDataset(
    X_mol,
    X_sel,
    X_uni,
    y,
    test_idx
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

class CrossAttentionFusion(nn.Module):

    def __init__(self):

        super().__init__()

        self.mol_proj = nn.Linear(
            768,
            256
        )

        self.sel_proj = nn.Linear(
            768,
            256
        )

        self.uni_proj = nn.Linear(
            512,
            256
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            batch_first=True
        )

        self.gate_net = nn.Sequential(

            nn.Linear(256 * 3, 128),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(128, 3)
        )

        self.fusion = nn.Sequential(

            nn.Linear(256 * 3, 512),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(512, 256)
        )

        self.classifier = nn.Sequential(

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(
        self,
        mol,
        sel,
        uni
    ):

        mol = self.mol_proj(mol)

        sel = self.sel_proj(sel)

        uni = self.uni_proj(uni)

        x = torch.stack(
            [mol, sel, uni],
            dim=1
        )

        attn_out, attn_weights = self.cross_attn(
            x,
            x,
            x
        )

        flat = attn_out.reshape(
            attn_out.size(0),
            -1
        )

        gates = F.softmax(

            self.gate_net(flat),

            dim=1
        )

        g_mol = gates[:, 0].unsqueeze(1)

        g_sel = gates[:, 1].unsqueeze(1)

        g_uni = gates[:, 2].unsqueeze(1)

        weighted = torch.cat([

            mol * g_mol,

            sel * g_sel,

            uni * g_uni

        ], dim=1)

        fused_embedding = self.fusion(
            weighted
        )

        logits = self.classifier(
            fused_embedding
        )

        return (
            logits,
            fused_embedding,
            gates,
            attn_weights
        )

model = CrossAttentionFusion().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5
)

best_val_loss = np.inf

patience = 10

counter = 0

epochs = 100

print("\nStarting Training...\n")

for epoch in range(epochs):

    model.train()

    train_loss = 0

    for mol, sel, uni, target in train_loader:

        mol = mol.to(device)

        sel = sel.to(device)

        uni = uni.to(device)

        target = target.unsqueeze(1).to(device)

        optimizer.zero_grad()

        logits, fused, gates, attn = model(
            mol,
            sel,
            uni
        )

        loss = criterion(
            logits,
            target
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    model.eval()

    val_loss = 0

    all_probs = []

    all_targets = []

    with torch.no_grad():

        for mol, sel, uni, target in val_loader:

            mol = mol.to(device)

            sel = sel.to(device)

            uni = uni.to(device)

            target = target.unsqueeze(1).to(device)

            logits, fused, gates, attn = model(
                mol,
                sel,
                uni
            )

            loss = criterion(
                logits,
                target
            )

            val_loss += loss.item()

            probs = torch.sigmoid(
                logits
            ).cpu().numpy()

            all_probs.extend(
                probs.flatten()
            )

            all_targets.extend(
                target.cpu().numpy().flatten()
            )

    avg_val_loss = val_loss / len(val_loader)

    scheduler.step(avg_val_loss)

    preds = (
        np.array(all_probs) > 0.5
    ).astype(int)

    auc = roc_auc_score(
        all_targets,
        all_probs
    )

    f1 = f1_score(
        all_targets,
        preds
    )

    mcc = matthews_corrcoef(
        all_targets,
        preds
    )

    print(

        f"Epoch {epoch+1:03d} | "

        f"Train Loss: {avg_train_loss:.4f} | "

        f"Val Loss: {avg_val_loss:.4f} | "

        f"AUC: {auc:.4f} | "

        f"F1: {f1:.4f} | "

        f"MCC: {mcc:.4f}"
    )

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        counter = 0

        torch.save(

            model.state_dict(),

            "best_cross_attention_model.pt"
        )

        print("Best model saved")

    else:

        counter += 1

        if counter >= patience:

            print("\nEarly stopping triggered")

            break

model.load_state_dict(

    torch.load(
        "best_cross_attention_model.pt"
    )
)

model.eval()

print("\nGenerating fused embeddings...")

X_mol_tensor = torch.tensor(
    X_mol,
    dtype=torch.float32
).to(device)

X_sel_tensor = torch.tensor(
    X_sel,
    dtype=torch.float32
).to(device)

X_uni_tensor = torch.tensor(
    X_uni,
    dtype=torch.float32
).to(device)

with torch.no_grad():

    logits, fused_embeddings, gates, attn = model(

        X_mol_tensor,

        X_sel_tensor,

        X_uni_tensor
    )

fused_embeddings = (
    fused_embeddings.cpu().numpy()
)

gates = gates.cpu().numpy()

fusion_cols = [

    f"fusion_emb.{i}"

    for i in range(256)
]

fusion_df = pd.DataFrame(

    fused_embeddings,

    columns=fusion_cols
)

weights_df = pd.DataFrame({

    "MolFormer_weight": gates[:, 0],

    "SELFormer_weight": gates[:, 1],

    "UniMol2_weight": gates[:, 2]
})

avg_mol = gates[:, 0].mean()

avg_sel = gates[:, 1].mean()

avg_uni = gates[:, 2].mean()

print("\nAverage Modality Contributions")

print(f"MolFormer : {avg_mol:.4f}")

print(f"SELFormer : {avg_sel:.4f}")

print(f"UniMol2   : {avg_uni:.4f}")

avg_df = pd.DataFrame({

    "Modality": [

        "MolFormer",

        "SELFormer",

        "UniMol2"
    ],

    "Average_Contribution": [

        avg_mol,

        avg_sel,

        avg_uni
    ]
})

avg_df.to_csv(

    "Average_Modality_Contributions.csv",

    index=False
)

final_df = pd.concat([

    df[[
        "SMILES"
    ]].reset_index(drop=True),

    weights_df,

    fusion_df

], axis=1)


final_df.to_csv(

    "CrossAttention_Fused_Embeddings.csv",

    index=False
)

print("\nSaved:")

print("1. CrossAttention_Fused_Embeddings.csv")

print("2. Average_Modality_Contributions.csv")
