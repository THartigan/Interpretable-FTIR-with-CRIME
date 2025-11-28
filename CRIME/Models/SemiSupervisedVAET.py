import os
import sys
script_path = os.path.dirname(os.path.abspath(__file__))
crime_dir = os.path.abspath(os.path.join(script_path, ".."))
sys.path.insert(0, crime_dir)
import lime.explanation
import torch
import numpy as np
from Processing.Sample import Sample
import numpy as np
from torch.utils.data import DataLoader, TensorDataset 
import torch.nn as nn
import torch.optim as optimise
from torch.optim.lr_scheduler import StepLR
from Models.Core_CNN import Core_CNN
from Models.Core_CNN_TPL import Core_CNN_TPL
from Models.SCNN_TPL import SCNN_TPL
from Models.SCNN_TPL3 import SCNN_TPL3
from Processing.Trainer import Trainer
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import wandb

# data = Trainer.load_data(1, )

import tensorflow as tf
import torch
import pandas as pd
import numpy as np
import crime as cr
from crime.CRIME_functions import run_CRIME
import crime.lime_processing_functions as lpf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from Processing.model_handling import get_fold_numbers
from Processing.model_handling import get_models_from_sweep
from Models.CombinationModel import CombinationModel
import random
import torch.nn.functional as F

seed = 42
os.environ["PYTHONHASHSEED"] = str(seed)          # hashes & dict iteration
random.seed(seed)                                 # `random` std‑lib
np.random.seed(seed)                              # NumPy
torch.manual_seed(seed)                           # PyTorch CPU
torch.cuda.manual_seed_all(seed)                  # all GPU devices
tf.random.set_seed(seed)                          # TensorFlow
# make CuDNN deterministic
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Model Definitions
# class ConvExtractor(nn.Module):
#     def __init__(self, input_dim, hidden_dim, latent_dim, lime_only=False):
#         super().__init__()
#         self.lime_only = lime_only
#         self.relu = nn.ReLU(inplace=True)
#         self.bn_input = nn.BatchNorm1d(input_dim)
#         num_abstract_dims = 1
#         self.input_conv_1 = nn.Conv1d(1, num_abstract_dims, kernel_size=3, stride=2, padding=0)
#         self.bn_conv1 = nn.BatchNorm1d(1201)
#         self.input_conv_7 = nn.Conv1d(1, num_abstract_dims, kernel_size=300, stride=50, padding=0)
#         self.bn_conv7 = nn.BatchNorm1d(43)
#         flattened_length = 3647 #input_dim + num_abstract_dims * ((input_dim - 2) + (input_dim - 299)) #+ (input_dim - 3) + (input_dim - 4) + (input_dim - 5) + (input_dim - 23) + (input_dim - 299))
#         self.fc_hidden = nn.Linear(flattened_length, hidden_dim)

#         # self.bn_fc = nn.BatchNorm1d(hidden_dim)

#     def forward(self, x):
        
#         # print("A")
#         x = self.bn_input(x)
#         x = x.unsqueeze(1)
#         # print("B")
#         x1 = self.input_conv_1(x)
#         x7 = self.input_conv_7(x)
#         x1 = x1.view(x1.size(0), -1)
#         x7 = x7.view(x7.size(0), -1)
#         # print("C")
#         x1 = self.bn_conv1(self.relu(x1))
#         x7 = self.bn_conv7(self.relu(x7))

#         x_convs = torch.concat([x1, x7], dim=1) #x2, x3, x4, x5, x6,
#         x = torch.concat([x.squeeze(1), x_convs], dim=1)
#         hidden = self.fc_hidden(x)
#         hidden = self.relu(hidden)
#         # print("D")
#         # print(x.shape)
#         # print(x)
#         # mu = torch.tanh(self.fc_mu(hidden))+self.fc_mu(hidden)
#         # logvar = torch.tanh(self.fc_logvar(hidden))+self.fc_logvar(hidden)
#         # print("f")
#         # print(f"mu {mu}")
#         # print(f"logvar {logvar}")
#         return hidden
    
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                       # (max_len × d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (seq_len, batch, d_model)
        x = x + self.pe[:x.size(0)].unsqueeze(1)
        return self.dropout(x)


class TransformerExtractor(nn.Module):
    def __init__(self,
                 input_dim:   int,
                 hidden_dim:  int,
                 latent_dim:  int,
                 lime_only:   bool = False,
                 num_heads:   int  = 4,
                 num_layers:  int  = 3,
                 dropout:     float= 0.1):
        super().__init__()
        self.lime_only = lime_only

        # 1) normalize raw input features
        self.bn_input = nn.BatchNorm1d(input_dim)

        # 2) two small conv “tokenizers” → each (batch, 1, seq_len_i)
        self.conv1 = nn.Conv1d(1, 1, kernel_size=3,  stride=2)
        self.bn1   = nn.BatchNorm1d(1)
        self.conv7 = nn.Conv1d(1, 1, kernel_size=300, stride=50)
        self.bn7   = nn.BatchNorm1d(1)

        # compute how many tokens each produces
        self.seq1 = (input_dim - 3)//2 + 1
        self.seq7 = (input_dim - 300)//50 + 1
        self.seq  = self.seq1 + self.seq7

        # 3) project each token from 1 → latent_dim
        self.token_proj = nn.Linear(1, latent_dim)

        # 4) positional encoding + TransformerEncoder
        self.pos_enc = PositionalEncoding(latent_dim, max_len=self.seq, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

        # 5) pool back to a single vector and project to hidden_dim
        self.pool    = nn.AdaptiveAvgPool1d(1)
        self.post_fc = nn.Linear(latent_dim, hidden_dim)
        self.relu    = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        # x: (batch, input_dim)
        x = self.bn_input(x)            # → (batch, input_dim)
        x = x.unsqueeze(1)              # → (batch, 1, input_dim)

        # conv tokenizers
        x1 = F.relu(self.bn1(self.conv1(x)))   # → (batch,1,seq1)
        x7 = F.relu(self.bn7(self.conv7(x)))   # → (batch,1,seq7)

        # make (seq, batch, 1)
        tok = torch.cat([x1, x7], dim=2)       # → (batch,1,seq)
        tok = tok.permute(2,0,1)               # → (seq, batch, 1)

        # embed + attend
        emb = self.token_proj(tok)             # → (seq, batch, latent_dim)
        emb = self.pos_enc(emb)
        out = self.transformer(emb)            # → (seq, batch, latent_dim)

        # pool & project to hidden_dim
        out = out.permute(1,2,0)               # → (batch, latent_dim, seq)
        pooled = self.pool(out).squeeze(-1)    # → (batch, latent_dim)
        hidden = self.relu(self.post_fc(pooled))  # → (batch, hidden_dim)

        return hidden


class TransformerDecoder(nn.Module):
    def __init__(self, latent_dim, d_model, n_heads, n_layers, out_len):
        super().__init__()
        # 1) Convert latent vector z ∈ ℝ^{B×latent_dim} to a single "memory" token
        self.latent_proj = nn.Linear(latent_dim, d_model)

        # 2) Create learnable query embeddings – one per output position
        self.query = nn.Parameter(torch.randn(out_len, d_model))

        # 3) Standard Transformer‑decoder stack (causal self‑attn + cross‑attn)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, dim_feedforward=4*d_model,
                                           batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)

        # 4) Final 1×1 convolution (shared across positions)
        self.readout = nn.Linear(d_model, 1)
        self.tanh = nn.Tanh()
        self.scale = nn.Parameter(torch.ones(1)*4.5)

        mask = torch.triu(torch.ones(out_len, out_len, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask)   # moves with .to(device)

    def forward(self, z):
        """
        z: (B, latent_dim)           →  x̂: (B, out_len)
        """
        mem   = self.latent_proj(z).unsqueeze(1)      # (B, 1, d_model)
        query = self.query.unsqueeze(0).expand(z.size(0), -1, -1)  # (B, L, d_model)

        h = self.decoder(query, mem, tgt_mask=self.causal_mask)
        return self.tanh(self.readout(h).squeeze(-1))*self.scale

# Reparameterise to enable autodiff
def reparameterise(mu, logvar, eps_scale=1):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std) * eps_scale
    # eps = torch.ones_like(std)
    return mu + eps * std

class SemiSupervisedVAET(nn.Module):
    name = "DTSemiSupervisedVAE"
    def __init__(self, input_dim, hidden_dim, latent_dim, d_model, n_heads, n_layers, eps_scale=1, lime_only=False):
        super().__init__()
        self.eps_scale = eps_scale
        self.extractor = TransformerExtractor(input_dim, hidden_dim, latent_dim, lime_only=lime_only)
        self.classifier_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )
        self.fc_mu = nn.Linear(hidden_dim + 4, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim + 4, latent_dim)
        self.decoder = TransformerDecoder(latent_dim + 4, d_model, n_heads, n_layers, input_dim)

    def infer(self, x, y_true_onehot=None):
        hidden = self.extractor(x)
        logits_y = self.classifier_head(hidden)
        q_y = torch.softmax(logits_y, dim=-1)
        # Then if supervised, we use the true labels, otherwise use q_y
        y_encoded = y_true_onehot if y_true_onehot is not None else q_y
        hidden_and_y = torch.concat([hidden, y_encoded], dim=1)
        mu = self.fc_mu(hidden_and_y)
        logvar = self.fc_logvar(hidden_and_y)
        return logits_y, q_y, mu, logvar, hidden
    
    def forward(self, x, y=None):
        
        y_onehot = None
        if y is not None:
            y_onehot = torch.nn.functional.one_hot(y, num_classes=4).float()
        logits_y, q_y, mu, logvar, hidden = self.infer(x, y_onehot)
        reparam = reparameterise(mu, logvar, eps_scale=self.eps_scale)
        # If not given labelled data, we use the predicted labels
        y_decoded = y_onehot if y_onehot is not None else q_y
        decoder_input = torch.concat([reparam, y_decoded], dim=1)
        reconstructed_x = self.decoder(decoder_input)
        return reconstructed_x, logits_y, mu, logvar
    
    def predict(self, x):
        reconstructed_x, logits_y, mu, logvar = self.forward(x)
        return mu, logvar

# Incorporate the Kullback-Leibler loss to prevent dvergence of probability distributions
def kl_mse_loss(recon_x, x, mu, logvar, beta=1):
    mse = nn.functional.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    # print(torch.max(recon_x))
    # print(torch.max(x))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0) * beta
    return mse + kl, mse, kl

def elbo_supervised(x, x_rec, mu, logvar, y_logits, y_true, beta=1, label_smoothing=0.25):
    mse = nn.functional.mse_loss(x_rec, x, reduction='sum') / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    ce = nn.functional.cross_entropy(y_logits, y_true, label_smoothing=label_smoothing, reduction='sum') / x.size(0)
    return mse + kl*beta, mse, kl, ce

def elbo_unsupervised(x, model, n_classes=4, beta=1):
    logits, q_y, mu, logvar, hidden = model.infer(x)
    elbo_y = []
    for k in range(n_classes):
        y_k = F.one_hot(torch.full((x.size(0),), k, dtype=torch.long, device=x.device), n_classes).float()
        # recompute mu/logvar conditioned on y_k
        mu_k    = model.fc_mu(torch.cat([hidden, y_k], dim=1))
        logvar_k= model.fc_logvar(torch.cat([hidden, y_k], dim=1))
        z_k     = reparameterise(mu_k, logvar_k, eps_scale=model.eps_scale)
        # reconstruction term
        x_rec_k = model.decoder(torch.cat([z_k, y_k], dim=1))
        mse_k = -F.mse_loss(x_rec_k, x, reduction='none').sum(dim=1)
        # KL term
        kl_k    = -0.5 * torch.sum(1 + logvar_k - mu_k.pow(2) - logvar_k.exp(), dim=1) * beta
        elbo_y.append(mse_k - kl_k)
    elbo_tensor = torch.stack(elbo_y, dim=1)  # (B, K)
    # weighted sum and entropy
    expected = torch.sum(q_y * elbo_tensor, dim=1)
    entropy = -torch.sum(q_y * torch.log(q_y + 1e-8), dim=1)
    return torch.mean(expected + entropy)


