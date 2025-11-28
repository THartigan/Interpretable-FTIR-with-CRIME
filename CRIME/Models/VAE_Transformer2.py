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
class ConvEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, lime_only=False):
        self.lime_only = lime_only
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn_input = nn.BatchNorm1d(input_dim)
        num_abstract_dims = 1
        self.input_conv_1 = nn.Conv1d(1, num_abstract_dims, kernel_size=3, stride=2, padding=0)
        self.bn_conv1 = nn.BatchNorm1d(1201)
        # self.input_conv_2 = nn.Conv1d(1, num_abstract_dims, kernel_size=3, stride=1, padding=0)
        # self.bn_conv2 = nn.BatchNorm1d(input_dim-2)
        # self.input_conv_3 = nn.Conv1d(1, num_abstract_dims, kernel_size=4, stride=1, padding=0)
        # self.bn_conv3 = nn.BatchNorm1d(input_dim-3)
        # self.input_conv_4 = nn.Conv1d(1, num_abstract_dims, kernel_size=5, stride=1, padding=0)
        # self.bn_conv4 = nn.BatchNorm1d(input_dim-4)
        # self.input_conv_5 = nn.Conv1d(1, num_abstract_dims, kernel_size=6, stride=1, padding=0)
        # self.bn_conv5 = nn.BatchNorm1d(input_dim-5)
        # self.input_conv_6 = nn.Conv1d(1, num_abstract_dims, kernel_size=24, stride=1, padding=0)
        # self.bn_conv6 = nn.BatchNorm1d(input_dim-23)
        self.input_conv_7 = nn.Conv1d(1, num_abstract_dims, kernel_size=300, stride=50, padding=0)
        self.bn_conv7 = nn.BatchNorm1d(43)
        flattened_length = 3647 #input_dim + num_abstract_dims * ((input_dim - 2) + (input_dim - 299)) #+ (input_dim - 3) + (input_dim - 4) + (input_dim - 5) + (input_dim - 23) + (input_dim - 299))
        self.fc_hidden = nn.Linear(flattened_length, hidden_dim)


        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        # self.bn_fc = nn.BatchNorm1d(hidden_dim)

    def forward(self, x):
        
        x = self.bn_input(x)
        # print("a")
        # print(x.shape)
        x = x.unsqueeze(1)
        # print(x.shape)
        x1 = self.input_conv_1(x)
        # print("b")
        # x2 = self.input_conv_2(x)
        # x3 = self.input_conv_3(x)
        # x4 = self.input_conv_4(x)
        # x5 = self.input_conv_5(x)
        # x6 = self.input_conv_6(x)
        x7 = self.input_conv_7(x)
        # print("c")
        x1 = x1.view(x1.size(0), -1)
        # print("d")
        # x2 = x2.view(x2.size(0), -1)
        # x3 = x3.view(x3.size(0), -1)
        # x4 = x4.view(x4.size(0), -1)
        # x5 = x5.view(x5.size(0), -1)
        # x6 = x6.view(x6.size(0), -1)
        x7 = x7.view(x7.size(0), -1)
        # print("e")
        x1 = self.bn_conv1(self.relu(x1))
        # print("f")
        # x2 = self.bn_conv2(self.relu(x2))
        # x3 = self.bn_conv3(self.relu(x3))
        # x4 = self.bn_conv4(self.relu(x4))
        # x5 = self.bn_conv5(self.relu(x5))
        # x6 = self.bn_conv6(self.relu(x6))
        x7 = self.bn_conv7(self.relu(x7))
        # print("g")

        x_convs = torch.concat([x1, x7], dim=1) #x2, x3, x4, x5, x6,
        # print("h")
        
        # print(x_convs.shape)
        # print(x.shape)
        x = torch.concat([x.squeeze(1), x_convs], dim=1)
        hidden = self.fc_hidden(x)
        hidden = self.relu(hidden)
        # print(x.shape)
        # print(x)
        mu = torch.tanh(self.fc_mu(hidden))+self.fc_mu(hidden)
        logvar = torch.tanh(self.fc_logvar(hidden))+self.fc_logvar(hidden)
        # print("f")
        # print(f"mu {mu}")
        # print(f"logvar {logvar}")
        return mu, logvar
    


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
def reparameterize(mu, logvar, eps_scale=1):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std) * eps_scale
    # eps = torch.ones_like(std)
    return mu + eps * std

class VAE_Transformer2(nn.Module):
    name = "VAE_Transformer2"
    def __init__(self, input_dim, hidden_dim, latent_dim, d_model, n_heads, n_layers, eps_scale=1, lime_only=False):
        super().__init__()
        self.eps_scale = eps_scale
        self.encoder = ConvEncoder(input_dim, hidden_dim, latent_dim, lime_only=lime_only)
        self.decoder = TransformerDecoder(latent_dim, d_model, n_heads, n_layers, input_dim)
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        reparam = reparameterize(mu, logvar, eps_scale=self.eps_scale)
        reconstructed_x = self.decoder(reparam)
        return reconstructed_x, mu, logvar
    
    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        x = self.encoder(x)
        return x

# Incorporate the Kullback-Leibler loss to prevent dvergence of probability distributions
def kl_mse_loss(recon_x, x, mu, logvar, beta=1):
    mse = nn.functional.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    # print(torch.max(recon_x))
    # print(torch.max(x))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0) * beta
    return mse + kl, mse, kl