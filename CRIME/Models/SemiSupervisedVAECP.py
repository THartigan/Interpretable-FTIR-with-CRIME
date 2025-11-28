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

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F

# -- Convolutional feature extractor (yields a hidden representation) --
class ConvExtractor(nn.Module):
    def __init__(self, input_dim, hidden_dim, lime_only=False):
        super().__init__()
        self.lime_only = lime_only
        self.relu = nn.ReLU(inplace=True)
        # normalize raw input
        self.bn_input = nn.BatchNorm1d(input_dim)
        # conv tokenizers: output channels=1, so batchnorm on channel dim=1
        self.conv1 = nn.Conv1d(1, 1, kernel_size=3, stride=2)
        self.bn1   = nn.BatchNorm1d(1)
        self.conv7 = nn.Conv1d(1, 1, kernel_size=300, stride=50)
        self.bn7   = nn.BatchNorm1d(1)
        # compute sequence lengths
        seq1 = (input_dim - 3)//2 + 1
        seq7 = (input_dim - 300)//50 + 1
        # total flattened length: raw + conv outputs
        flat_len = input_dim + seq1 + seq7
        # project to hidden_dim
        self.fc_hidden = nn.Linear(flat_len, hidden_dim)

    def forward(self, x: torch.Tensor):
        # x: (batch, input_dim)
        x = self.bn_input(x)             # normalize features
        x = x.unsqueeze(1)               # → (batch,1,input_dim)
        # conv tokenizers
        x1 = self.relu(self.bn1(self.conv1(x)))  # → (batch,1,seq1)
        x7 = self.relu(self.bn7(self.conv7(x)))  # → (batch,1,seq7)
        # flatten
        x_raw   = x.squeeze(1)                   # → (batch,input_dim)
        x1_flat = x1.view(x1.size(0), -1)        # → (batch,seq1)
        x7_flat = x7.view(x7.size(0), -1)        # → (batch,seq7)
        feat    = torch.cat([x_raw, x1_flat, x7_flat], dim=1)  # → (batch,flat_len)
        # hidden representation
        hidden  = self.relu(self.fc_hidden(feat))
        return hidden

# -- Semi-Supervised Convolutional VAE --
class SemiSupervisedVAECP(nn.Module):
    name = "SemiSupervisedVAECP"
    def __init__(self,
                 input_dim:  int,
                 hidden_dim: int,
                 latent_dim: int,
                 eps_scale:  float = 1.0,
                 lime_only:  bool = False):
        super().__init__()
        self.eps_scale = eps_scale
        # 1) feature extractor
        self.extractor = ConvExtractor(input_dim, hidden_dim, lime_only=lime_only)
        # 2) classifier head: hidden → logits for 4 classes
        self.classifier_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4)
        )
        # 3) posterior parameters conditioned on (hidden + one-hot y)
        self.fc_mu     = nn.Linear(hidden_dim + 4, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim + 4, latent_dim)
        # 4) decoder: reconstruct x from (z + one-hot y)
        self.decoder = nn.Sequential(
            nn.BatchNorm1d(latent_dim + 4),
            nn.Linear(latent_dim + 4, input_dim)
        )
        # learned scale & shift + nonlinearity
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        self.tanh  = nn.Tanh()

    def infer(self, x, y_true_onehot=None):
        # extract features & predict class
        hidden   = self.extractor(x)
        logits_y = self.classifier_head(hidden)
        q_y      = torch.softmax(logits_y, dim=-1)
        # use supervised labels if provided
        y_enc    = y_true_onehot if y_true_onehot is not None else q_y
        # condition posterior on class
        hid_y    = torch.cat([hidden, y_enc], dim=1)
        mu       = self.fc_mu(hid_y)
        logvar   = self.fc_logvar(hid_y)
        return logits_y, q_y, mu, logvar, hidden

    def forward(self, x, y=None):
        # y: (batch,) integer labels
        y_onehot    = None
        if y is not None:
            y_onehot = F.one_hot(y, num_classes=4).float()
        logits_y, q_y, mu, logvar, hidden = self.infer(x, y_onehot)
        # reparameterisation trick
        std  = torch.exp(0.5 * logvar)
        eps  = torch.randn_like(std) * self.eps_scale
        z    = mu + eps * std
        # decoder input: z + class encoding
        y_dec = y_onehot if y_onehot is not None else q_y
        dec_in = torch.cat([z, y_dec], dim=1)
        rec    = self.tanh(self.decoder(dec_in)) * self.scale + self.shift
        return rec, logits_y, mu, logvar

    def predict(self, x):
        # return posterior parameters
        with torch.no_grad():
            logits_y, q_y, mu, logvar, _ = self.infer(x)
        return mu, logvar, q_y

# Reparameterise to enable autodiff
def reparameterise(mu, logvar, eps_scale=1):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std) * eps_scale
    # eps = torch.ones_like(std)
    return mu + eps * std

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


