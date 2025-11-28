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
    def __init__(self, input_dim, latent_dim, lime_only=False):
        self.lime_only = lime_only
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.bn_input = nn.BatchNorm1d(input_dim)
        num_abstract_dims = 1
        self.input_conv_1 = nn.Conv1d(1, num_abstract_dims, kernel_size=3, stride=2, padding=0)
        self.bn_conv1 = nn.BatchNorm1d(1201)
        self.input_conv_7 = nn.Conv1d(1, num_abstract_dims, kernel_size=300, stride=50, padding=0)
        self.bn_conv7 = nn.BatchNorm1d(43)
        flattened_length = 3647 

        self.fc_mu = nn.Linear(flattened_length, latent_dim)
        self.fc_logvar = nn.Linear(flattened_length, latent_dim)

    def forward(self, x):
        
        x = self.bn_input(x)
        x = x.unsqueeze(1)
        x1 = self.input_conv_1(x)
        x7 = self.input_conv_7(x)
        x1 = x1.view(x1.size(0), -1)
        x7 = x7.view(x7.size(0), -1)
        x1 = self.bn_conv1(self.relu(x1))
        x7 = self.bn_conv7(self.relu(x7))

        x_convs = torch.concat([x1, x7], dim=1) #x2, x3, x4, x5, x6,
        x = torch.concat([x.squeeze(1), x_convs], dim=1)
        mu = torch.tanh(self.fc_mu(x))+self.fc_mu(x)
        logvar = torch.tanh(self.fc_logvar(x))+self.fc_logvar(x)
        return mu, logvar
    
class LinearDecoder(nn.Module):
    def __init__(self, output_dim, latent_dim, lime_only=False):
        self.lime_only = lime_only
        super().__init__()
        self.bn_fc = nn.BatchNorm1d(latent_dim)
        self.fc = nn.Linear(latent_dim, output_dim)
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        self.tanh = nn.Tanh()

    def forward(self, x): 
        x = self.bn_fc(x)
        x = self.fc(x)
        output = self.tanh(x) * self.scale + self.shift
        return output

# Reparameterise to enable autodiff
def reparameterize(mu, logvar, eps_scale=1):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std) * eps_scale
    # eps = torch.ones_like(std)
    return mu + eps * std

class VAE_Conv(nn.Module):
    def __init__(self, input_dim, latent_dim, eps_scale=1, lime_only=False):
        super().__init__()
        self.eps_scale = eps_scale
        self.encoder = ConvEncoder(input_dim, latent_dim, lime_only=lime_only)
        self.decoder = LinearDecoder(input_dim, latent_dim, lime_only=lime_only)
    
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
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0) * beta
    return mse + kl, mse, kl