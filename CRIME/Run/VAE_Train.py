
import os
import sys
# resolve paths relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# 1) add CRIME folder so Processing/Models can be found
crime_root = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.insert(0, crime_root)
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
# if you need absolute determinism even for some lower‑level ops:
# torch.use_deterministic_algorithms(True, warn_only=True)

class LinearEncoder(nn.Module):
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

        self.fc_mu = nn.Linear(flattened_length, latent_dim)
        self.fc_logvar = nn.Linear(flattened_length, latent_dim)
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
        # print(x.shape)
        # print(x)
        mu = torch.tanh(self.fc_mu(x))+self.fc_mu(x)
        logvar = torch.tanh(self.fc_logvar(x))+self.fc_logvar(x)
        # print("f")
        # print(f"mu {mu}")
        # print(f"logvar {logvar}")
        return mu, logvar
    


class LinearDecoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, latent_dim, lime_only=False):
        self.lime_only = lime_only
        super().__init__()
        self.bn_fc = nn.BatchNorm1d(latent_dim)
        self.fc = nn.Linear(latent_dim, output_dim)
        self.tanh = nn.Tanh()

        # self.sigmoid = nn.Sinh()
        # self.mult_param = nn.Parameter(torch.ones(1))

    def forward(self, x): 
        x = self.bn_fc(x)
        x = self.fc(x)
        output = self.tanh(x)
        return output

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

        mask = torch.triu(torch.ones(out_len, out_len, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask)   # moves with .to(device)

    def forward(self, z):
        """
        z: (B, latent_dim)           →  x̂: (B, out_len)
        """
        mem   = self.latent_proj(z).unsqueeze(1)      # (B, 1, d_model)
        query = self.query.unsqueeze(0).expand(z.size(0), -1, -1)  # (B, L, d_model)

        h = self.decoder(query, mem, tgt_mask=self.causal_mask)
        return self.tanh(self.readout(h).squeeze(-1))

# Reparameterise to enable autodiff
def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    # eps = torch.ones_like(std)
    return mu + eps * std

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, output_dim, lime_only=False):
        super().__init__()
        self.encoder = LinearEncoder(input_dim, hidden_dim, latent_dim, lime_only=lime_only)
        # self.decoder = LinearDecoder(output_dim, hidden_dim, latent_dim, lime_only=lime_only)
        self.decoder = TransformerDecoder(latent_dim, 8, 4, 2, output_dim)
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        reparam = reparameterize(mu, logvar)
        reconstructed_x = self.decoder(reparam)
        return reconstructed_x, mu, logvar
    
    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        x = self.encoder(x)
        return x

# Incorporate the Kullback-Leibler loss to prevent dvergence of probability distributions
def kl_mse_loss(recon_x, x, mu, logvar):
    mse = nn.functional.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    # print(torch.max(recon_x))
    # print(torch.max(x))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0) * beta
    return mse + kl, mse, kl

sweep_id = "wh844aab"
entity = "tjh200-university-of-cambridge"
project = "TROPHY"

api = wandb.Api()
sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
sweep_config = sweep.config

dataset_config = sweep_config['parameters']['dataset_config']['value']
num_training_folds = sweep_config['parameters']['number_of_training_folds']['value']
num_val_test_folds = sweep_config['parameters']['validation_test_folds']['value']
prop_to_use = sweep_config['parameters']['prop_to_use']['value']
trained_batch_size = sweep_config['parameters']['batch_size']['value']
model_class = sweep_config['parameters']['model_class']['values'][0]

use_lime_weights_only = False

threshold = 0.55
eval_on = "test"
num_to_use_per_class = 5000
assume_model_classifications = False
class_to_investigate = "normal"
normalisation_lime_weights = [0.2758581, 0.27, 0.02536933] # Just need to be consistent, so were found using a single dataset configuration
normalisation_nolime_weightings = 0.02536933
hidden_dim = 80
latent_dim = 2
if use_lime_weights_only:
    input_dim = 1*801
    output_dim = 1*801
else:
    input_dim = 3*801
    output_dim = 3*801
learning_rate = 0.005
num_epochs = 40
beta = 1

if class_to_investigate == "normal":
    class_to_investigate_index = 0
    classes_to_investigate = ["Normal"]
elif class_to_investigate == "adenoma":
    class_to_investigate_index = 1
    classes_to_investigate = ["Adenoma"]
elif class_to_investigate == "hyperplastic":
    class_to_investigate_index = 2
    classes_to_investigate = ["Hyperplastic"]
elif class_to_investigate == "cancer":
    class_to_investigate_index = 3
    classes_to_investigate = ["Cancer"]
elif class_to_investigate == "all":
    classes_to_investigate = ["Normal", "Adenoma", "Hyperplastic", "Cancer"]

    

run_identifier = f"CRIME_{sweep_id}_{eval_on}_{num_to_use_per_class}_{threshold}_{assume_model_classifications}"
save_dir = f"/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Results/{run_identifier}/"

lime_data = np.load(f"{save_dir}lime_data.npy")
category_indicator = np.load(f"{save_dir}/category_indicator.npy")
mean_spectra_list = np.load(f"{save_dir}/mean_spectra_list.npy")
print(np.shape(lime_data))  
print(lime_data[0])
plt.figure()
if use_lime_weights_only:
    plt.plot(lime_data[0,:, 3:])
else:
    plt.plot(lime_data[0,:, 1:])
plt.show()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


encoder = VAE(input_dim = input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, output_dim=output_dim).to(device)
optimizer = torch.optim.Adam(encoder.parameters(), lr=learning_rate)#, weight_decay=1E-5)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15,gamma=0.5)



# Create a DataLoader for the training data
# data = torch.load('/local/scratch/code/TROPHY/CRIME_Package/CRIME/example data and models/data.pt')
# data = torch.tensor(data, dtype=torch.float32)

# Count only params that require gradients
num_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
print(f"Trainable parameters: {num_params:,}")

if class_to_investigate == "all":
    lime_data = np.array(lime_data)
    mean_spectra_list = np.array(mean_spectra_list)
    category_indicator = np.array(category_indicator)
    
else:
    lime_data = np.array(lime_data)[category_indicator == class_to_investigate_index]
    mean_spectra_list = np.array(mean_spectra_list)[category_indicator == class_to_investigate_index]
    category_indicator = np.array(category_indicator)[category_indicator == class_to_investigate_index]
    
print(len(lime_data))
print(len(category_indicator))

lime_data_array = torch.tensor(lime_data).to(device)
if use_lime_weights_only:
    lime_weights = lime_data_array[:, :, 3:]
    lime_weights = lime_weights / torch.tensor(normalisation_nolime_weightings).to(device)
else:
    lime_weights = lime_data_array[:, :, 1:]
    lime_weights = lime_weights / torch.tensor(normalisation_lime_weights).to(device)

# print(f"lime weights: {lime_weights.shape}")
# wavelength_maxes = np.max(np.array(lime_weights.cpu()), axis=1)
# sample_wavelength_maxes = np.max(wavelength_maxes, axis=0)
# print(sample_wavelength_maxes)
# print((lime_weights / torch.tensor(normalisation_weights).to(device)).shape)
# lime_weights = lime_weights / torch.tensor(normalisation_weights).to(device)
train_dataset = TensorDataset(torch.tensor(lime_weights, dtype=torch.float32).to(device))
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Training loop
print(np.array(lime_data[0][0]))
best_loss = 1E9
print(num_epochs)
for epoch in range(num_epochs):
    epoch_loss = 0
    for data in train_loader:
        inputs = data[0]
        # print(inputs.shape)
        optimizer.zero_grad()
        inputs = inputs.reshape(inputs.shape[0], -1)
        reconstructed_x, mu, logvar = encoder.forward(inputs)
        loss = kl_mse_loss(reconstructed_x, inputs, mu, logvar)
        epoch_loss += loss[0].item()
        # print(loss[0])
        loss[0].backward()
        optimizer.step()
        scheduler.step()
    # if (epoch+1) % 2 == 0:
    if epoch_loss < best_loss:
        best_loss = loss[0]
        torch.save(encoder.state_dict(), "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Develop/trained.pt")
        print(f"Best encoder saved with loss {best_loss}")
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss[0].item():.4f}')
    if (epoch+1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss[0].item():.4f}')
        # print(np.shape(inputs[0]))
        # print(inputs[0])
        # plt.figure()
        # plt.plot(inputs[0].cpu().detach().numpy(), label='Input')
        # plt.plot(reconstructed_x[0].cpu().detach().numpy(), label='Reconstructed')
        # # plt.xlim(1000, 1500)
        # plt.legend()
        # plt.show()

print(f"Best loss: {best_loss}")

# lime_data_array  = lime_data_array.reshape(lime_data_array.shape[0], -1)
# Execute CRIME analysis
# results = run_CRIME(lime_data=lime_data_array, encoder=encoder, cat_names=['Normal', 'Adenoma', 'Hyperplastic', 'Cancer'], context_names=list('ABCD'), mean_spectra_list = mean_spectra_list, category_indicator = category_indicator, plot_clusters=False)

