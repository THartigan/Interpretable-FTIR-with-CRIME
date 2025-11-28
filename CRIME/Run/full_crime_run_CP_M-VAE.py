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
from itertools import cycle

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
# from Models.SemiSupervisedVAE import SemiSupervisedVAE
from Models.SemiSupervisedVAE import elbo_supervised
from Models.SemiSupervisedVAE import elbo_unsupervised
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

from Models.VAE_Transformer import VAE_Transformer
from Models.VAE_Transformer2 import VAE_Transformer2
from Models.VAE_Transformer import kl_mse_loss
from Models.VAE_Conv import VAE_Conv
from Models.SemiSupervisedVAET import SemiSupervisedVAET
from Models.SemiSupervisedVAECP import SemiSupervisedVAECP

import argparse

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--sweep_id", type=str, required=True, help="The sweep ID on which to run CRIME analysis")
parser.add_argument("--sw_ratio", type=float, required=True, help="Ratio of spectra intensity to LIME weight standard deviation")
parser.add_argument("--beta", type=float, required=True, help="The sweep ID on which to run CRIME analysis")
parser.add_argument("--supervision_level", type=float, required=True, help="The sweep ID on which to run CRIME analysis")
parser.add_argument("--alpha", type=float, required=True, help="The sweep ID on which to run CRIME analysis")
parser.add_argument("--eps_scale", type=float, required=True, help="The sweep ID on which to run CRIME analysis")
parser.add_argument("--label_smoothing", type=float, default=0.25, help="Label smoothing factor for the classifier head")
parser.add_argument("--overwrite", type=str, default="false", help="Whether to overwrite the existing model or not")
parser.add_argument("--debug", type=str, default="")
run_args = parser.parse_args()
sweep_id = run_args.sweep_id
sw_ratio = run_args.sw_ratio
beta = run_args.beta
supervision_level = run_args.supervision_level
alpha = run_args.alpha
eps_scale = run_args.eps_scale
label_smoothing = run_args.label_smoothing
overwrite = run_args.overwrite.lower() == 'true' if run_args.overwrite else False
debug_str = run_args.debug
# Parameter Definitions
#sweep_id = "9dz88srq"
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
threshold_quantity = "val_overall_accuracy"
num_classes = 4
eval_on = "val"
num_to_use_per_class = 1000#5000
assume_model_classifications = False
use_positive_data = False
class_to_investigate = "all"
normalisation_lime_weights = [0.2758581, 0.27, 0.02536933] # Just need to be consistent, so were found using a single dataset configuration
normalisation_nolime_weightings = 0.02536933
std_normalisation_lime_weights = [1,1,0.0030]
std_weights_to_spectra_scaling = sw_ratio

# VAE Parameters
if use_lime_weights_only:
    input_dim = 1*801
    output_dim = 1*801
else:
    input_dim = 3*801
    output_dim = 3*801

learning_rate = 0.0005
num_epochs = 5
# beta = 1
latent_dim = 4
hidden_dim = 64
d_model = 64
n_heads = 4
n_layers = 3
# eps_scale = 1
step_size = 15
gamma = 0.5
scale_factor = 10000
use_classifier_head = True

# M-VAE Parameters
# supervision_level = 0.5
# alpha = 1

train_batch_size = 64
normalise_VAE_data = True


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
    class_to_investigate_index = [0,1,2,3]
    classes_to_investigate = ["Normal", "Adenoma", "Hyperplastic", "Cancer"]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = SemiSupervisedVAECP(input_dim, hidden_dim, latent_dim, eps_scale=eps_scale, lime_only=use_lime_weights_only).to(device)

run_identifier = f"CRIME_{sweep_id}_{eval_on}_{num_to_use_per_class}_{threshold}_{assume_model_classifications}_{debug_str}"
save_dir = f"/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Results/{run_identifier}/FINAL_LS_{encoder.name}_{std_weights_to_spectra_scaling}_{beta}_{alpha}_{supervision_level}_{eps_scale}_ls{label_smoothing}_ld{latent_dim}_ne{num_epochs}"
raw_dir = f"/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Results/{run_identifier}"
plots_dir = f"{save_dir}/plots"


os.makedirs(f"{save_dir}", exist_ok=True)
os.makedirs(f"{plots_dir}", exist_ok=True)

lime_data = np.load(f"{raw_dir}/lime_data.npy")
category_indicator = np.load(f"{raw_dir}/category_indicator.npy")
mean_spectra_list = np.load(f"{raw_dir}/mean_spectra_list.npy")
print(np.shape(lime_data))  
print(lime_data[0])
plt.figure()
if use_lime_weights_only:
    plt.plot(lime_data[0,:, 3:])
else:
    plt.plot(lime_data[0,:, 1:])
plt.show()




num_params = sum(p.numel() for p in encoder.extractor.parameters() if p.requires_grad)
print(f"Trainable Encoder parameters: {num_params:,}")
num_params = sum(p.numel() for p in encoder.decoder.parameters() if p.requires_grad)
print(f"Trainable Decoder parameters: {num_params:,}")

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


train_fold_number, val_fold_number = get_fold_numbers(dataset_config, num_val_test_folds)

trainer = Trainer()
reloaded_train_data, _, reloaded_val_data, _, reloaded_test_data, reloaded_test_classes, [_, _, _], [_, _, _]  = trainer.load_data(1, trained_batch_size, num_training_folds, num_val_test_folds, train_fold_number, val_fold_number, return_loaders=False, return_coords=True, randomise=False, use_positive_data=use_positive_data)

lime_data_array = torch.tensor(lime_data).to(device)
if use_lime_weights_only:
    lime_weights = lime_data_array[:, :, 3:]
    lime_weights = lime_weights / torch.tensor(normalisation_nolime_weightings).to(device)
else:
    if normalise_VAE_data:
        lime_weights = lime_data_array[:, :, 1:]
        # lime_spectra = lime_data_array[:, : , 1:3]
        mean_weights = torch.mean(lime_weights, dim=(0,1))
        mean_weights[0:2] = 0
        std_weights = torch.std(lime_weights, dim=(0,1))
        unity_scaling = torch.max(lime_weights[:, :, 0:2])* std_weights_to_spectra_scaling
        std_weights[0:2] = unity_scaling
        # mean_weights_overall = torch.mean(mean_weights, dim=0)
        # std_weights_overall = torch.mean(std_weights, dim=0)
        print("mean weights", mean_weights)
        print("std weights", std_weights)
        # mean_weights_overall = mean_weights_overall[None, :, None]
        # std_weights_overall = std_weights_overall.reshape(1, std_weights_overall.shape[0], 1)
        lime_weights = (lime_weights - mean_weights[None, None, :]) / std_weights[None, None, :]
        print(mean_weights.shape)
        plt.plot(lime_weights[0, :, 0].cpu().numpy())
        plt.plot(lime_weights[0, :, 1].cpu().numpy())
        plt.plot(lime_weights[0, :, 2].cpu().numpy())
        plt.show()
        # lime_weights = lime_weights / torch.tensor(std_normalisation_lime_weights).to(device)
    else:
        lime_weights = lime_data_array[:, :, 1:]
        lime_weights = lime_weights / torch.tensor(normalisation_lime_weights).to(device)



if use_classifier_head:
    supervision_mask = np.array(np.random.random(len(lime_weights))<supervision_level) #random.sample(range(len(lime_weights)), k=int(len(lime_weights)*supervision_level))
    supervision_lime_weights = lime_weights[supervision_mask]
    supervision_category_indicators = category_indicator[supervision_mask]
    unsupervised_lime_weights = lime_weights[supervision_mask == False]
    supervised_dataset = TensorDataset(torch.tensor(supervision_lime_weights, dtype=torch.float32).to(device), torch.tensor(supervision_category_indicators, dtype=torch.long).to(device))
    unsupervised_dataset = TensorDataset(torch.tensor(unsupervised_lime_weights, dtype=torch.float32).to(device))
    if supervision_level > 0:
        supervised_train_loader = DataLoader(supervised_dataset, batch_size=train_batch_size, shuffle=True)
    unsupervised_train_loader = DataLoader(unsupervised_dataset, batch_size=train_batch_size, shuffle=True)
    
    optimiser = torch.optim.Adam(encoder.parameters(), lr=learning_rate)#, weight_decay=1E-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=step_size, gamma=gamma)
else:
    train_dataset = TensorDataset(torch.tensor(lime_weights, dtype=torch.float32).to(device))
    optimiser = torch.optim.Adam(encoder.parameters(), lr=learning_rate)#, weight_decay=1E-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=step_size,gamma=gamma)
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
config = {
    "sweep_id": sweep_id,
    "entity": entity,
    "project": project,
    "dataset_config": dataset_config,
    "num_training_folds": num_training_folds,
    "num_val_test_folds": num_val_test_folds,
    "prop_to_use": prop_to_use,
    "trained_batch_size": trained_batch_size,
    "model_class": model_class,
    "use_lime_weights_only": use_lime_weights_only,
    "threshold": threshold,
    "threshold_quantity": threshold_quantity,
    "num_classes": num_classes,
    "eval_on": eval_on,
    "num_to_use_per_class": num_to_use_per_class,
    "assume_model_classifications": assume_model_classifications,
    "use_positive_data": use_positive_data,
    "class_to_investigate": class_to_investigate,
    "normalisation_lime_weights": normalisation_lime_weights,
    "normalisation_nolime_weightings": normalisation_nolime_weightings,
    "input_dim": input_dim,
    "output_dim": output_dim,
    "learning_rate": learning_rate,
    "num_epochs": num_epochs,
    "beta": beta,
    "latent_dim": latent_dim,
    "hidden_dim": hidden_dim,
    "d_model": d_model,
    "n_heads": n_heads,
    "n_layers": n_layers,
    "eps_scale": eps_scale,
    "step_size": step_size,
    "gamma": gamma,
    "scale_factor": scale_factor,
    "use_classifier_head": use_classifier_head,
    "run_identifier": run_identifier,
    "save_dir": save_dir,
    "VAE_Model": encoder.name,
    "train_batch_size": train_batch_size,
    "normalise_VAE_data": normalise_VAE_data,}

wandb.init(project=f"{project}_VAE", entity=entity, config=config)

# wandb.log({"input": wandb.Image(inputs[0].cpu().detach().numpy()), "reconstructed": wandb.Image(reconstructed_x[0].cpu().detach().numpy())})
# wandb.init(project=f"{project}_VAE", entity=entity, config=config)

print("Training")
# betas = np.linspace(0,1,num_epochs) * beta
# Training loop
print(np.array(lime_data[0][0]))
best_loss = 1E9
print(num_epochs)
best_epoch = 0
has_labels = supervision_level > 0

if overwrite == True or not os.path.exists(f"{save_dir}/Trained_M-VAE_Transformer.pt"):

    for epoch in range(num_epochs):
        unsupervised_cycle = cycle(unsupervised_train_loader)
        encoder.train()
        if has_labels:
            epoch_loss = 0
            epoch_supervised_loss = 0
            epoch_unsupervised_loss = 0
            # for data in train_loader:
            #     inputs = data[0]
            #     optimiser.zero_grad()
            #     inputs = inputs.reshape(inputs.shape[0], -1)
            #     reconstructed_x, mu, logvar = encoder.forward(inputs)
            #     loss = kl_mse_loss(reconstructed_x, inputs, mu, logvar, beta=beta)
            #     epoch_loss += loss[0].item()
            #     epoch_mse_loss += loss[1].item()
            #     epoch_kl_loss += loss[2].item()
            #     loss[0].backward()
            #     optimiser.step()
            # scheduler.step()
            total_supervised_loss, total_unsupervised_loss, total_ce_loss = 0, 0, 0
            for x_lab, y_lab in supervised_train_loader:
                (x_unlab, ) = next(unsupervised_cycle)
                optimiser.zero_grad()
                # Supervised part
                # print(len(x_lab), len(y_lab), len(x_unlab))
                # print(x_lab[0].shape, y_lab[0].shape, x_unlab[0].shape)
                x_lab = x_lab.reshape(x_lab.shape[0], -1)
                # x_unlab = x_unlab[0].reshape(x_unlab[0].shape[0], -1)
                x_unlab = x_unlab.reshape(x_unlab.shape[0], -1)
                # print("shapes" , x_lab.shape, y_lab.shape, x_unlab.shape)
                x_rec, logits_y, mu, logvar = encoder.forward(x_lab, y_lab)
                supervised_loss, mse_loss, kl_loss, ce_loss = elbo_supervised(x_lab, x_rec, mu, logvar, logits_y, y_lab, beta=beta, label_smoothing=label_smoothing)
                # Unsupervised part
                unsupervised_loss = -elbo_unsupervised(x_unlab, encoder, beta=beta)
                # Combine losses
                loss = supervised_loss + unsupervised_loss + alpha * ce_loss
                loss.backward()
                optimiser.step()
                total_supervised_loss += supervised_loss.item()
                total_unsupervised_loss += unsupervised_loss.item()
                total_ce_loss += ce_loss.item()
                
            epoch_loss = total_unsupervised_loss + total_supervised_loss + alpha * total_ce_loss
        else:
            epoch_loss = 0
            total_supervised_loss, total_unsupervised_loss, total_ce_loss = 0, 0, 0
            for (x_unlab,) in unsupervised_train_loader:
                x_unlab = x_unlab.reshape(x_unlab.size(0), -1)
                optimiser.zero_grad()
                loss = -elbo_unsupervised(x_unlab, encoder, beta=beta)
                loss.backward() 
                optimiser.step()
                epoch_loss += loss.item()
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(encoder.state_dict(), f"{save_dir}/Trained_M-VAE_Transformer.pt")
            print(f"Best encoder saved with loss {best_loss}")
            best_epoch = epoch
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Supervised Loss: {total_supervised_loss:.4f}, Unsupervised Loss: {total_unsupervised_loss:.4f}, CE Loss: {alpha * total_ce_loss:.4f}')
        scheduler.step()
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        
        ax.set_title(f"Epoch {epoch}")
        ax.plot(x_unlab[0].cpu().detach().numpy(), label='Input')
        ax.plot(x_unlab[0].cpu().detach().numpy(), label='Reconstructed', alpha=0.8)
        ax.set_xlabel("Feature Number")
        ax.set_ylabel("Intensity")
        # plt.xlim(1000, 1500)
        ax.legend()
        
        
        fig.savefig(f"{plots_dir}/VAE_Train_Epoch_{epoch}.png", dpi=400)
        fig.show()
        plt.show()
        # wandb.log({"epoch": epoch, "loss": epoch_loss, "mse_loss": epoch_mse_loss, "kl_loss": epoch_kl_loss, "lr": optimiser.param_groups[0]['lr'], "Training matches": fig})


    best_model_artifact = wandb.Artifact("best_model", type="model")
    best_model_artifact.add_file(f"{save_dir}/Trained_M-VAE_Transformer.pt")
    wandb.log_artifact(best_model_artifact)
    best_model_match_plot_artifact = wandb.Artifact("best_model_match_plot", type="plot")
    best_model_match_plot_artifact.add_file(f"{plots_dir}/VAE_Train_Epoch_{best_epoch}.png")
    wandb.log_artifact(best_model_match_plot_artifact)
    print(f"Best loss: {best_loss}")
    

# mean_spectra_list = np.load(f"{save_dir}/mean_spectra_list.npy")
# mean_spectra_list = np.array(mean_spectra_list)

context_names = np.arange(0, 100).astype(str)
best_model = torch.load(f"{save_dir}/Trained_M-VAE_Transformer.pt")
encoder.load_state_dict(best_model)
# print(np.shape(lime_data_array))
category_indicator = torch.tensor(category_indicator, dtype=torch.long).to(device)

# crime_plots_show_predictions = True
# selected_models = get_models_from_sweep(sweep_id, threshold_quantity, threshold)
# combination_model = CombinationModel(model_class, selected_models, num_classes, combination_mode="vote_probs")
# if crime_plots_show_predictions:
#     # spectra are in mean_spectra_list, must load model and run data through
    
#     display_classes = []

#     for initial_classification in range(len(mean_spectra_list)):
#         display_classes.append(torch.tensor(np.argmax(combination_model.predict(mean_spectra_list[initial_classification]), axis=1)))
# else:
#     display_classes = category_indicator

print(category_indicator.shape)
print(category_indicator)
print(lime_data_array.shape)
print(lime_data_array)
print(lime_data_array.dtype)
print(category_indicator.dtype)
lime_data_array_cpu = (
    lime_data_array
      .detach()
      .cpu()
      .numpy()
      .astype(np.float32)      # ← make it float32
)
print("Lime success")
category_indicator_cpu = (
    category_indicator
      .detach()
      .cpu()
      .numpy()
      .astype(np.int64)        # ← long indices for your classifier head
)
print("Running CRIME")
encoder_cpu = encoder.cpu()
encoder_cpu.eval()
with torch.no_grad():
    results = run_CRIME(lime_data=lime_data_array_cpu, encoder=encoder_cpu, cat_names=classes_to_investigate, context_names=context_names, mean_spectra_list = mean_spectra_list/scale_factor, category_indicator = category_indicator_cpu, plot_clusters=False, lime_weights_only=use_lime_weights_only)
separated_arrays, separated_spectra, spectra_means, crime_labels, figs, second_figs, top_cluster_indices_global, crime_figs = results
print(len(figs))
print(len(second_figs))

# Save figures
wandb.summary.update({"umap_figs": crime_figs})
crime_figs.savefig(f"{plots_dir}/umap.png", dpi=400)
umap_fig_artifact = wandb.Artifact("umap_figs", type="plot")
umap_fig_artifact.add_file(f"{plots_dir}/umap.png")
wandb.log_artifact(umap_fig_artifact)

for i in range(len(figs)):
    fig = figs[i]
    fig.savefig(f"{plots_dir}/crime_context_{context_names[i]}.png", dpi=400)
    crime_context_fig_artifact = wandb.Artifact(f"crime_figs_{context_names[i]}", type="plot")
    crime_context_fig_artifact.add_file(f"{plots_dir}/crime_context_{context_names[i]}.png")
    wandb.log_artifact(crime_context_fig_artifact)
    plt.close(fig)

for i in range(len(second_figs)):
    fig = second_figs[i]
    fig.savefig(f"{plots_dir}/second_{i}.png", dpi=400)
    crime_context_second_fig_artifact = wandb.Artifact(f"crime_context_second_figs_{i}", type="plot")
    crime_context_second_fig_artifact.add_file(f"{plots_dir}/second_{i}.png")
    wandb.log_artifact(crime_context_second_fig_artifact)
    plt.close(fig)

# Find the classifications of each pixel according ot the model itself
used_indices = np.load(f"{raw_dir}/indices_used.npy", allow_pickle=True).item()
# print(used_insides)

print(used_indices)
# tanslate eval forms to the keys for the used_indices dictionary
if eval_on == "train":
    eval_on_string = "Train"
elif eval_on == "val":
    eval_on_string = "Val"
elif eval_on == "test":
    eval_on_string = "Test"

print(used_indices[eval_on_string][0])
print(class_to_investigate_index)

train_fold_number, val_fold_number = get_fold_numbers(dataset_config, num_val_test_folds)
# use_positive_data = True
trainer = Trainer()
reloaded_train_data, _, reloaded_val_data, _, reloaded_test_data, reloaded_test_classes, [_, _, _], [_, _, _]  = trainer.load_data(1, trained_batch_size, num_training_folds, num_val_test_folds, train_fold_number, val_fold_number, return_loaders=False, return_coords=True, randomise=False, use_positive_data=use_positive_data)

if eval_on == "train":
    reloaded_data = reloaded_train_data
elif eval_on == "val":
    reloaded_data = reloaded_val_data
elif eval_on == "test":
    reloaded_data = reloaded_test_data

reloaded_class_data = []
for class_indices in used_indices[eval_on_string]:
    reloaded_class_data.append(reloaded_data[class_indices])
# End up with a list containing lists of data within the respective (e.g. "test") set which correspond to each classification

selected_models = get_models_from_sweep(sweep_id, threshold_quantity, threshold)
combination_model = CombinationModel(model_class, selected_models, num_classes, combination_mode="vote_probs")
calculated_classes = []

for initial_classification in range(len(reloaded_class_data)):
    calculated_classes.append(torch.tensor(np.argmax(combination_model.predict(reloaded_class_data[initial_classification]), axis=1)))
    
print(calculated_classes)


print(calculated_classes[3][:100])
print(len(calculated_classes[3]))
calculated_category_indicator = np.array(calculated_classes).flatten()
print(calculated_category_indicator)

import numpy as np
import matplotlib.pyplot as plt

category_indicator = category_indicator.detach().cpu().numpy()
cat_names = classes_to_investigate
separated_category_indices = [np.where(category_indicator == i) for i in range(4)]
separated_calculated_category_indcies = [np.where(calculated_category_indicator == i) for i in range(4)]
label_fontsize = 20
axes_fontsize = 17
title_fontzise = 25

for true_index in range(max(category_indicator)+1):
    print(f"True class: {cat_names[true_index]}")
    corresponding_true_crime_labels = crime_labels[separated_category_indices[true_index]]
    # pretty_hist(corresponding_true_crime_labels, bins=len(separated_arrays), title=f"True class: {cat_names[true_index]}", xlabels=np.arange(len(separated_arrays)))
    corresponding_predicted_crime_labels = crime_labels[separated_calculated_category_indcies[true_index]]
    # pretty_hist(corresponding_predicted_crime_labels, bins=len(separated_arrays), title=f"Predicted class: {cat_names[true_index]}", xlabels=np.arange(len(separated_arrays)))
    x_labels = cat_names[true_index]

    num_contexts = len(separated_arrays)
    bins = np.arange(num_contexts+1) 

    fig, ax = plt.subplots(figsize=(10,8))
    ax.hist(corresponding_true_crime_labels, bins=bins, alpha=0.6, label='Labelled', rwidth=0.8)
    ax.hist(corresponding_predicted_crime_labels, bins=bins, alpha=0.6, label='SCNN Predicted', rwidth=0.8)
    ax.set_title(f"{x_labels}", pad=10, fontsize=title_fontzise)
    ax.set_ylabel("Frequency", fontsize=label_fontsize)
    ax.set_xlabel('Context index', fontsize=label_fontsize)
    centres = 0.5 * (np.arange(len(separated_arrays)) + np.arange(1, len(separated_arrays)+1))
    centres = 0.5 * (np.arange(len(separated_arrays)) + np.arange(1, len(separated_arrays)+1))
    # Show only every 9th tick
    tick_indices = np.arange(len(separated_arrays))[::9]
    tick_positions = centres[::9]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_indices, rotation=0, ha="center", fontsize=axes_fontsize)
    ax.set_yticklabels(ax.get_yticks(), fontsize=axes_fontsize)
#     ax.set_xticks(centres)
#     ax.set_xticklabels(np.arange(len(separated_arrays)), rotation=0, ha="center")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
#     ax.legend(fontsize=label_fontsize)
    fig.tight_layout()
    fig.savefig(f"{plots_dir}/crime_perf_by_context_{x_labels}.png", dpi=400)
    crime_context_fig_artifact = wandb.Artifact(f"crime_perf_by_context_{x_labels}", type="plot")
    crime_context_fig_artifact.add_file(f"{plots_dir}/crime_perf_by_context_{x_labels}.png")
    wandb.log_artifact(crime_context_fig_artifact)
    fig.show()
    plt.show()


cancer_dominated_contexts = []
dominant_class_by_context = []
for context_index in range(len(separated_arrays)):
    print(f"Context: {context_index}")
    context_indices = np.where(crime_labels == context_index)
    context_true_labels = category_indicator[context_indices]
    context_predicted_labels = calculated_category_indicator[context_indices]
    # print(np.histogram(context_true_labels, bins=len(cat_names)))
    # pretty_hist(context_true_labels, bins=len(cat_names), title=f"Context: {context_index}", xlabels=cat_names)
    # pretty_hist(context_predicted_labels, bins=len(cat_names), title=f"Context: {context_index}", xlabels=cat_names)

    bins = np.arange(len(cat_names)+1) - 0.5
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(context_true_labels,
            bins=bins,
            alpha=0.6,
            label="Labelled",
            rwidth=0.8)
    ax.hist(context_predicted_labels,
            bins=bins,       
            alpha=0.6,
            label="SCNN Predicted",
            rwidth=0.8)

    # now ticks at integers
    ax.set_xticks(np.arange(len(cat_names)))
    ax.set_xticklabels(cat_names, rotation=0, ha="center")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Context: {context_names[context_index]}", pad=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{plots_dir}/crime_perf_by_class_context_{context_names[context_index]}.png", dpi=400)
    crime_context_fig_artifact = wandb.Artifact(f"crime_perf_by_class_context_{context_names[context_index]}", type="plot")
    crime_context_fig_artifact.add_file(f"{plots_dir}/crime_perf_by_class_context_{context_names[context_index]}.png")
    wandb.log_artifact(crime_context_fig_artifact)
    plt.show()

    numerical_hist = np.histogram(context_predicted_labels, bins=bins)[0]
    if np.argmax(numerical_hist) == 3:
        cancer_dominated_contexts.append(context_index)
    dominant_class_by_context.append(np.argmax(numerical_hist))
print(f"Cancer dominated contexts: {cancer_dominated_contexts}")
    

# similarity_match(lime_data_array, encoder, ['Normal', 'Adenoma', 'Hyperplastic', 'Cancer'], separated_arrays, [0,1,2,3], spectra_means)


# We can then calculate the cosine similarity between the mean lime spectra and each test spectra
context_to_plot = 2

def cos_similarity(a,b):
    cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return cos_sim

test_using_normalised_means = False
use_crime_similarity = True
use_context_norm_lime_similarity = False

if test_using_normalised_means:
    crime_average_spectra = spectra_means
    # print(reloaded_train_data[0].)
    train_set_mean = np.mean(reloaded_val_data.cpu().numpy(), axis=0)
    train_set_std = np.std(reloaded_val_data.cpu().numpy(), axis=0)



    test_set_normalised = (reloaded_test_data.cpu().numpy() - train_set_mean) / train_set_std
    mean_test_spectrum = np.mean(test_set_normalised, axis=0)
    mean_test_std = np.std(test_set_normalised, axis=0)
    print( mean_test_std.shape)
    plt.plot(mean_test_std)
    plt.show()

    print(test_set_normalised.shape)
    # plt.plot(np.mean(test_set_normalised, axis=0))
    # plt.title("Test Set Normalised Mean")
    # plt.xlabel("Wavenumber")
    # plt.ylabel("Intensity")
    # plt.show()
    wavenumbers = np.squeeze(np.load('/local/scratch/Data/TROPHY/numpy/wavenumbers.npy'))
    print(wavenumbers.shape)
    plt.figure(figsize=(10, 6))             # larger figure
    plt.plot(wavenumbers, mean_test_spectrum,    # plot mean
            linewidth=2)                   # thicker line
    plt.fill_between(wavenumbers,           # shaded ±1 σ band
                    mean_test_spectrum - mean_test_std,
                    mean_test_spectrum + mean_test_std,
                    alpha=0.2)

    plt.title("Mean Test Set Normalised Spectrum", fontsize=16)
    plt.xlabel("Wavenumber" if 'wavenumbers' not in globals() else "Wavenumber (cm⁻¹)", fontsize=14)
    plt.ylabel("Normalised Intensity (a.u.)", fontsize=14)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.xlim(wavenumbers[0], wavenumbers[-1])  # set x-limits
    # If plotting IR-style spectra, it's conventional to reverse the x-axis:
    # plt.gca().invert_xaxis()

    plt.tight_layout()   # clean margins
    plt.show()

    # print((spectra_means))
    spectra_means_array = []
    lime_weights_mean_array = []
    # print(separated_arrays[25])
    for key in spectra_means.keys():
        spectra_means_array.append((spectra_means[key]-train_set_mean)/train_set_std)
        lime_weights_mean_array_temp = torch.mean(separated_arrays[key][:,:,3],axis=0)
        lime_weights_mean_array_normalised = lime_weights_mean_array_temp / torch.norm(lime_weights_mean_array_temp)
        lime_weights_mean_array.append(lime_weights_mean_array_normalised.numpy())
    plt.plot(spectra_means_array[context_to_plot])
    plt.title(f"Mean spectrum for context {context_names[context_to_plot]}")
    plt.show()
    spectra_means_tensor = torch.tensor(spectra_means_array, dtype=torch.float32).to(device)
    # print(lime_weights_mean_array[7])
    lime_weights_mean_tensor = torch.tensor(lime_weights_mean_array, dtype=torch.float32).to(device)
    # print(lime_weights_mean_tensor[7])



    test_set_normalised_tensor = torch.tensor(test_set_normalised, dtype=torch.float32).to(device)
    # print(spectra_means_tensor.shape)
    # print(lime_weights_mean_tensor.shape)
    weighted_spectra_means_tensor = spectra_means_tensor * lime_weights_mean_tensor

    plt.plot(weighted_spectra_means_tensor[context_to_plot].cpu().numpy())
    plt.title(f"Weighted Spectra Mean for context {context_names[context_to_plot]}")
    plt.show()

    plt.plot(torch.mean(separated_arrays[context_to_plot][:,:,3],axis=0))
    plt.show()

    plt.plot(test_set_normalised_tensor[169291].cpu().numpy())
    plt.title("Test Set Normalised Spectrum")
    plt.show()
    dot_products = torch.matmul(weighted_spectra_means_tensor, test_set_normalised_tensor.T)
    spectra_mean_norms = torch.norm(weighted_spectra_means_tensor, dim=1)
    reloaded_test_data_norms = torch.norm(test_set_normalised_tensor, dim=1)
    denominators = torch.outer(spectra_mean_norms, reloaded_test_data_norms)
    cosine_similarities = dot_products / denominators
    predicted_test_contexts = torch.argmax(cosine_similarities, dim=0).cpu().numpy()

elif use_crime_similarity:
    from crime.CRIME_functions import similarity_match
    separated_arrays, separated_spectra, spectra_means, crime_labels, figs, second_figs, top_cluster_indices_global, crime_figs = results
    print(separated_arrays[3].shape)
    print(lime_data.shape)
    print(len(reloaded_test_data))
    print(len(context_names))
    print(len(separated_arrays))
    max_sim_target, combined_sims = similarity_match(reloaded_test_data.cpu().numpy(), list("ABCDEFGHIJKLMNOPQRS"), [], separated_arrays, top_cluster_indices_global, spectra_means, show_plots=False)
    predicted_test_contexts = np.argmax(combined_sims, axis=0)
    print("Predicted test contexts:", predicted_test_contexts)
# elif use_context_norm_lime_similarity:
    
# else:
    
#     spectra_means_array = []
#     for key in spectra_means.keys():
#         spectra_means_array.append((spectra_means[key]-train_set_mean)/train_set_std)
#     spectra_means_tensor = torch.tensor(spectra_means_array, dtype=torch.float32).to(device)
#     reloaded_test_data = torch.tensor(reloaded_test_data, dtype=torch.float32).to(device)
#     dot_products = torch.matmul(spectra_means_tensor, reloaded_test_data.T)
#     spectra_mean_norms = torch.norm(spectra_means_tensor, dim=1)
#     reloaded_test_data_norms = torch.norm(reloaded_test_data, dim=1)
#     denominators = torch.outer(spectra_mean_norms, reloaded_test_data_norms)
#     cosine_similarities = dot_products / denominators
#     predicted_test_contexts = torch.argmax(cosine_similarities, dim=0).cpu().numpy()



# predicted_test_contexts = torch.argmax(torch.matmul(spectra_means_tensor, reloaded_test_data.T), dim=0).cpu().numpy()
indices_context_predicted_as_cancerous_mask = np.isin(predicted_test_contexts, cancer_dominated_contexts)
# print(predicted_test_contexts)

model_test_predictions = torch.tensor(np.argmax(combination_model.predict(reloaded_test_data), axis=1))
indices_model_predicted_as_cancerous_mask = np.isin(model_test_predictions, [3])
indices_labelling_predicted_as_cancerous_mask = np.isin(reloaded_test_classes, [3])

print(np.histogram(predicted_test_contexts, bins=len(separated_arrays)))
torch.set_printoptions(edgeitems=10, threshold=200)

print(np.array(combined_sims).T[168291:168400,:100])
# print(combined_sims.T)
print(predicted_test_contexts[168291:168400])
print(reloaded_test_classes[168291:168400])
print(np.where(reloaded_test_classes == 3)[0])

# Using confusion matrix to compare the prediction masks
from sklearn.metrics import confusion_matrix
from Processing.misc import calculate_performance_stats_by_class

context_model_confusion = confusion_matrix(indices_model_predicted_as_cancerous_mask, indices_context_predicted_as_cancerous_mask)
print(context_model_confusion)
cm_sens, cm_spec, cm_acc, cm_fpr, cm_oa = calculate_performance_stats_by_class(context_model_confusion)
print(f"Context Model Sensitivity: {cm_sens}")
print(f"Context Model Specificity: {cm_spec}")
print(f"Context Model Accuracy: {cm_acc}")
print(f"Context Model False Positive Rate: {cm_fpr}")
print(f"Context Model Overall Weighted Accuracy: {cm_oa}")
context_label_confusion = confusion_matrix(indices_labelling_predicted_as_cancerous_mask, indices_context_predicted_as_cancerous_mask)
print(context_label_confusion)
cl_sens, cl_spec, cl_acc, cl_fpr, cl_oa = calculate_performance_stats_by_class(context_label_confusion)
print(f"Context Label Sensitivity: {cl_sens}")
print(f"Context Label Specificity: {cl_spec}")
print(f"Context Label Accuracy: {cl_acc}")
print(f"Context Label False Positive Rate: {cl_fpr}")
print(f"Context Label Overall Weighted Accuracy: {cl_oa}")
model_label_confusion = confusion_matrix(indices_labelling_predicted_as_cancerous_mask, indices_model_predicted_as_cancerous_mask)
print(model_label_confusion)
ml_sens, ml_spec, ml_acc, ml_fpr, ml_oa = calculate_performance_stats_by_class(model_label_confusion)
print(f"Model Label Sensitivity: {ml_sens}")
print(f"Model Label Specificity: {ml_spec}")
print(f"Model Label Accuracy: {ml_acc}")
print(f"Model Label False Positive Rate: {ml_fpr}")
print(f"Model Label Overall Weighted Accuracy: {ml_oa}")

wandb.summary.update({"context_model_confusion": context_model_confusion,
                      "context_label_confusion": context_label_confusion,
                      "model_label_confusion": model_label_confusion,
                      "context_model_sensitivity": cm_sens,
                      "context_model_specificity": cm_spec,
                      "context_model_accuracy": cm_acc,
                      "context_model_false_positive_rate": cm_fpr,
                      "context_model_overall_accuracy": cm_oa,
                      "context_label_sensitivity": cl_sens,
                      "context_label_specificity": cl_spec,
                      "context_label_accuracy": cl_acc,
                      "context_label_false_positive_rate": cl_fpr,
                      "context_label_overall_accuracy": cl_oa,
                      "model_label_sensitivity": ml_sens,
                      "model_label_specificity": ml_spec,
                      "model_label_accuracy": ml_acc,
                      "model_label_false_positive_rate": ml_fpr,
                      "model_label_overall_accuracy": ml_oa})

# print(calculate_performance_stats_by_class(model_label_confusion))


# Create a text file containing the key results:
with open(f"{save_dir}/{len(separated_arrays)}_results_bin.txt", "w") as f:
    f.write(f"Context Model Confusion Matrix:\n{context_model_confusion}\n")
    f.write(f"Context Model Sensitivity: {cm_sens}\n")
    f.write(f"Context Model Specificity: {cm_spec}\n")
    f.write(f"Context Model Accuracy: {cm_acc}\n")
    f.write(f"Context Model False Positive Rate: {cm_fpr}\n")
    f.write(f"Context Model Overall Weighted Accuracy: {cm_oa}\n")
    f.write(f"Context Label Confusion Matrix:\n{context_label_confusion}\n")
    f.write(f"Context Label Sensitivity: {cl_sens}\n")
    f.write(f"Context Label Specificity: {cl_spec}\n")
    f.write(f"Context Label Accuracy: {cl_acc}\n")
    f.write(f"Context Label False Positive Rate: {cl_fpr}\n")
    f.write(f"Context Label Overall Weighted Accuracy: {cl_oa}\n")
    f.write(f"Model Label Confusion Matrix:\n{model_label_confusion}\n")
    f.write(f"Model Label Sensitivity: {ml_sens}\n")
    f.write(f"Model Label Specificity: {ml_spec}\n")
    f.write(f"Model Label Accuracy: {ml_acc}\n")
    f.write(f"Model Label False Positive Rate: {ml_fpr}\n")
    f.write(f"Model Label Overall Weighted Accuracy: {ml_oa}\n")
    

# Now compare predicted test contexts with the context model predictions
context_predicted_classifications_quad = np.array(dominant_class_by_context)[predicted_test_contexts]
# multi_class_confusion = confusion_matrix(model_test_predictions, predicted_classifications_quad)

context_model_confusion = confusion_matrix(model_test_predictions, context_predicted_classifications_quad)
print(context_model_confusion)
cm_sens, cm_spec, cm_acc, cm_fpr, cm_oa = calculate_performance_stats_by_class(context_model_confusion)
print(f"Context Model Sensitivity: {cm_sens}")
print(f"Context Model Specificity: {cm_spec}")
print(f"Context Model Accuracy: {cm_acc}")
print(f"Context Model False Positive Rate: {cm_fpr}")
print(f"Context Model Overall Weighted Accuracy: {cm_oa}")
context_label_confusion = confusion_matrix(reloaded_test_classes, context_predicted_classifications_quad)
print(context_label_confusion)
cl_sens, cl_spec, cl_acc, cl_fpr, cl_oa = calculate_performance_stats_by_class(context_label_confusion)
print(f"Context Label Sensitivity: {cl_sens}")
print(f"Context Label Specificity: {cl_spec}")
print(f"Context Label Accuracy: {cl_acc}")
print(f"Context Label False Positive Rate: {cl_fpr}")
print(f"Context Label Overall Weighted Accuracy: {cl_oa}")
model_label_confusion = confusion_matrix(reloaded_test_classes, model_test_predictions)
print(model_label_confusion)
ml_sens, ml_spec, ml_acc, ml_fpr, ml_oa = calculate_performance_stats_by_class(model_label_confusion)
print(f"Model Label Sensitivity: {ml_sens}")
print(f"Model Label Specificity: {ml_spec}")
print(f"Model Label Accuracy: {ml_acc}")
print(f"Model Label False Positive Rate: {ml_fpr}")
print(f"Model Label Overall Weighted Accuracy: {ml_oa}")

with open(f"{save_dir}/{len(separated_arrays)}_results_quad.txt", "w") as f:
    f.write(f"Context Model Confusion Matrix:\n{context_model_confusion}\n")
    f.write(f"Context Model Sensitivity: {cm_sens}\n")
    f.write(f"Context Model Specificity: {cm_spec}\n")
    f.write(f"Context Model Accuracy: {cm_acc}\n")
    f.write(f"Context Model False Positive Rate: {cm_fpr}\n")
    f.write(f"Context Model Overall Weighted Accuracy: {cm_oa}\n")
    f.write(f"Context Label Confusion Matrix:\n{context_label_confusion}\n")
    f.write(f"Context Label Sensitivity: {cl_sens}\n")
    f.write(f"Context Label Specificity: {cl_spec}\n")
    f.write(f"Context Label Accuracy: {cl_acc}\n")
    f.write(f"Context Label False Positive Rate: {cl_fpr}\n")
    f.write(f"Context Label Overall Weighted Accuracy: {cl_oa}\n")
    f.write(f"Model Label Confusion Matrix:\n{model_label_confusion}\n")
    f.write(f"Model Label Sensitivity: {ml_sens}\n")
    f.write(f"Model Label Specificity: {ml_spec}\n")
    f.write(f"Model Label Accuracy: {ml_acc}\n")
    f.write(f"Model Label False Positive Rate: {ml_fpr}\n")
    f.write(f"Model Label Overall Weighted Accuracy: {ml_oa}\n")
