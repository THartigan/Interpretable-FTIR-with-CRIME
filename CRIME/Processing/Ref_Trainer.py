import sys
import os
script_path = os.path.dirname(os.path.abspath(__file__))
crime_dir = os.path.abspath(os.path.join(script_path, ".."))
sys.path.insert(0, crime_dir)

import torch
import numpy as np
import Processing.Sample as Sample
import numpy as np
from torch.utils.data import DataLoader, TensorDataset 
import torch.nn as nn
import torch.optim as optimise
from torch.optim.lr_scheduler import StepLR
from Models.Core_CNN import Core_CNN
from Models.Core_CNN_TPL import Core_CNN_TPL
from Models.SCNN_TPL import SCNN_TPL
from Models.Core_CNN_TPL2 import Core_CNN_TPL2
from Models.SCNN_TPL2 import SCNN_TPL2
from Models.SCNN_TPL3 import SCNN_TPL3
from Models.ViT import ViT
from Models.XGBoost import XGB_Train
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from Processing.misc import calculate_performance_stats_by_class
sys.modules['Sample'] = Sample
from sklearn.model_selection import StratifiedGroupKFold
import wandb
import inspect
from Processing.Settings import TrainSettings
from Models.TR_SCNN_TPL3 import TR_SCNN_TPL3
from Models.TR2_SCNN_TPL3 import TR2_SCNN_TPL3

class Trainer():
    def __init__(self, trainset:TrainSettings, wandb_active = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.trainset = trainset
        self.wandb_active = wandb_active

    def train(self):
        # self.trainset.optimise_for = optimise_for
        print(f"Training Model Type: {self.trainset.model_name}")

        
        train_loader, val_loader, test_loader, train_size, val_size, test_size = self.load_data()
        

        # SETUP
        if self.trainset.data_settings.dataset_name == "MINERVA":
            if self.trainset.model_name == "SCNN_TPL3":
                self.model_class = SCNN_TPL3
            if self.trainset.model_name == "XGBoost":
                self.model_class = XGB_Train
            if self.trainset.model_name == "ViT":
                pass
        if self.trainset.data_settings.dataset_name == "TROPHY":
            # PLACEHOLDER 
            if self.trainset.model_name == "SCNN_TPL3":
                self.model_class = TR_SCNN_TPL3
            if self.trainset.model_name == "XGBoost":
                self.model_class = XGB_Train
            if self.trainset.model_name == "ViT":
                pass
        if self.trainset.data_settings.dataset_name == "TANG":
            if self.trainset.model_name == "SCNN_TPL3":
                self.model_class = TR2_SCNN_TPL3
        
        run = self.initialise_logging()

        return self.propagate_model(run, train_loader, val_loader, test_loader, train_size, val_size, test_size)

        #     if self.trainset.data_settings.dataset_name == "MINERVA":
        #         model_class = SCNN_TPL3
        #     elif self.trainset.data_settings.dataset_name == "TROPHY":
        #         # model_class = SCNN_TPL3_TROPHY
        #         pass

            

        #     model = model_class(apriori_relevance, leak_rate, dropout_rate, input_channels).to(self.device)
        #     print("Created model")
        #     return self.propagate_model(run, model, train_loader, val_loader, test_loader, train_size, val_size, test_size, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights.to(self.device), early_stop)



        # # run = self.initialise_logging(prop_to_use, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights, model_class, batch_size, early_stop, training_fold_number, val_fold_number, number_of_training_folds, validation_test_folds)
        # if model_class == Core_CNN:
        #     train_loader, val_loader, test_loader, train_size, val_size, test_size = self.load_data(prop_to_use, batch_size=batch_size, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     # Fixed params
        #     apriori_relevance = kwargs.get("apriori_relevance", None).to(self.device)
        #     input_channels = kwargs['input_channels']

        #     # Hyperperams
        #     leak_rate = kwargs['leak_rate']
        #     dropout_rate = kwargs['dropout_rate']

            
        #     extra_config = {"apriori_relevance": apriori_relevance, "input_channels": input_channels, "leak_rate": leak_rate, "dropout_rate": dropout_rate}
        #     run = self.initialise_logging(prop_to_use, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights, model_class, batch_size, early_stop, training_fold_number, val_fold_number, number_of_training_folds, validation_test_folds, extra_config=extra_config)
            
        #     model = Core_CNN(apriori_relevance, leak_rate, dropout_rate, input_channels).to(self.device)
        #     return self.propagate_model(run, model, train_loader, val_loader, test_loader, train_size, val_size, test_size, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights.to(self.device), early_stop) 
        
        # if model_class == Core_CNN_TPL or model_class == Core_CNN_TPL2:
        #     train_loader, val_loader, test_loader, train_size, val_size, test_size = self.load_data(prop_to_use, batch_size=batch_size, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     # Fixed params
        #     apriori_relevance = kwargs.get("apriori_relevance", None).to(self.device)
        #     input_channels = kwargs['input_channels']

        #     # Hyperperams
        #     leak_rate = kwargs['leak_rate']
        #     dropout_rate = kwargs['dropout_rate']

        #     extra_config = {"apriori_relevance": apriori_relevance, "input_channels": input_channels, "leak_rate": leak_rate, "dropout_rate": dropout_rate}
        #     run = self.initialise_logging(prop_to_use, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights, model_class, batch_size, early_stop, training_fold_number, val_fold_number, number_of_training_folds, validation_test_folds, extra_config=extra_config)

        #     model = model_class(apriori_relevance, leak_rate, dropout_rate, input_channels).to(self.device)
        #     return self.propagate_model(run, model, train_loader, val_loader, test_loader, train_size, val_size, test_size, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights.to(self.device), early_stop) 

        # if model_class == SCNN_TPL or model_class == SCNN_TPL2 or model_class == SCNN_TPL3:
        #     train_loader, val_loader, test_loader, train_size, val_size, test_size = self.load_data(prop_to_use, batch_size=batch_size, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     # Fixed params
        #     print("Loaded Data")
        #     apriori_relevance = kwargs.get("apriori_relevance", None).to(self.device)
        #     input_channels = kwargs['input_channels']

        #     # Hyperperams
        #     leak_rate = kwargs['leak_rate']
        #     dropout_rate = kwargs['dropout_rate']

        #     extra_config = {"apriori_relevance": apriori_relevance, "input_channels": input_channels, "leak_rate": leak_rate, "dropout_rate": dropout_rate}
        #     run = self.initialise_logging(prop_to_use, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights, model_class, batch_size, early_stop, training_fold_number, val_fold_number, number_of_training_folds, validation_test_folds, extra_config=extra_config)
        #     print("Initialised logging")

        #     model = model_class(apriori_relevance, leak_rate, dropout_rate, input_channels).to(self.device)
        #     print("Created model")
        #     return self.propagate_model(run, model, train_loader, val_loader, test_loader, train_size, val_size, test_size, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights.to(self.device), early_stop)

        # if model_class == ViT:
        #     train_loader, val_loader, test_loader, train_size, val_size, test_size = self.load_data(prop_to_use, batch_size=batch_size, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     # Fixed params
        #     input_channels = kwargs['input_channels']
        #     input_length = kwargs['input_length']
        #     embed_kernel_size = kwargs['embed_kernel_size']
        #     embed_stride = kwargs['embed_stride']
        #     embedding_dims = kwargs['embedding_dims']

        #     # Hyperperams
        #     leak_rate = kwargs['leak_rate']
        #     dropout_rate = kwargs['dropout_rate']
        #     # run.config.update({"input_channels": input_channels, "input_length": input_length, "embed_kernel_size": embed_kernel_size, "embed_stride": embed_stride, "embedding_dims": embedding_dims, "leak_rate": leak_rate, "dropout_rate": dropout_rate})
            
        #     extra_config = {} # ADD this when finished
        #     run = self.initialise_logging(prop_to_use, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights, model_class, batch_size, early_stop, training_fold_number, val_fold_number, number_of_training_folds, validation_test_folds, extra_config=extra_config)

        #     model = ViT(input_channels, input_length, embed_kernel_size, embed_stride, embedding_dims, leak_rate, dropout_rate).to(self.device)
        #     return self.propagate_model(run, model, train_loader, val_loader, test_loader, train_size, val_size, test_size, learning_rate, weight_decay, scheduler_step_size, scheduler_gamma, num_epochs, entropy_weights.to(self.device), early_stop)
        
        # if model_class == XGB_Train:
        #     print("yes")
        #     # Here, we discount the validation data to give compariable results with other models (same training sets)
        #     train_data, train_classes, _, _, _, _ = self.load_data(prop_to_use, batch_size=batch_size, return_loaders=False, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     _, _, _, _, test_data, test_classes = self.load_data(1, batch_size=batch_size, return_loaders=False, number_of_training_folds=number_of_training_folds, validation_test_folds=validation_test_folds, training_fold_number=training_fold_number, val_fold_number=val_fold_number, use_positive_data=use_positive_data)
        #     dataset_config = training_fold_number * validation_test_folds + val_fold_number
            
        #     model = XGB_Train()
        #     return self.run_algo_model(model, train_data, train_classes, test_data, test_classes, dataset_config)
        #     # model.train(train_data, train_classes, test_data, test_classes)

    def generate_sample_offset_mapping(self, sample_nums):
        unique_sample_nums = np.unique(sample_nums)
        print(np.max(unique_sample_nums))
        sample_index = np.arange(1, len(unique_sample_nums)+1)
        offset_mapping = sample_index - unique_sample_nums
        print(f"Offset mapping: {offset_mapping}, length: {len(offset_mapping)}")
        for i in range(1, np.max(unique_sample_nums)+1):
            if i not in unique_sample_nums:
                offset_mapping = np.insert(offset_mapping, i-1, 0)
        print(f"Offset mapping: {offset_mapping}, length: {len(offset_mapping)}")
        return offset_mapping


    # Loading process peaks around 11GB of memory usage
    def load_data(self, prop_to_use: float=None, batch_size: int=None, number_of_training_folds=None, validation_test_folds=None, training_fold_number: int = None, val_fold_number: int =None, return_loaders=True, display_group_details=True, randomise=None, return_coords=False, use_positive_data=False) -> tuple[torch.utils.data.DataLoader, torch.torch.utils.data.DataLoader, int, int]:

        # Can overwrite the default values if desired
        if prop_to_use is None:
            prop_to_use = self.trainset.data_settings.prop_to_use
        if batch_size is None:
            batch_size = self.trainset.batch_size
        if number_of_training_folds is None:
            number_of_training_folds = self.trainset.data_settings.num_training_folds
        if validation_test_folds is None:
            validation_test_folds = self.trainset.data_settings.num_validation_test_folds
        if training_fold_number is None:
            training_fold_number = self.trainset.data_settings.train_fold_number
        if val_fold_number is None:
            val_fold_number = self.trainset.data_settings.val_fold_number
        if randomise is None:
            randomise = self.trainset.data_settings.randomise

        # SETUP
        print(f"Loading data with {number_of_training_folds} training folds and {validation_test_folds} testing folds")
        if os.path.isdir("/local/scratch/Data/TROPHY/numpy"):
            print("On csvm5")
            if self.trainset.data_settings.dataset_name == "TROPHY":
                save_directory = "/local/scratch/Data/REAL_TROPHY/numpy/"
                self.models_path = "/local/scratch/Data/REAL_TROPHY/Models/"
            elif self.trainset.data_settings.dataset_name == "MINERVA":
                print("On csvm5 with MINERVA")
                save_directory = "/local/scratch/Data/TROPHY/numpy/"
                self.models_path = "/local/scratch/Data/TROPHY/Models/"
            # save_directory = "/local/scratch/Data/TROPHY/numpy/"
            # self.models_path = "/local/scratch/Data/TROPHY/Models/"
            elif self.trainset.data_settings.dataset_name == "TANG":
                save_directory = "/local/scratch/Data/TANG/numpy/"
                self.models_path = "/local/scratch/Data/TANG/Models/"
            else:
                print("no dataset matched")
        elif os.path.isdir("/local/scratch-3/tjh200/processed_trophy_data"):
            print("On Kiiara")
            save_directory = "/local/scratch-3/tjh200/processed_trophy_data/"
            self.models_path = "/local/scratch-3/tjh200/Models/"
        elif os.path.isdir("/local/scratch/data/TROPHY/numpy"):
            print("On PC")
            save_directory = "/local/scratch/data/TROPHY/numpy/"
            self.models_path = "/local/scratch/data/TROPHY/Models/"
        elif os.path.isdir("/Volumes/T7/scratch/data/TROPHY/numpy"):
            print("On Mac")
            if self.trainset.data_settings.dataset_name == "TROPHY":
                save_directory = "/Volumes/T7/Part III Project/Final/Data/REAL_TROPHY/numpy/"
                self.models_path = "/Volumes/T7/Part III Project/Final/Data/REAL_TROPHY/Models/"
            elif self.trainset.data_settings.dataset_name == "MINERVA":
                save_directory = "/Volumes/T7/Part III Project/Final/Data/MINERVA/numpy/"
                self.models_path = "/Volumes/T7/Part III Project/Final/Data/MINERVA/Models/"
        else:
            raise Exception("Save directory not found")
        
        # samples: list[Sample.Sample] = np.load(save_directory + "samples.npy", allow_pickle = True)
        normalised_data = np.load(save_directory + "data.npy")
        classifications = np.load(save_directory + "classification.npy")
        sample_nums = np.load(save_directory + "sample_num.npy")
        if return_coords:
            coords = np.load(save_directory + "coords.npy")
            if randomise:
                raise Exception("Cannot randomise when returning coordinates")
            
        # print(f"Loaded {len(samples)} samples")

        # Data Filtering SETUP
        if self.trainset.data_settings.dataset_name in ["MINERVA", "TROPHY", "TANG"]:
            if self.trainset.data_settings.dataset_config["use_positive_data"]:
                np.maximum(normalised_data, 0, out=normalised_data)

            allowed_classes = self.trainset.data_settings.dataset_config["classes_to_use"]
            allowed_indices = np.where(np.isin(classifications, allowed_classes))
            normalised_data = normalised_data[allowed_indices]
            classifications = classifications[allowed_indices]
            sample_nums = sample_nums[allowed_indices]
            if return_coords:
                coords = coords[allowed_indices]
        
        # print(samples[0].calculate_answers)
                

        # Stratified Group K Fold Implementation
        groups = sample_nums.copy()
        # for i, sample in enumerate(samples):
        #     sample_size = sample.end_index - sample.start_index + 1
        #     indices = np.ones(sample_size) * i
        #     groups = np.concatenate([groups, indices])

        # print(f"groups: {groups}")
        # print(f"sample_nums: {sample_nums}")

        skf = StratifiedGroupKFold(n_splits = number_of_training_folds)
        training_indices = []
        val_test_indices = []
        match_scores = []

        chosen_training_fold = training_fold_number
        chosen_validation_fold = val_fold_number
        best_val_fold_scores = []
        best_val_folds = []
        offset_mapping = self.generate_sample_offset_mapping(sample_nums)

        # Selecting the best fold for continued use
        for i, (split_train_indices, split_val_test_indices) in enumerate(skf.split(normalised_data, classifications, groups)):
            training_indices.append(split_train_indices)
            # training_ys = classifications[split_train_indices]
            val_test_ys = classifications[split_val_test_indices]

            skf_val_test = StratifiedGroupKFold(n_splits = validation_test_folds)
            val_indices = []
            test_indices = []
            
            for split_val_indices, split_test_indices in skf_val_test.split(normalised_data[split_val_test_indices], val_test_ys, groups[split_val_test_indices]):
                
                val_indices.append(split_val_test_indices[split_val_indices])
                test_indices.append(split_val_test_indices[split_test_indices])
                if display_group_details:
                    # These sample numbers run from 1...max sample num
                    train_samples, first_train_occurances = np.unique(groups[split_train_indices], return_index=True)
                    train_samples = train_samples.astype(int).tolist()
                    print(first_train_occurances)
                    # first_occurances = np.unique(sample_nums[split_train_indices], return_index=True)[1]
                    # train_samples = list(range(0, len(train_samples)))
                    train_classes = classifications[split_train_indices][first_train_occurances]
                    train_output = list(zip(train_samples, train_classes))
                    print(f"Train samples and classes: {train_output}")
                    val_samples, first_val_occurances = np.unique(groups[split_val_test_indices[split_val_indices]], return_index=True)
                    val_samples = val_samples.astype(int).tolist()
                    print(first_val_occurances)
                    # val_classes = [int(samples[int(j) + offset_mapping[j-1]-1].calculate_answers(classifications)[0]) for j in val_samples]
                    val_classes = classifications[split_val_test_indices[split_val_indices]][first_val_occurances]
                    val_output = list(zip(val_samples, val_classes))
                    print(f"Val samples and classes: {val_output}")
                    test_samples, first_test_occurances = np.unique(groups[split_val_test_indices[split_test_indices]], return_index=True)
                    test_samples = test_samples.astype(int).tolist()
                    print(first_test_occurances)
                    # test_classes = [int(samples[int(j) + offset_mapping[j-1]-1].calculate_answers(classifications)[0]) for j in test_samples]
                    test_classes = classifications[split_val_test_indices[split_test_indices]][first_test_occurances]
                    test_output = list(zip(test_samples, test_classes))
                    print(f"Test samples and classes: {test_output}")
                # print(train_classes)
                # val_samples = np.unique(groups[split_val_test_indices[split_val_indices]])
                # test_samples = np.unique(groups[split_val_test_indices[split_test_indices]])
                
                # print(f"Train samples: {np.unique(groups[split_train_indices])}")
                # print(f"Val samples: {np.unique(groups[split_val_test_indices[split_val_indices]])}")
                # print(f"Test samples: {np.unique(groups[split_val_test_indices[split_test_indices]])}")
                # print(np.unique(groups[split_val_test_indices[split_val_indices]]))
                # print(np.unique(groups[split_val_test_indices[split_test_indices]]))
                # train_split_val_ys = classifications[split_val_indices]
                # train_split_test_ys = classifications[split_test_indices]

            
            split_val_test_indices_pairs = [{"val": val_indices[i], "test": test_indices[i]} for i in range(validation_test_folds)]
            # This means that for a training fold i, the training indices are training_indices[i], and the validation indices for a validation-training split j are val_test_indices[i][j]["val"] and val_test_indices[i][j]["test"]
            val_test_indices.append(split_val_test_indices_pairs)

            
            if chosen_training_fold == -1:
                training_ys = classifications[split_train_indices]
                val_test_ys = []
                for j in range(validation_test_folds):
                    val_test_ys.append([classifications[split_val_test_indices_pairs[j]["val"]], classifications[split_val_test_indices_pairs[j]["test"]]])

                training_hist = np.histogram(training_ys, bins = [1,2,3,4,5])[0]
                total_num_training = np.sum(training_hist)
                prop_by_class_train = training_hist / total_num_training

                train_val_scores = []
                for j in range(validation_test_folds):
                    val_ys = val_test_ys[j][0]
                    val_hist = np.histogram(val_ys, bins = [1,2,3,4,5])[0]
                    total_num_val = np.sum(val_hist)
                    prop_by_class_val = val_hist / total_num_val
                    val_train_match_score = np.sum(np.abs(prop_by_class_train - prop_by_class_val)**2)
                    print(f"Training fold {i}, validation fold {j} match score: {val_train_match_score}")
                    train_val_scores.append(val_train_match_score)
                best_val_fold = np.argmin(train_val_scores)
                # print(f"best val fold for training fold {i}: {best_val_fold}")
                best_val_folds.append(best_val_fold)
                best_val_fold_scores.append(train_val_scores[best_val_fold])


        if chosen_training_fold == -1:
            best_train_fold = np.argmin(best_val_fold_scores)
            corresponding_best_val_fold = best_val_folds[best_train_fold]
            chosen_training_fold = best_train_fold
            chosen_validation_fold = corresponding_best_val_fold
            print(f"Using best match with training fold {chosen_training_fold} and validation fold {chosen_validation_fold}")
        else:
            print(f"Using the specified training fold {chosen_training_fold} and validation fold {chosen_validation_fold}")
        
        selected_training_indices = training_indices[chosen_training_fold]
        # print(val_test_indices)
        selected_val_indices = val_test_indices[chosen_training_fold][chosen_validation_fold]["val"]
        selected_test_indices = val_test_indices[chosen_training_fold][chosen_validation_fold]["test"]

        
        # print(f"Training set final index: {samples[77].end_index}")
        # cutoff_index = samples[77].end_index
        
        train_data = torch.tensor(normalised_data[selected_training_indices], dtype=torch.float32).cpu()
        val_data = torch.tensor(normalised_data[selected_val_indices], dtype=torch.float32).cpu()
        test_data = torch.tensor(normalised_data[selected_test_indices], dtype=torch.float32).cpu()
        train_classes = torch.tensor(classifications[selected_training_indices] - 1, dtype=torch.long).cpu()
        val_classes = torch.tensor(classifications[selected_val_indices] - 1, dtype=torch.long).cpu()
        test_classes = torch.tensor(classifications[selected_test_indices] - 1, dtype=torch.long).cpu()
        
        print(f"Reducing to {prop_to_use * 100}% of loaded data")
        num_train = int(len(train_data)*prop_to_use)
        num_val = int(len(val_data)*prop_to_use)
        num_test = int(len(test_data)*prop_to_use)
        print(f"Keeping {num_train} for training")
        print(f"Keeping {num_val} for validation")
        print(f"Keeping {num_test} for testing")
        if randomise:
            keep_train = torch.randperm(len(train_data))[:num_train]
            keep_val = torch.randperm(len(val_data))[:num_val]
            keep_test = torch.randperm(len(test_data))[:num_test]
        else:
            print(num_train)
            keep_train = torch.arange(len(train_data))[:num_train]
            keep_val = torch.arange(len(val_data))[:num_val]
            keep_test = torch.arange(len(test_data))[:num_test]

        print(keep_train)
        train_data = train_data[keep_train]
        val_data = val_data[keep_val]
        test_data = test_data[keep_test]
        train_classes = train_classes[keep_train]
        val_classes = val_classes[keep_val]
        test_classes = test_classes[keep_test]
        if return_coords:
            train_coords = coords[selected_training_indices]
            val_coords = coords[selected_val_indices]
            test_coords = coords[selected_test_indices]
            train_sample_nums = np.array(sample_nums[selected_training_indices])-1
            val_sample_nums = np.array(sample_nums[selected_val_indices])-1
            test_sample_nums = np.array(sample_nums[selected_test_indices])-1
            print(np.unique(train_sample_nums))
            print(np.unique(val_sample_nums))
            print(np.unique(test_sample_nums))
            self.train_sample_nums = np.unique(train_sample_nums)
            self.val_sample_nums = np.unique(val_sample_nums)
            self.test_sample_nums = np.unique(test_sample_nums)

        # SETUP
        if self.trainset.data_settings.dataset_name == "TROPHY":
            if self.trainset.data_settings.dataset_config['classes_to_use'] == [1,3]:
                class_map = torch.tensor([0, 10, 1, 10]).cpu()
        if self.trainset.data_settings.dataset_name == "TANG":
            if self.trainset.data_settings.dataset_config['classes_to_use'] == [2,3,4,5]:
                class_map = torch.tensor([0, 1, 2, 3]).cpu()
            if self.trainset.data_settings.dataset_config['classes_to_use'] == [1,2,3,4,5]:
                class_map = torch.tensor([0, 1, 2, 3, 4]).cpu()

        print("tc: ", min(train_classes), max(train_classes), train_classes)
        train_classes = class_map[train_classes]
        val_classes = class_map[val_classes]
        test_classes = class_map[test_classes]
        print("tc2: ", min(train_classes), max(train_classes), train_classes)
        print(train_classes.shape)

        train_dataset = TensorDataset(train_data, train_classes)
        print(train_data.shape)
        val_dataset = TensorDataset(val_data, val_classes)
        test_dataset = TensorDataset(test_data, test_classes)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=randomise, num_workers=14, pin_memory=True, prefetch_factor=20)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=randomise, num_workers=14, pin_memory=True, prefetch_factor=20)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=randomise, num_workers=14, pin_memory=True, prefetch_factor=20)

        train_size = len(train_dataset)
        val_size = len(val_dataset)
        test_size = len(test_dataset)

        if return_loaders:
            if return_coords:
                return train_loader, val_loader, test_loader, train_size, val_size, test_size, [train_coords, val_coords, test_coords], [train_sample_nums, val_sample_nums, test_sample_nums]
            else:
                return train_loader, val_loader, test_loader, train_size, val_size, test_size
        else:
            if return_coords:
                return train_data, train_classes, val_data, val_classes, test_data, test_classes, [train_coords, val_coords, test_coords], [train_sample_nums, val_sample_nums, test_sample_nums]
            else:
                return train_data, train_classes, val_data, val_classes, test_data, test_classes

    def initialise_logging(self):
        config = {
                # Necessary parameters
                # Training Parameters
                "model_class": self.model_class.name,
                "model_type": self.trainset.model_name,
                "model_hyperparams": self.trainset.hyperps,
                "num_epochs": self.trainset.num_epochs,
                "batch_size": self.trainset.batch_size,
                "early_stop": self.trainset.early_stop,
                "loss_type": self.trainset.loss_type,
                "loss_settings": self.trainset.loss_settings,
                
                # Dataset Parameters
                "dataset_name": self.trainset.data_settings.dataset_name,
                "prop_to_use": self.trainset.data_settings.prop_to_use,
                "dataset_config": self.trainset.data_settings.dataset_config,
                "number_of_training_folds": self.trainset.data_settings.num_training_folds,
                "validation_test_folds": self.trainset.data_settings.num_validation_test_folds,
                "training_fold_number": self.trainset.data_settings.train_fold_number,
                "val_fold_number": self.trainset.data_settings.val_fold_number,
                "dataset_config_number": self.trainset.data_settings.dataset_config_number,
                "randomise": self.trainset.data_settings.randomise
            }
        
        # if extra_config is not None:
        #     config.update(extra_config)

        if self.wandb_active:
            run = wandb.init(
                entity = "tjh200-university-of-cambridge",
                project = "TROPHY",
                config = config,
                tags = [self.model_class.name]
            )

            try:
                model_file = inspect.getfile(self.model_class)
                model_code_artifact = wandb.Artifact(
                    name=f"{self.model_class.name}_code", 
                    type="code"
                )

                model_code_artifact.add_file(model_file)
                run.log_artifact(model_code_artifact)
                
            except Exception as error:
                print(f"Warning: Could not save model source code: {error}")
        else:
            run = None

        return run

    
            

    def run_algo_model(self, model, train_data, train_classes, test_data, test_classes, dataset_config):
        num_classes = 4
        # train_classes_one_hot = torch.nn.functional.one_hot(train_classes, num_classes=num_classes)
        # print(train_classes)
        # print(train_classes_one_hot)

        # test_classes_one_hot = torch.nn.functional.one_hot(test_classes, num_classes=num_classes)
        
        labels = np.arange(num_classes)
        y_train = model.train(train_data, train_classes, test_data, test_classes)
        # print(y_train)
        # y_train = np.argmax(y_train, axis=1)
        # print(y_train)
        model.save_model(f"dataset_config_{dataset_config}")
        val_confusion_matrix = confusion_matrix(test_classes, y_train, labels=labels)
        val_sensitivity, val_specificity, val_accuracy, val_fpr, overall_accuracy = calculate_performance_stats_by_class(val_confusion_matrix)
        print(f"Accuracy: {val_accuracy}")
        print(f"Sensitivity: {val_sensitivity}")
        print(f"Specificity: {val_specificity}")
        print(f"FPR: {val_fpr}")
        print(f"Overall accuracy: {overall_accuracy}")
        return val_accuracy, val_sensitivity, val_specificity, val_fpr, overall_accuracy
        

    def propagate_model(self, run, train_loader, val_loader, test_loader, train_size, val_size, test_size) -> float:
        print("Started propagating")
        
        
        
        if self.trainset.loss_type == "cross_entropy_smooth":
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(self.trainset.loss_settings['entropy_weights']).to(self.device), label_smoothing=self.trainset.loss_settings['label_smoothing'])
        elif self.trainset.loss_type == "cross_entropy":
            print("criterion activated")
            print("entropy weights", self.trainset.loss_settings['entropy_weights'])
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(self.trainset.loss_settings['entropy_weights']).to(self.device))

        if self.trainset.model_name == "SCNN_TPL3":
            self.trainset.hyperps['apriori_relevance'] = torch.tensor(self.trainset.hyperps['apriori_relevance']).to(self.device)
            model = self.model_class(self.trainset.hyperps['apriori_relevance'], self.trainset.hyperps['leak_rate'], self.trainset.hyperps['dropout_rate'], len(self.trainset.data_settings.dataset_config['classes_to_use'])).to(self.device)
            optimiser = optimise.AdamW(model.parameters(), lr=self.trainset.hyperps['learning_rate'], weight_decay=self.trainset.hyperps['weight_decay'])
            scheduler = StepLR(optimiser, step_size=self.trainset.hyperps['scheduler_step_size'], gamma=self.trainset.hyperps['scheduler_gamma'])
            
        take_final_score = False

        # best_val_sensitivity_score = 1000000
        best_val_stats = {}
        best_val_model_name = ""
        best_epoch = 0
        # best_val_sensitivity_test_sensitivty = -1
        epsilon = 1E-1
        offset = 0.2
        num_classes = len(self.trainset.data_settings.dataset_config['classes_to_use'])
        labels = np.arange(num_classes)
        if self.trainset.optimise_for == "sensitivity_score": 
            best_val_score = 1000000
        if self.trainset.optimise_for == "loss":
            best_val_score = 1000000
        if self.trainset.optimise_for == "overall_accuracy":
            best_val_score = -1
    
        
        checkpoint_path = "/local/scratch/Data/TROPHY/Models/checkpoint.pth"
        
        print("Starting epochs")
        for epoch in range(self.trainset.num_epochs):
            print("epoch", epoch)
            model.train()
            total_train_loss = 0.0
            total_train_confusion_matrix = np.zeros((num_classes,num_classes))
            
            for X_batch, Y_batch in train_loader:
                
                # print(X_batch[0])
                # print(Y_batch[0])
                X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                num_X_samples = len(X_batch)
                X_batch = X_batch.view(num_X_samples, 1, self.trainset.data_settings.dataset_config['num_channels'])

                outputs = model(X_batch)
                
                # print("out",outputs)
        
                # Calculate training stats
                _, predicted = torch.max(outputs, 1)
                # predicted = torch.tensor(self.trainset.data_settings.dataset_config['classes_to_use']).to(self.device)[predicted_index]-1
                # print("pred", len(predicted), predicted)
                # print("ans", len(Y_batch.cpu()), Y_batch.cpu())
                batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
                total_train_confusion_matrix += batch_c_mat
                train_sensitivity, _, _, _, _ = calculate_performance_stats_by_class(total_train_confusion_matrix)
                sensitivity_loss = 0
                for sensitivity in train_sensitivity:
                    if sensitivity > 0.3:
                        sensitivity_loss += 1/(sensitivity-offset+epsilon)
                    else:
                        sensitivity_loss += 10 + 1/(sensitivity + epsilon)

                loss = criterion(outputs, Y_batch) #+ sensitivity_loss

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

                total_train_loss += loss.item() * X_batch.size(0)

            model.eval()
            total_eval_loss = 0.0
            total_eval_confusion_matrix = np.zeros((num_classes,num_classes))

            with torch.no_grad():
                for X_batch, Y_batch in val_loader:
                    X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                    num_X_samples = len(X_batch)
                    X_batch = X_batch.view(num_X_samples, 1, self.trainset.data_settings.dataset_config['num_channels'])
        
                    
                    outputs = model(X_batch)

                    _, predicted = torch.max(outputs, 1)
                    batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
                    total_eval_confusion_matrix += batch_c_mat
                    # val_sensitivity, _, _, _ = calculate_performance_stats_by_class(total_eval_confusion_matrix)
                    # sensitivity_loss = 0
                    # for sensitivity in val_sensitivity:
                    #     if sensitivity > 0.3:
                    #         sensitivity_loss += 1/(sensitivity-offset+epsilon)
                    #     else:
                    #         sensitivity_loss += 10 + 1/(sensitivity + epsilon)

                    loss = criterion(outputs, Y_batch) #+ sensitivity_loss
                   
                    # Calculate training stats
                    total_eval_loss += loss.item() * X_batch.size(0)
                
            total_test_loss = 0.0
            total_test_confusion_matrix = np.zeros((num_classes,num_classes))

            with torch.no_grad():
                for X_batch, Y_batch in test_loader:
                    X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                    num_X_samples = len(X_batch)
                    X_batch = X_batch.view(num_X_samples, 1, self.trainset.data_settings.dataset_config['num_channels'])

                    outputs = model(X_batch)

                    _, predicted = torch.max(outputs, 1)
                    batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
                    total_test_confusion_matrix += batch_c_mat

                    loss = criterion(outputs, Y_batch) #+ sensitivity_loss
                   
                    # Calculate training stats
                    total_test_loss += loss.item() * X_batch.size(0)
        
            scheduler.step()
            avg_train_loss = total_train_loss / train_size
            avg_val_loss = total_eval_loss / val_size
            avg_test_loss = total_test_loss / test_size

            epoch_train_sensitivity, epoch_train_specificity, epoch_train_accuracy, epoch_train_fpr, epoch_train_overall_accuracy = calculate_performance_stats_by_class(total_train_confusion_matrix)
            epoch_eval_sensitivity, epoch_eval_specificity, epoch_eval_accuracy, epoch_eval_fpr, epoch_eval_overall_accuracy = calculate_performance_stats_by_class(total_eval_confusion_matrix)
            epoch_test_sensitivity, epoch_test_specificity, epoch_test_accuracy, epoch_test_fpr, epoch_test_overall_accuracy = calculate_performance_stats_by_class(total_test_confusion_matrix)
            print(f"Epoch {epoch + 1}/{self.trainset.num_epochs} stats - learning rate: {scheduler.get_last_lr()[0]:.2e}")
            print(f"Loss: train {avg_train_loss}, val {avg_val_loss}, test {avg_test_loss}")
            print(f"Accuracy: train {epoch_train_accuracy}, val {epoch_eval_accuracy}, test {epoch_test_accuracy}")
            print(f"Sensitivity: train {epoch_train_sensitivity}, val {epoch_eval_sensitivity}, test {epoch_test_sensitivity}")
            print(f"Specificity: train {epoch_train_specificity}, val {epoch_eval_specificity}, test {epoch_test_specificity}")
            print(f"FPR: train {epoch_train_fpr}, val {epoch_eval_fpr}, test {epoch_test_fpr}")
            print(f"Overall accuracy: train {epoch_train_overall_accuracy}, val {epoch_eval_overall_accuracy}, test {epoch_test_overall_accuracy}")

            val_sensitivity_score = 0
            test_sensitivity_score = 0
            epsilon =  1E-5
            for sensitivity in epoch_eval_sensitivity:
                val_sensitivity_score += 1/(sensitivity+epsilon)
            for sensitivity in epoch_test_sensitivity:
                test_sensitivity_score += 1/(sensitivity+epsilon)

            if self.trainset.optimise_for == "sensitivity_score": 
                val_score = val_sensitivity_score
                test_score = test_sensitivity_score
                condition = val_score < best_val_score
            if self.trainset.optimise_for == "loss":
                val_score = avg_val_loss
                test_score = avg_test_loss
                condition = val_score < best_val_score
            if self.trainset.optimise_for == "overall_accuracy":
                val_score = epoch_eval_overall_accuracy
                test_score = epoch_test_overall_accuracy
                condition = val_score > best_val_score

            if condition or take_final_score == True:
                best_val_score = val_score
                best_val_test_score = test_score
                best_val_stats = {'train_sensitivity': epoch_train_sensitivity, 'train_specificity': epoch_train_specificity, 'train_accuracy': epoch_train_accuracy, 'train_fpr': epoch_train_fpr,
                                'val_sensitivity': epoch_eval_sensitivity, 'val_specificity': epoch_eval_specificity, 'val_accuracy': epoch_eval_accuracy, 'val_fpr': epoch_eval_fpr}
                # Dynamically build best_metrics for variable numbers of classes
                best_metrics = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "test_loss": avg_test_loss,
                }

                # Per-class metrics
                # num_classes is defined earlier in this function
                for i in range(num_classes):
                    best_metrics[f"train_accuracy_{i}"] = epoch_train_accuracy[i]
                    best_metrics[f"val_accuracy_{i}"] = epoch_eval_accuracy[i]
                    best_metrics[f"test_accuracy_{i}"] = epoch_test_accuracy[i]

                    best_metrics[f"train_sensitivity_{i}"] = epoch_train_sensitivity[i]
                    best_metrics[f"val_sensitivity_{i}"] = epoch_eval_sensitivity[i]
                    best_metrics[f"test_sensitivity_{i}"] = epoch_test_sensitivity[i]

                    best_metrics[f"train_specificity_{i}"] = epoch_train_specificity[i]
                    best_metrics[f"val_specificity_{i}"] = epoch_eval_specificity[i]
                    best_metrics[f"test_specificity_{i}"] = epoch_test_specificity[i]

                    best_metrics[f"train_fpr_{i}"] = epoch_train_fpr[i]
                    best_metrics[f"val_fpr_{i}"] = epoch_eval_fpr[i]
                    best_metrics[f"test_fpr_{i}"] = epoch_test_fpr[i]

                # Overall and additional metrics
                best_metrics["train_overall_accuracy"] = epoch_train_overall_accuracy
                best_metrics["val_overall_accuracy"]   = epoch_eval_overall_accuracy
                best_metrics["test_overall_accuracy"]  = epoch_test_overall_accuracy
                best_metrics["learning_rate"]          = scheduler.get_last_lr()[0]
                best_metrics["val_sensitivity_score"]  = val_sensitivity_score
                best_metrics["test_sensitivity_score"] = test_sensitivity_score
                
                print(f"!!!New max val {self.trainset.optimise_for} score {val_score}, corresponding test sensitivity score {test_score}")
                val_score_string = f"{val_score:.6f}"
        
                if self.wandb_active:
                    torch.save({
                        "model": model.name,
                        "model_state_dict": model.state_dict(),
                        "optimiser_state_dict": optimiser.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "loss": loss.item(),
                        "train_stats": [epoch_train_sensitivity, epoch_train_specificity, epoch_train_accuracy, epoch_train_fpr],
                        "val_stats": [epoch_eval_sensitivity, epoch_eval_specificity, epoch_eval_accuracy, epoch_eval_fpr],
                        "test_stats": [epoch_test_sensitivity, epoch_test_specificity, epoch_test_accuracy, epoch_test_fpr]},
                        self.models_path + val_score_string + model.name+ run.name + ".pth")
                    
                    if best_val_model_name != "":
                        old_best_model_path = self.models_path + best_val_model_name
                        
                        if os.path.exists(old_best_model_path):
                            os.remove(old_best_model_path)
                            print("Removed previous best model")
                        else:
                            print("Previous best file not found")
                            
                    best_val_model_name = val_score_string + model.name+ run.name+".pth"
            
            # if self.trainset.optimise_for == "loss":
            #     if avg_val_loss < best_val_score:
            #         best_val_score = avg_val_loss
            #         torch.save(model.state_dict(), checkpoint_path)
            # if self.trainset.optimise_for == "sensitivity_score":
            #     if val_sensitivity_score < best_val_score:
            #         best_val_score = val_sensitivity_score
            #         torch.save(model.state_dict(), checkpoint_path)
            
            if self.wandb_active:
                # Dynamically log metrics for any number of classes
                metrics = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "test_loss": avg_test_loss,
                }
                for i in range(num_classes):
                    metrics[f"train_accuracy_{i}"] = epoch_train_accuracy[i]
                    metrics[f"val_accuracy_{i}"]   = epoch_eval_accuracy[i]
                    metrics[f"test_accuracy_{i}"]  = epoch_test_accuracy[i]
                    metrics[f"train_sensitivity_{i}"] = epoch_train_sensitivity[i]
                    metrics[f"val_sensitivity_{i}"]   = epoch_eval_sensitivity[i]
                    metrics[f"test_sensitivity_{i}"]  = epoch_test_sensitivity[i]
                    metrics[f"train_specificity_{i}"] = epoch_train_specificity[i]
                    metrics[f"val_specificity_{i}"]   = epoch_eval_specificity[i]
                    metrics[f"test_specificity_{i}"]  = epoch_test_specificity[i]
                    metrics[f"train_fpr_{i}"]         = epoch_train_fpr[i]
                    metrics[f"val_fpr_{i}"]           = epoch_eval_fpr[i]
                    metrics[f"test_fpr_{i}"]          = epoch_test_fpr[i]

                # Overall and additional metrics
                metrics["train_overall_accuracy"] = epoch_train_overall_accuracy
                metrics["val_overall_accuracy"]   = epoch_eval_overall_accuracy
                metrics["test_overall_accuracy"]  = epoch_test_overall_accuracy
                metrics["learning_rate"]          = scheduler.get_last_lr()[0]
                metrics["val_sensitivity_score"]  = val_sensitivity_score
                metrics["test_sensitivity_score"] = test_sensitivity_score

                run.log(metrics)
                print("Params: ",sum(p.numel() for p in model.parameters()))
            if self.trainset.early_stop and epoch > 30:
                if np.isinf(avg_val_loss) or np.isnan(avg_val_loss) or val_sensitivity_score > 5000 or avg_val_loss > 2 * avg_train_loss:
                    print(f"Skipping the rest of training, best: {best_val_score}")
                    if self.wandb_active:
                        best_model_artifact = wandb.Artifact('best-model', type='model')
                        best_model_artifact.add_file(self.models_path + best_val_model_name)
                        run.log_artifact(best_model_artifact)

                        val_score_string = f"{val_score:.6f}"
                        final_val_model_name = val_score_string + model.name+ run.name+".pth"
                        torch.save({
                            "model": model.name,
                            "model_state_dict": model.state_dict(),
                            "optimiser_state_dict": optimiser.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "loss": loss.item(),
                            "train_stats": [epoch_train_sensitivity, epoch_train_specificity, epoch_train_accuracy, epoch_train_fpr],
                            "val_stats": [epoch_eval_sensitivity, epoch_eval_specificity, epoch_eval_accuracy, epoch_eval_fpr],
                            "test_stats": [epoch_test_sensitivity, epoch_test_specificity, epoch_test_accuracy, epoch_test_fpr]},
                            self.models_path + final_val_model_name)
                        final_model_artifact = wandb.Artifact('final-model', type='model')
                        final_model_artifact.add_file(self.models_path + final_val_model_name)
                        run.log_artifact(final_model_artifact)
                        for metric_name, metric_value in best_metrics.items():
                            run.summary[f"best_{metric_name}"] = metric_value

                        run.finish()
                    else:
                        final_val_model_name = val_score_string + model.name+ "untracked" +".pth"

                    if best_val_model_name != "":
                        old_best_model_path = self.models_path + best_val_model_name
                        
                        if os.path.exists(old_best_model_path):
                            os.remove(old_best_model_path)
                            print("Removed best model")
                        else:
                            print("Previous best file not found")
                    
                    final_model_path = self.models_path + final_val_model_name
                    if os.path.exists(final_model_path):
                        os.remove(final_model_path)
                        print("Removed final model")
                    return best_val_score, best_val_stats
                    break
                
        print(f"Training complete, best val sensitivity: {best_val_score} with corresponding test sensitivity: {best_val_test_score}")

        if self.wandb_active:
            best_model_artifact = wandb.Artifact('best-model', type='model')
            best_model_artifact.add_file(self.models_path + best_val_model_name)
            run.log_artifact(best_model_artifact)

            val_score_string = f"{val_score:.6f}"
            final_val_model_name = val_score_string + model.name+ run.name+".pth"
            torch.save({
                "model": model.name,
                "model_state_dict": model.state_dict(),
                "optimiser_state_dict": optimiser.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": loss.item(),
                "train_stats": [epoch_train_sensitivity, epoch_train_specificity, epoch_train_accuracy, epoch_train_fpr],
                "val_stats": [epoch_eval_sensitivity, epoch_eval_specificity, epoch_eval_accuracy, epoch_eval_fpr],
                "test_stats": [epoch_test_sensitivity, epoch_test_specificity, epoch_test_accuracy, epoch_test_fpr]},
                self.models_path + final_val_model_name)
            
            final_model_artifact = wandb.Artifact('final-model', type='model')
            final_model_artifact.add_file(self.models_path + final_val_model_name)
            run.log_artifact(final_model_artifact)
            for metric_name, metric_value in best_metrics.items():
                run.summary[f"best_{metric_name}"] = metric_value

            run.finish()

        if best_val_model_name != "":
            old_best_model_path = self.models_path + best_val_model_name
            
            if os.path.exists(old_best_model_path):
                os.remove(old_best_model_path)
                print("Removed best model")
            else:
                print("Previous best file not found")
        
        final_model_path = self.models_path + final_val_model_name
        if os.path.exists(final_model_path):
            os.remove(final_model_path)
            print("Removed final model")
        return best_val_score, best_val_stats # Add a way to start returning the best specificity and accuracy per model
        
        # Best:  75.87% 
    
    
    def evaluate_test_data(self, model, model_path, prop_to_use, num_classes, batch_size, eval_on="test", training_fold_number = -1, val_fold_number=1, number_of_training_folds = 4, validation_test_folds = 2, use_positive_data=False):
        labels = np.arange(num_classes)
        model = model.to(self.device)
        model.load_state_dict(torch.load(model_path)['model_state_dict'])
        model.eval()

        train_loader, val_loader, test_loader, _, _, _, coords, sample_nums = self.load_data(prop_to_use, batch_size, number_of_training_folds, validation_test_folds, training_fold_number, val_fold_number, randomise=False, return_coords=True, use_positive_data=use_positive_data)
     
        if eval_on == "train":
            data_loader = train_loader
            coord_index = 0
        elif eval_on == "val":
            data_loader = val_loader
            coord_index = 1
        elif eval_on == "test":
            data_loader = test_loader
            coord_index = 2
        

        total_eval_confusion_matrix = np.zeros((4,4))
        predictions = []
        true_outputs = []
        raw_inputs = np.empty((0, 801))
        
        with torch.no_grad():
            print("Params: ",sum(p.numel() for p in model.parameters()))
            for X_batch, Y_batch in data_loader:
                X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                num_X_samples = len(X_batch)
                X_batch = X_batch.view(num_X_samples, 1, 801)
                
                # Model Prediction
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                
                predictions = np.concat([predictions, predicted.cpu()])
                true_outputs = np.concat([true_outputs, Y_batch.cpu()])
                raw_inputs = np.concat([raw_inputs, (X_batch.squeeze(1)).cpu()]) 

                batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
                total_eval_confusion_matrix += batch_c_mat
        
        return total_eval_confusion_matrix, predictions, true_outputs, raw_inputs, coords[coord_index], sample_nums[coord_index]
    
    def evaluate_on_indices(self, model, model_path, num_classes, batch_size, indices, eval_on="test", training_fold_number = -1, val_fold_number=1, number_of_training_folds = 4, validation_test_folds = 2, use_positive_data=False):
        labels = np.arange(num_classes)
        model = model.to(self.device)
        model.load_state_dict(torch.load(model_path)['model_state_dict'])
        model.eval()

        train_data, train_classes, val_data, val_classes, test_data, test_classes = self.load_data(1, batch_size, number_of_training_folds, validation_test_folds, training_fold_number, val_fold_number, return_loaders=False, randomise=False, return_coords=False, use_positive_data=use_positive_data)
        print(train_classes[indices])
        print(val_classes[indices])
        print(test_classes[indices])
     
        # if eval_on == "train":
        #     data_loader = train_loader
        #     coord_index = 0
        # elif eval_on == "val":
        #     data_loader = val_loader
        #     coord_index = 1
        # elif eval_on == "test":
        #     data_loader = test_loader
        #     coord_index = 2
        

        # total_eval_confusion_matrix = np.zeros((4,4))
        # predictions = []
        # true_outputs = []
        # raw_inputs = np.empty((0, 801))
        
        # with torch.no_grad():
        #     print("Params: ",sum(p.numel() for p in model.parameters()))
        #     for X_batch, Y_batch in data_loader:
        #         X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
        #         num_X_samples = len(X_batch)
        #         X_batch = X_batch.view(num_X_samples, 1, 801)
                
        #         # Model Prediction
        #         outputs = model(X_batch)
        #         _, predicted = torch.max(outputs, 1)
                
        #         predictions = np.concat([predictions, predicted.cpu()])
        #         true_outputs = np.concat([true_outputs, Y_batch.cpu()])
        #         raw_inputs = np.concat([raw_inputs, (X_batch.squeeze(1)).cpu()]) 

        #         batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
        #         total_eval_confusion_matrix += batch_c_mat
        
        # return total_eval_confusion_matrix[indices], predictions[indices], true_outputs[indices], raw_inputs[indices], coords[coord_index][indices], sample_nums[coord_index][indices]

    def evaluate_multiple_models(self, model_class, models_params, prop_to_use, num_classes, batch_size, apriori_relevance, eval_on="test", training_fold_number = -1, val_fold_number=1, number_of_training_folds = 4, validation_test_folds = 2, use_positive_data=False):
        from scipy import stats
        labels = np.arange(num_classes)
        
        # Returning coords also allows the use of self.train_sample_nums etc.
        train_loader, val_loader, test_loader, _, _, _, coords, sample_nums = self.load_data(prop_to_use, batch_size, number_of_training_folds, validation_test_folds, training_fold_number, val_fold_number, randomise=False, return_coords=True, use_positive_data=use_positive_data)
     
        if eval_on == "train":
            data_loader = train_loader
            coord_index = 0
        elif eval_on == "val":
            data_loader = val_loader
            coord_index = 1
        elif eval_on == "test":
            data_loader = test_loader
            coord_index = 2

        model_predictions = []
        model_confusion_matrices = []
        
        for model_params in models_params:
            print(model_params)
            evaluation_model = model_class(apriori_relevance, model_params['config']['leak_rate'], model_params['config']['dropout_rate'], 1)
            evaluation_model = evaluation_model.to(self.device)
            evaluation_model.load_state_dict(torch.load(model_params['model_path'])['model_state_dict'])
            evaluation_model.eval()
            
            total_eval_confusion_matrix = np.zeros((4,4))
            predictions = []
            true_outputs = []
            raw_inputs = np.empty((0, 801))
            
            with torch.no_grad():
                print("Params: ",sum(p.numel() for p in evaluation_model.parameters()))
                for X_batch, Y_batch in data_loader:
                    X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                    num_X_samples = len(X_batch)
                    X_batch = X_batch.view(num_X_samples, 1, 801)
                    
                    # Model Prediction
                    outputs = evaluation_model(X_batch)
                    _, predicted = torch.max(outputs, 1)
                    
                    predictions = np.concat([predictions, predicted.cpu()])
                    true_outputs = np.concat([true_outputs, Y_batch.cpu()])
                    raw_inputs = np.concat([raw_inputs, (X_batch.squeeze(1)).cpu()]) 

                    batch_c_mat = confusion_matrix(Y_batch.cpu(), predicted.cpu(), labels=labels)
                    total_eval_confusion_matrix += batch_c_mat
            
                # total_eval_confusion_matrix, predictions, true_outputs, raw_inputs, coords[coord_index], sample_nums[coord_index]
            model_predictions.append(predictions)
            model_confusion_matrices.append(total_eval_confusion_matrix)
        final_predictions = stats.mode(model_predictions, axis=0)[0]
        # final_predictions = np.mode(model_predictions, axis=0)
        final_confusion_matrix = np.sum(model_confusion_matrices, axis=0)
        return final_confusion_matrix, final_predictions, true_outputs, raw_inputs, coords[coord_index], sample_nums[coord_index]
    
    def chat_evaluate_multiple_models(self, model_class, models_params, prop_to_use, num_classes, batch_size, 
                            apriori_relevance, eval_on="test", training_fold_number=-1, 
                            val_fold_number=1, number_of_training_folds=4, validation_test_folds=2, use_positive_data=False):
        """
        Evaluate multiple models on a dataset and combine predictions using voting.
        Optimized to process the dataset only once for all models.
        """
        import torch
        import numpy as np
        from sklearn.metrics import confusion_matrix
        from collections import Counter

        labels = np.arange(num_classes)

        # Load data once
        train_loader, val_loader, test_loader, _, _, _, coords, sample_nums = self.load_data(
            prop_to_use, batch_size, number_of_training_folds, validation_test_folds, 
            training_fold_number, val_fold_number, randomise=False, return_coords=True, use_positive_data=use_positive_data
        )

        if eval_on == "train":
            data_loader = train_loader
            coord_index = 0
            evaluated_sample_nums = self.train_sample_nums
        elif eval_on == "val":
            data_loader = val_loader
            coord_index = 1
            evaluated_sample_nums = self.val_sample_nums
        elif eval_on == "test":
            data_loader = test_loader
            coord_index = 2
            evaluated_sample_nums = self.test_sample_nums

        # Preload all models to memory
        print(f"Preloading {len(models_params)} models...")
        models = []
        for model_params in models_params:
            model = model_class(apriori_relevance, 
                                model_params['config']['leak_rate'], 
                                model_params['config']['dropout_rate'], 1)
            model = model.to(self.device)
            model.load_state_dict(torch.load(model_params['model_path'])['model_state_dict'])
            model.eval()
            models.append(model)
            print(f"Loaded model: {model_params['model_path']}")

        # Process dataset once for all models
        print("Processing dataset...")
        all_predictions = []
        true_outputs = None
        raw_inputs = None

        with torch.no_grad():
            batch_count = 0
            for X_batch, Y_batch in data_loader:
                batch_count += 1
                if batch_count % 10 == 0:
                    print(f"Processing batch {batch_count}...")
                    
                X_batch, Y_batch = X_batch.to(self.device, non_blocking=True), Y_batch.to(self.device, non_blocking=True)
                num_X_samples = len(X_batch)
                X_batch = X_batch.view(num_X_samples, 1, 801)
                
                # Save true outputs and raw inputs once
                if true_outputs is None:
                    true_outputs = Y_batch.cpu().numpy()
                    raw_inputs = X_batch.squeeze(1).cpu().numpy()
                else:
                    true_outputs = np.concatenate([true_outputs, Y_batch.cpu().numpy()])
                    raw_inputs = np.concatenate([raw_inputs, X_batch.squeeze(1).cpu().numpy()])
                
                # Get predictions from all models for this batch
                batch_predictions = []
                for model in models:
                    outputs = model(X_batch)
                    _, predicted = torch.max(outputs, 1)
                    batch_predictions.append(predicted.cpu().numpy())
                
                # Initialize or extend predictions arrays
                if not all_predictions:
                    all_predictions = [pred for pred in batch_predictions]
                else:
                    for i, pred in enumerate(batch_predictions):
                        all_predictions[i] = np.concatenate([all_predictions[i], pred])

        # Convert to numpy arrays for easier handling
        all_predictions = np.array(all_predictions)

        # Create ensemble predictions using majority voting
        ensemble_predictions = np.zeros_like(true_outputs)
        for i in range(len(true_outputs)):
            votes = all_predictions[:, i]  # Get all model predictions for this sample
            # Find most common prediction (mode)
            most_common = Counter(votes).most_common(1)
            ensemble_predictions[i] = most_common[0][0]

        # Calculate final confusion matrix
        final_confusion_matrix = confusion_matrix(true_outputs, ensemble_predictions, labels=labels)

        return final_confusion_matrix, ensemble_predictions, true_outputs, raw_inputs, coords[coord_index], sample_nums[coord_index], evaluated_sample_nums