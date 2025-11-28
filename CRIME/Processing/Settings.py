class DataSettings:
    def __init__(self, dataset_name, prop_to_use, dataset_config:dict, num_training_folds=2, num_validation_test_folds=2, dataset_config_number=0, randomise=True):
        self.dataset_name = dataset_name
        self.prop_to_use = prop_to_use
        self.dataset_config = dataset_config
        self.num_training_folds = num_training_folds
        self.num_validation_test_folds = num_validation_test_folds
        self.train_fold_number = dataset_config_number // num_validation_test_folds
        self.val_fold_number = dataset_config_number % num_validation_test_folds
        self.dataset_config_number = dataset_config_number
        self.randomise = randomise

        # The keys which must be provided to dataset_config for each dataset_name
        self.mandatory_keys = {
            "MINERVA" : ["classes_to_use", "use_positive_data", "num_channels"],
            "TROPHY" : ["classes_to_use", "use_positive_data", "num_channels"],
            "TANG": ["classes_to_use", "condense_to"]
        }

        entered_config_keys = set(dataset_config.keys())
        if self.dataset_name not in self.mandatory_keys.keys():
            raise Exception(f"{self.dataset_name} is not a recognised dataset")
        required_config_keys = set(self.mandatory_keys[self.dataset_name])
        missing_keys = required_config_keys-entered_config_keys
        if len(missing_keys)>0:
            raise Exception(f"Required dataset configuration parameters {missing_keys} for dataset {self.dataset_name} were not entered")
        
        if self.dataset_config_number > self.num_validation_test_folds * self.num_training_folds:
            raise Exception(f"Dataset config number {self.dataset_config_number} is larger than the number of folding options {self.num_validation_test_folds * self.num_training_folds}")
        
        # Add an exception to allow automatic best fold determination
        if self.dataset_config_number == -1:
            self.train_fold_number = -1
            self.val_fold_number = 1
        
        print("Legal dataset setup")

class TrainSettings:
    def __init__(self, data_settings:DataSettings, model_name, hyperps:dict, loss_type:str, loss_settings:dict, early_stop=True, num_epochs=100, batch_size=512, optimise_for="loss"):
        self.data_settings = data_settings
        self.model_name = model_name
        self.hyperps = hyperps
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.early_stop = early_stop
        self.loss_type = loss_type
        self.loss_settings = loss_settings
        self.optimise_for = optimise_for

        allowed_optimise_for = ["loss", "sensitivity_score", "overall_accuracy"]

        if self.optimise_for not in allowed_optimise_for:
            raise Exception(f"Unknown optimisation target {self.optimise_for} requested")

        allowed_datasets = ["MINERVA", "TROPHY", "TANG"]
        if self.data_settings.dataset_name not in allowed_datasets:
            raise Exception(f"Unknown dataset {self.data_settings.dataset_name} requested")
        
        allowed_models = ["SCNN_TPL3"]
        if self.model_name not in allowed_models:
            raise Exception(f"Unknown model {self.model_name} requested")

        mandatory_loss_settings = {
            "cross_entropy_smooth" : ["entropy_weights", "label_smoothing"],
            "cross_entropy" : ["entropy_weights"],
        }

        if self.loss_type not in set(mandatory_loss_settings.keys()):
            raise Exception(f"Loss type {self.loss_type} not recognised")
        
        entered_loss_keys = set(loss_settings.keys())
        required_loss_keys = set(mandatory_loss_settings[self.loss_type])
        missing_loss_keys = required_loss_keys - entered_loss_keys
        if len(missing_loss_keys)>0:
            raise Exception(f"Loss type {self.loss_type} settings do not contain keys {missing_loss_keys}")
        
        mandatory_hyperparam_settings = {
            "SCNN_TPL3" : ["learning_rate", "weight_decay", "scheduler_step_size", "scheduler_gamma", "leak_rate", "dropout_rate", "apriori_relevance"]
        }

        if self.model_name not in set(mandatory_hyperparam_settings.keys()):
            raise Exception(f"Model type {self.model_name} is not configured - enter the rquired hyperparameter settings")
        
        entered_hyperparam_keys = set(self.hyperps.keys())
        required_hyperparam_keys = set(mandatory_hyperparam_settings[self.model_name])
        missing_hyperparam_keys = required_hyperparam_keys - entered_hyperparam_keys
        if len(missing_hyperparam_keys)>1:
            raise Exception(f"Model type {self.model_name} requires additional hyperparameter settings for {missing_hyperparam_keys}")
        
        if self.loss_type == "cross_entropy":
            if self.data_settings.dataset_name == "TROPHY" or self.data_settings.dataset_name == "MINERVA":
                if len(self.loss_settings["entropy_weights"]) != len(self.data_settings.dataset_config["classes_to_use"]):
                    raise Exception(f"The number of entropy weights provided {len(self.loss_settings['entropy_weights'])} should match the number of classes in use {len(self.data_settings.dataset_config['classes_to_use'])}")

        print("Legal training setup")


# this_dataset_config = {
#     "classes_to_use" : [1,2,3,4], # Note that these start at 1
#     "use_positive_data" : False, 
#     "num_channels" : 801
# }

# test_data_settings = DataSettings("MINERVA", 1, this_dataset_config, num_training_folds=2, num_validation_test_folds=2, dataset_config_number=0)

# this_hyperparams = {
#     "learning_rate" : 0.001,
#     "weight_decay" : 0.0001,
#     "scheduler_step_size" : 10,
#     "scheduler_gamma" : 0.1,
#     "leak_rate" : 0.01,
#     "dropout_rate" : 0.5,
#     "apriori_relevance" : [1,1,1,1]
# }

# this_loss_settings = {
#     "entropy_weights" : [1,1,1,1]
# }

# test_train_settings = TrainSettings(test_data_settings, "SCNN_TPL3", this_hyperparams, "cross_entropy", this_loss_settings, early_stop=True, num_epochs=10, batch_size=32)