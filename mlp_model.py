import logging

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, input_size, output_size, hidden_sizes, dropout_rate=0.1):
        super(MLP, self).__init__()
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        self.layers = nn.ModuleList(
            [nn.Linear(layer_sizes[i], layer_sizes[i + 1]) for i in range(len(layer_sizes) - 1)])
        self.dropout_layer = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.dropout_layer(torch.relu(layer(x)))
        x = self.layers[-1](x)
        return x


class MainMLPClassifier:
    def __init__(self, input_size, output_size, hidden_sizes, lr, batch_size, epochs, dropout_rate, gpu_device,
                 criterion_strategy, ratio_classes=None):
        self.model = MLP(input_size, output_size, hidden_sizes, dropout_rate)
        self.dropout_r = dropout_rate
        self.lr = lr
        self.optimiser = optim.Adam(self.model.parameters(), lr=self.lr)
        self.epochs = epochs
        self.patience = int(0.2 * epochs)  # For early stop mechanism
        self.batch_size = batch_size
        self.device = torch.device(f'cuda:{gpu_device}' if torch.cuda.is_available() else 'cpu')

        self.criterion_strategy = criterion_strategy
        if criterion_strategy == 'none':
            self.criterion = nn.CrossEntropyLoss()
        elif criterion_strategy == 'label_smoothing':
            self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        elif criterion_strategy == 'weight':
            self.criterion = nn.CrossEntropyLoss(weight=torch.tensor(ratio_classes, dtype=torch.float32).to(self.device))

        self.model.to(self.device)
        logging.info(f'Device is {self.device}')

        logging.info(
            f'MLP hyperparams: {self.lr}, {self.epochs}, {self.patience}, {self.batch_size}, {self.dropout_r}, '
            f'{hidden_sizes} {self.criterion_strategy}')

    def _get_temp_model_name(self):
        # Such that distinct models training in the same machine don't load the wrong temporary best model
        return f'tmp_best_model_{self.lr}_{self.dropout_r}_{self.epochs}_{self.device}.pth'

    def fit(self, x_train, y_train, x_val, y_val):
        train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                                      torch.tensor(y_train, dtype=torch.long))
        val_dataset = TensorDataset(torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        best_val_loss = float('inf')
        patience_counter = 0
        for epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                self.optimiser.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimiser.step()
                running_loss += loss.item() * inputs.size(0)
            epoch_loss = running_loss / len(train_loader.dataset)  # type: ignore
            print(f'Epoch {epoch + 1}/{self.epochs}, Train Loss: {epoch_loss:.4f}')

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    val_loss += loss.item() * inputs.size(0)
                val_loss /= len(val_loader.dataset)  # type: ignore
                print(f'Epoch {epoch + 1}/{self.epochs}, Validation Loss: {val_loss:.4f}')

                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    torch.save(self.model.state_dict(), self._get_temp_model_name())
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        print(f'Validation loss did not improve for {self.patience} epochs. Early stopping...')
                        self.model.load_state_dict(torch.load(self._get_temp_model_name()))
                        return
        # Getting best model
        self.model.load_state_dict(torch.load(self._get_temp_model_name()))

    def predict(self, x_test):
        test_loader = DataLoader(TensorDataset(torch.tensor(x_test, dtype=torch.float32)), batch_size=self.batch_size)
        self.model.eval()
        y_pred = []
        with torch.no_grad():
            for inputs in test_loader:
                inputs = inputs[0].to(self.device)
                outputs = self.model(inputs)
                _, pred = torch.max(outputs, dim=1)
                y_pred.extend(pred.tolist())

        return np.array(y_pred)
