import torch
import torch.nn as nn
from src.training.loss import DPRLoss

class Trainer:
    def __init__(self):
        self.criterion = DPRLoss()

    def train(query_encoder: nn.Module, document_encoder: nn.Module, training_set, validation_set, batch_size=4, num_workers=2):

        #The basic idea:
        #1) Get Data
        #2) Zero optimisier - optimiser is the way the update gradietns (for example using gradient descent, from import torch.optim as optim)
        #3) Run the forward
        #4) Run Loss function comparing the outputs to expected ones
        #5) Run backward propagation on Loss
        #6) Run otpimizier step - to adjust the weights
        #7) Calculate accuracy
        #Optionally - add the loss to total loss
        #8) Go to 1 unless run out of epochs

        #Epoch - numer of times we go through all input data
        #For each epoch we get data from a training loader

        # We shuffle the data for training, but not valdiation.
        # If we didn;t for training, it would break the optimiser and favour the way data is structured
        training_loader = torch.utils.data.DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        validation_loader = torch.utils.data.DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)






        raise NotImplementedError()