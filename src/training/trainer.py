import os
import torch
import torch.nn as nn
from src.training.loss import DPRLoss
import re
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from omegaconf import OmegaConf


def next_model_version(save_path, prefix='best_model'):
    """Return 1 + the highest N among save_path/{prefix}N.pt, or 1 if none exist."""
    if not os.path.isdir(save_path):
        return 1
    pattern = re.compile(rf'^{re.escape(prefix)}(\d+)\.pt$')
    versions = [int(m.group(1)) for f in os.listdir(save_path) if (m := pattern.match(f))]
    return max(versions, default=0) + 1

class Trainer:
    def __init__(self):
        self.criterion = DPRLoss()

    def train(self, query_encoder, document_encoder, training_set, validation_set, epochs,
              batch_size=4, num_workers=2, save_path='outputs/dpr/', version=None,
              best_vloss=1000000., device='cpu', lr=0.01,
              cfg=None, dpr=None, validation_queries=None, best_RecallK=-1.0, training_queries=None):

        #The basic idea (one epoch run):
        #1) Get Data
        #2) Zero optimisier - optimiser is the way the update gradietns (for example using gradient descent, from import torch.optim as optim)
        #3) Run the forward
        #4) Run Loss function comparing the outputs to expected ones
        #5) Run backward propagation on Loss
        #6) Run otpimizier step - to adjust the weights
        #7) Calculate accuracy
 
        #The basic idea (epoch loop)
        #1)Run one epoch
        #2)Get loss from that epoch run
        #3) Run the model on all validation data, get the total loss and calculater teh average form the loss on valdiation data
        #4) If the current loss on validation data is better than the global best, update it
        #5) Run the next epoch

        #We do this, because we don;t eventaully save the weights form the last epoch - we save the weights form the model that did best on validation data!

        #Epoch - numer of times we go through all input data
        #For each epoch we get data from a training loader

        # Making sure a GPU is selected if chosen
        device = torch.device(device)
        if device.type == 'cuda':
            pin = device.type
        else:
            pin = None

        #Definign the version number:
        if version is None:
            version = next_model_version(save_path)

        # We shuffle the data for training, but not valdiation.
        # If we didn't do it for training, it would break the optimiser and favour the way data is structured
        training_loader = torch.utils.data.DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
        validation_loader = torch.utils.data.DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

        # Defining the otpimiser and loss function
        combined_parameters = list(query_encoder.parameters()) + list(document_encoder.parameters())
        optimizer = torch.optim.AdamW(combined_parameters, lr=lr, weight_decay=0.01) # weight_decay=lr
        loss_fn = DPRLoss()

        os.makedirs(save_path, exist_ok=True)

        for epoch in range(epochs):
            print(f'Epoch: {epoch}')

            query_encoder.train()
            document_encoder.train()

            # Training
            running_loss = 0
            correct_results = 0

            for i, data in enumerate(training_loader):
                batch_queries, batch_documents = data

                # Making sure that we can work with our queries and documents on gpu
                batch_queries = batch_queries.to(device, non_blocking=True)
                batch_documents = batch_documents.to(device, non_blocking=True)

                #gradients are zeroed for every batch
                optimizer.zero_grad()

                output_queries = query_encoder.forward(batch_queries)
                output_documents = document_encoder.forward(batch_documents)

                loss,correct_results_per_batch = loss_fn.forward(output_queries, output_documents, normalise=True, temperature=0.05)
                correct_results += correct_results_per_batch

                loss.backward()

                # adjust the weights
                optimizer.step()

                # print(f"Loss item{loss.item()}")

                running_loss += loss.item()

            avg_loss = running_loss / len(training_loader)
            training_accuracy = correct_results/len(training_set)

            # Stops dropping values and passes everythign through
            query_encoder.eval()
            document_encoder.eval()

            train_scores = None
            if training_accuracy is not None and cfg is not None and training_queries is not None:
                dpr_train_relevancies  = retrieveQueryAndGetRelevancies(dpr, training_queries,  k=cfg.top_k)
                train_scores  = Evaluate(dpr_train_relevancies,  training_queries)
                print(f'Train scores: {train_scores}')

            # Validation
            running_vloss = 0.0
            correct_vresults = 0

            #disables gradietn tracking (memory optimisation)
            with torch.no_grad():
                for i, vdata in enumerate(validation_loader):
                    vbatch_queries, vbatch_documents = vdata
                    vbatch_queries = vbatch_queries.to(device, non_blocking=True)
                    vbatch_documents = vbatch_documents.to(device, non_blocking=True)
                    
                    voutput_queries = query_encoder.forward(vbatch_queries)
                    voutput_documents = document_encoder.forward(vbatch_documents)
                    vloss, correct_vresults_per_batch = loss_fn.forward(voutput_queries, voutput_documents, normalise=True, temperature=0.05)
                    correct_vresults += correct_vresults_per_batch
                    running_vloss += vloss.item()

            avg_vloss = running_vloss / len(validation_loader)
            validation_accuracy = correct_vresults/len(validation_set)

            # Asses best model based on RecallK maybe instead
            config = OmegaConf.to_container(cfg, resolve=True) if cfg is not None else None
            val_scores = None
            if validation_accuracy is not None and cfg is not None and validation_queries is not None:
                dpr_val_relevancies  = retrieveQueryAndGetRelevancies(dpr, validation_queries,  k=cfg.top_k)
                val_scores  = Evaluate(dpr_val_relevancies,  validation_queries)
                print(f'Val scores: {val_scores}')

            

            print(f'LOSS train: {avg_loss} valid: {avg_vloss}')
            print(f'Accuracy train: {training_accuracy} valid: {validation_accuracy}')

            #Update the best validation loss and save current weights 
            if val_scores is not None:
                if val_scores['recall'] > best_RecallK:
                    best_RecallK = val_scores['recall']
                    checkpoint_file = os.path.join(save_path, f'best_model{version}.pt')
                    torch.save({
                                    'epoch': epoch,
                                    'val_loss': avg_vloss,
                                    'val_accuracy': validation_accuracy,
                                    'val_scores': val_scores,
                                    'train_loss': avg_loss,
                                    'train_accuracy': training_accuracy,
                                    'train_scores': train_scores,
                                    'config': config,                              # model + training + dataset settings
                                    'query_encoder': query_encoder.state_dict(),
                                    'document_encoder': document_encoder.state_dict(),
                                    'optimizer': optimizer.state_dict(),
                    }, checkpoint_file)
                    print(f'Saved new best model to {checkpoint_file}')
            elif avg_vloss < best_vloss:
                best_vloss = avg_vloss
                checkpoint_file = os.path.join(save_path, f'best_model{version}.pt')
                torch.save({
                'epoch': epoch,
                'val_loss': avg_vloss,
                'train_loss': avg_loss,
                'config': config,                              # model + training + dataset settings
                'query_encoder': query_encoder.state_dict(),
                'document_encoder': document_encoder.state_dict(),
                'optimizer': optimizer.state_dict(),
                }, checkpoint_file)
                print(f'Saved new best model to {checkpoint_file}')

        return os.path.join(save_path, f'best_model{version}.pt')
            