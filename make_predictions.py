import argparse
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description='This script takes a numpy array of emeddings and produces jelly roll predictions.')

#Arguments
parser.add_argument('filename', type=str, help='Name of the numpy embedding file')
parser.add_argument('-o', '--out', type=str, help="Name of output numpy file", default="out.npy")
parser.add_argument('-s', '--scaler', type=str, help="Name of model file", default="bert_u100_scaler.pickle")
parser.add_argument('-m', '--model', type=str, help="Name of model file", default="bert_u100_model.pth")

# Parse arguments
args = parser.parse_args()
args_dict = vars(args)

#Read files
with open(args_dict["scaler"], "rb") as f:
    scaler = pickle.load(f)

model = torch.load(args_dict["model"], weights_only=False)

embeddings = np.load(args_dict["filename"])
embeddings = scaler.transform(embeddings)
embeddings = torch.tensor(embeddings, dtype=torch.float32)

#Make predictions
model.eval()
predictions = model(embeddings).detach().numpy().flatten()
np.save(args_dict["out"], predictions)