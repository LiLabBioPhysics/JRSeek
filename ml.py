
from transformers import BertModel, BertTokenizer
from transformers import T5Tokenizer, T5EncoderModel, AlbertModel, AlbertTokenizer, XLNetModel, XLNetTokenizer
import re
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch import nn
from sklearn.preprocessing import StandardScaler
import torch.optim as optim
import copy
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_auc_score, matthews_corrcoef, f1_score
import time

"""This python file was used to generate embeddings and logistic regression models.
It is requried by python to load the logistic regression models."""

class EMBEDDER:

    def process_sequence(sequence):
        sequence_out = sequence.upper()
        sequence_out = re.sub(r"[UZOB]", "X", sequence_out)
        sequence_out = " ".join(sequence_out)
        return sequence_out

    def __init__(self, model_name, data):
        self.model_name = model_name
        self.data = data
        if model_name == "prot_albert":
            self.embedding_size = 4096
        else:
            self.embedding_size = 1024

    def featurize(self, device=None):
        if device == "cuda":
            self.device = torch.device("cuda:0")
        elif device == "mps":
            self.device = torch.device("mps")
        else:
            self.device = torch.device('cpu')

        self.processed_data = [EMBEDDER.process_sequence(x) for x in self.data]
        
        m = len(self.processed_data)
        out_numpy = np.empty((m, self.embedding_size))
        times = []

        with torch.no_grad():

            if self.model_name =="prot_t5_xl_bfd":
                model = T5EncoderModel.from_pretrained(self.model_name).to(device)
                tokenizer = T5Tokenizer.from_pretrained(self.model_name, do_lower_case=False)

            elif self.model_name =="prot_bert_bfd":
                model = BertModel.from_pretrained(self.model_name).to(device)
                tokenizer = BertTokenizer.from_pretrained(self.model_name, do_lower_case=False)

            elif self.model_name =="prot_t5_xl_uniref50":
                model = T5EncoderModel.from_pretrained(self.model_name).to(device)
                tokenizer = T5Tokenizer.from_pretrained(self.model_name, do_lower_case=False)

            elif self.model_name =="prot_bert":
                model = BertModel.from_pretrained(self.model_name).to(device)
                tokenizer = BertTokenizer.from_pretrained(self.model_name, do_lower_case=False)

            elif self.model_name =="prot_xlnet":
                model = XLNetModel.from_pretrained(self.model_name).to(device)
                tokenizer = XLNetTokenizer.from_pretrained(self.model_name, do_lower_case=False)

            elif self.model_name =="prot_albert":
                model = AlbertModel.from_pretrained(self.model_name).to(device)
                tokenizer = AlbertTokenizer.from_pretrained(self.model_name, do_lower_case=False)

            model.eval()


            for i, sequence in tqdm(enumerate(self.processed_data)):
                start_all = time.time()
                cur_seq = [sequence]
                start = time.time()
                id = tokenizer(cur_seq, add_special_tokens=True, padding=True)
                end = time.time()
                elapsed1 = end - start
                input_id = torch.tensor(id['input_ids']).to(device)
                attention_mask = torch.tensor(id['attention_mask']) .to(device)
                start = time.time()
                embedding = model(input_ids=input_id,attention_mask=attention_mask)
                end = time.time()
                elapsed2 = end - start
                result = np.mean(embedding.last_hidden_state.cpu().detach().numpy()[0], axis=0)
                end_all = time.time()
                elapsed_all = start_all - end_all

                out_numpy[i, :] = result
                times.append([len(sequence), elapsed1, elapsed2, elapsed_all])

        self.embeddings = out_numpy

        return self.embeddings, times
    

class Tain_Test_Model:

    class Wide(nn.Module):
        def __init__(self, embedding_size):
            super().__init__()
            self.hidden1 = nn.Linear(embedding_size,1)
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
                x = self.hidden1(x)
                x = self.sigmoid(x)
                return x

    def model_train(model, X_train, y_train, X_val, y_val, lr=0.0001, n_epochs=1000):
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

        loss_fn = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
    
        batch_size = len(X_train)
        batch_start = torch.arange(0, len(X_train), batch_size)

        best_acc = - np.inf
        best_weights = None
        losses = []
        test_losses =[]
        i = 0

        for epoch in range(n_epochs):
            model.train()
            with tqdm(batch_start, unit="batch", mininterval=0, disable=True) as bar:
                bar.set_description(f"Epoch {epoch}")
                for start in bar:

                    X_batch = X_train[start:start+batch_size]
                    y_batch = y_train[start:start+batch_size]

                    y_pred = model(X_batch)
                    loss = loss_fn(y_pred, y_batch)

                    optimizer.zero_grad()
                    loss.backward()

                    optimizer.step()

                    acc = (y_pred.round() == y_batch).float().mean()
                    bar.set_postfix(
                        loss=float(loss),
                        acc=float(acc)
                    )
                    losses.append(float(loss.detach().numpy()))

            model.eval()
            y_pred = model(X_val)
            test_loss = loss_fn(y_pred, y_val)
            test_losses.append(float(test_loss.detach().numpy()))
            acc = (y_pred.round() == y_val).float().mean()
            acc = float(acc)
            if acc > best_acc:
                best_acc = acc
                best_weights = copy.deepcopy(model.state_dict())
                best_i = i

            i += 1

        model.load_state_dict(best_weights)
        model.eval()

        y_probs = model(X_val).detach().numpy().flatten()

        return model, losses, test_losses, best_i, y_probs

    def __init__(self, arr):    
        index = np.arange(arr.shape[0])
        self.embedding_size = arr.shape[1] - 1 
        self.arr = np.column_stack((index, arr))

    def process(self, train_size=0.7, random_state=42):

        train, test = train_test_split(self.arr, train_size=train_size, random_state=random_state, shuffle=True, stratify=self.arr[:, -1])

        self.train = train
        self.test = test
    
        X_tr = train[:, 1:-1]
        self.scaler = StandardScaler()
        self.scaler.fit(X_tr)
        self.X_tr_scaled = self.scaler.transform(X_tr)
        self.y_tr = train[:, -1]
        self.label_tr = train[:, 0]

        X_te = test[:, 1:-1]
        self.X_te_scaled = self.scaler.transform(X_te)
        self.y_te = test[:, -1]
        self.label_te = train[:, 0]


    def train_test(self, lr=0.0001, n_epochs=1000):
        model = Tain_Test_Model.Wide(self.embedding_size)
        self.model, self.losses, self.test_losses, self.best_i, self.y_probs = Tain_Test_Model.model_train(model, 
                                                                                                          self.X_tr_scaled, self.y_tr, 
                                                                                                          self.X_te_scaled, self.y_te,
                                                                                                          lr=lr, n_epochs=n_epochs)
    def generate_metrics(self):
        self.y_preds = [x.round() for x in self.y_probs]
        columnames = ["accuracy", "precision", "recall", "f1 score", "mcc", "rocAUC"]
        data = []

        y_val = self.y_te

        accuracy = accuracy_score(y_pred=self.y_preds, y_true=y_val)
        precision = precision_score(y_pred=self.y_preds, y_true=y_val)
        recall = recall_score(y_pred=self.y_preds, y_true=y_val)
        cf = confusion_matrix(y_pred=self.y_preds, y_true=y_val)
        roc_auc = roc_auc_score(y_true=y_val, y_score=self.y_probs)
        mcc = matthews_corrcoef(y_pred=self.y_preds, y_true=y_val)
        f1 = f1_score(y_pred=self.y_preds, y_true=y_val)

        data.append([accuracy, precision, recall, f1, mcc, roc_auc])

        metric_df = pd.DataFrame(data = data, columns=columnames)

        return metric_df, cf
    
class Evaluate_Model:

    def __init__(self, scalername, modelname):
        self.model = torch.load(modelname, weights_only=False)
        with open(scalername, "rb") as f:
            self.scaler = pickle.load(f)

    def evaluate(self, arr):
        self.scaled_data = torch.tensor(self.scaler.transform(arr), dtype=torch.float32)
        self.model.eval()
        output = self.model(self.scaled_data).detach().numpy()
        return output
