import networkx as nx
import re
import matplotlib.pyplot as plt
import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import pandas as pd
import pickle
import random
from sklearn import metrics
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm


def split_dataset_category(df, ratio, seed, label_key, id_key):
    train, test = train_test_split(df, test_size=ratio, stratify=df[label_key], random_state=seed)
    training_samples = train[id_key].values
    test_samples = test[id_key].values
    return training_samples, test_samples


def split_dataset_category_by_patient(df, ratio, seed, label_key, id_key, subject_key="Subject"):
    # Assign a single label per subject (e.g., the first occurrence)
    subjects = df[[subject_key, label_key]].drop_duplicates(subset=[subject_key])

    # Split subjects, stratified by their (first) label
    train_subj, test_subj = train_test_split(subjects, test_size=ratio, stratify=subjects[label_key], random_state=seed)

    # Build sets of subject IDs
    train_subjects = set(train_subj[subject_key])
    test_subjects = set(test_subj[subject_key])

    # Map back to rows
    train = df[df[subject_key].isin(train_subjects)]
    test = df[df[subject_key].isin(test_subjects)]

    training_samples = train[id_key].values
    test_samples = test[id_key].values

    # Verification
    overlap = set(train[subject_key]).intersection(set(test[subject_key]))
    if overlap:
        raise ValueError(f"❌ Data leakage: subjects in both sets: {overlap}")
    else:
        print("✅ Verification passed: no subject overlap.")

    return training_samples, test_samples, train_subjects, test_subjects


# def get_split_deterministic(all_keys, fold=0, num_splits=5, random_state=12345):
#     """
#     Splits a list of patient identifiers (or numbers) into num_splits folds and returns the split for fold fold.
#     :param all_keys:
#     :param fold:
#     :param num_splits:
#     :param random_state:
#     :return:
#     """
#     all_keys_sorted = np.sort(list(all_keys))
#     splits = KFold(n_splits=num_splits, shuffle=True, random_state=random_state)
#     for i, (train_idx, test_idx) in enumerate(splits.split(all_keys_sorted)):
#         if i == fold:
#             train_keys = np.array(all_keys_sorted)[train_idx]
#             test_keys = np.array(all_keys_sorted)[test_idx]
#             break
#     return train_keys, test_keys


def load_graph_in_mem(data_path, data_frame, id_key):
    data = {}
    for i in tqdm(range(data_frame.shape[0])):
        patient_id = data_frame[id_key].iloc[i]
        pkl_file_path = os.path.join(f"{data_path}/{patient_id}_norm.pkl")
        g = pickle.load(open(pkl_file_path, 'rb'))
        data[patient_id] = g

    return data

class GMDataset(Dataset):
    def __init__(self, dataset, samples, data_frame_label, id_key, label_key, feature_key, rand):
        self.dataset = dataset
        self.samples = samples
        self.rand = rand
        self.data_frame_label = data_frame_label
        self.id_key = id_key
        self.label_key = label_key
        self.feature_key = feature_key
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        self.rand = np.random.RandomState() # change random state everytime
        all_sample_list = list(self.dataset.keys())

        first_sample_idx = self.rand.randint(0, len(all_sample_list))
        g0 = self.dataset[all_sample_list[first_sample_idx]]
        n0 = g0.number_of_nodes()
        eligible_idx = [first_sample_idx]

        # Iterate through the rest of the dataset to find graphs with the same number of nodes
        for i in range(len(all_sample_list)):
            if i != first_sample_idx:
                gt = self.dataset[all_sample_list[i]]
                nt = gt.number_of_nodes()
                if nt == n0:
                    eligible_idx.append(i)

        # print(f"len(eligible_idx) = {len(eligible_idx)}")
        if len(eligible_idx) == 1:
            random_idx = [eligible_idx[0]]
            sample_idx = [eligible_idx[0], eligible_idx[0]] 
        else:
            # Get the selected sample index with the same number of nodes (excluding the first one)
            random_idx = self.rand.choice(len(eligible_idx) - 1, size=1, replace=False)
            sample_idx = [eligible_idx[0]] + [eligible_idx[i+1] for i in random_idx]  # Include the first graph (g0)


        random.shuffle(sample_idx)
        
        ###################################################################
        gs = []
        ns = []
        As = []
        labels = []
        for i in range(len(sample_idx)):
            g = self.dataset[all_sample_list[sample_idx[i]]]
            A = np.array(nx.adjacency_matrix(g).toarray(), dtype=np.float32)
            n = g.number_of_nodes()
            label = self.data_frame_label[self.data_frame_label[self.id_key]==all_sample_list[sample_idx[i]]][self.label_key].values[0]
            labels.append(label)
            As.append(A)
            gs.append(g)
            ns.append(n)

        ret_dict = {'ns': [torch.tensor(x) for x in ns],
                    'As': [torch.tensor(x) for x in As],
                    'id_list': [all_sample_list[i] for i in sample_idx]}

        feats = []
        for i in range(len(sample_idx)):
            n = gs[i].number_of_nodes()
            node_names = list(gs[i].nodes())
            feat = np.stack([np.array(gs[i].nodes()[node_names[j]][self.feature_key], dtype=np.float32) for j in range(n)], axis=-1).T
            feats.append(feat)

        ret_dict['pos_features'] = [torch.tensor(x) for x in feats]
        ret_dict['label'] = torch.tensor(labels[0] == labels[1], dtype=torch.float32)

        return ret_dict
    
    @staticmethod
    def generate_pair(gs, sample_idx, labels, feature_key):
        assert len(gs) == len(sample_idx)
        ns = []
        As = []
        feats = []
        for i in range(len(sample_idx)):
            n = gs[i].number_of_nodes()
            A = np.array(nx.adjacency_matrix(gs[i]).toarray(), dtype=np.float32)
            ns.append(n)
            As.append(A)
            
            node_names = list(gs[i].nodes())
            feat = np.stack([np.array(gs[i].nodes()[node_names[j]][feature_key], dtype=np.float32) for j in range(n)], axis=-1).T
            feats.append(feat)

        ret_dict = {'ns': [torch.tensor(x) for x in ns],
                    'As': [torch.tensor(x) for x in As],
                    'id_list': sample_idx}
        ret_dict['pos_features'] = [torch.tensor(x) for x in feats]
        ret_dict['label'] = torch.tensor(labels[0] == labels[1], dtype=torch.float32)

        return ret_dict



class GraphDataset(Dataset):
    def __init__(self, data_dict, labels):
        self.data = data_dict
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        g = self.data[idx]
        n = self.data[idx].number_of_nodes()
        A = np.array(nx.adjacency_matrix(g).toarray(), dtype=np.float32)
        node_names = list(g.nodes())
        feat = np.stack([np.array(g.nodes()[node_names[j]]['features'], dtype=np.float32) for j in range(n)], axis=-1).T
        ret_dict = {'pos_features': torch.tensor(feat), 
                    'A': torch.tensor(A),
                    'n': torch.tensor(n),
                    'label': torch.tensor(self.labels[idx])}
        return ret_dict


def data_to_cuda(inputs, device="cuda:0"):
    """
    Call cuda() on all tensor elements in inputs
    :param inputs: input list/dictionary
    :return: identical to inputs while all its elements are on cuda
    """
    device = torch.device(device)
    if type(inputs) is list:
        for i, x in enumerate(inputs):
            inputs[i] = data_to_cuda(x)
    elif type(inputs) is tuple:
        inputs = list(inputs)
        for i, x in enumerate(inputs):
            inputs[i] = data_to_cuda(x)
    elif type(inputs) is dict:
        for key in inputs:
            inputs[key] = data_to_cuda(inputs[key])
    elif type(inputs) in [str, int, float, nx.Graph, np.str_]:
        inputs = inputs
    elif type(inputs) in [torch.Tensor]:
        inputs = inputs.to(device)
    elif type(inputs) in [np.ndarray]:
        inputs = torch.tensor(inputs).to(device)
    else:
        raise TypeError('Unknown type of inputs: {}'.format(type(inputs)))
    return inputs


def build_dataloader(dataset, batch_size, num_workers, fix_seed=True, shuffle=False):
    return torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers, 
        collate_fn=collate_fn,
        pin_memory=False, 
        worker_init_fn=worker_init_fix if fix_seed else worker_init_rand
    )


def worker_init_fix(worker_id, seed=1234):
    """
    Init dataloader workers with fixed seed.
    """
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def worker_init_rand(worker_id):
    """
    Init dataloader workers with torch.initial_seed().
    torch.initial_seed() returns different seeds when called from different dataloader threads.
    """
    random.seed(torch.initial_seed())
    np.random.seed(torch.initial_seed() % 2 ** 32)


def collate_fn(data: list):
    """
    Create mini-batch data for training.
    :param data: data dict
    :return: mini-batch
    """
    def pad_tensor(inp):
        assert type(inp[0]) == torch.Tensor
        it = iter(inp)
        t = next(it)
        max_shape = list(t.shape)
        while True:
            try:
                t = next(it)
                for i in range(len(max_shape)):
                    max_shape[i] = int(max(max_shape[i], t.shape[i]))
            except StopIteration:
                break
        max_shape = np.array(max_shape)

        padded_ts = []
        for t in inp:
            pad_pattern = np.zeros(2 * len(max_shape), dtype=np.int64)
            pad_pattern[::-2] = max_shape - np.array(t.shape)
            #pad_pattern = torch.from_numpy(np.asfortranarray(pad_pattern))
            pad_pattern = tuple(pad_pattern.tolist())
            padded_ts.append(F.pad(t, pad_pattern, 'constant', 0))

        return padded_ts

    def stack(inp):
        if type(inp[0]) == list:
            ret = []
            for vs in zip(*inp):
                ret.append(stack(vs))
        elif type(inp[0]) == dict:
            ret = {}
            for kvs in zip(*[x.items() for x in inp]):
                ks, vs = zip(*kvs)
                for k in ks:
                    assert k == ks[0], "Keys mismatch."
                ret[k] = stack(vs)
        elif type(inp[0]) == torch.Tensor:
            new_t = pad_tensor(inp)
            ret = torch.stack(new_t, 0)
        elif type(inp[0]) == np.ndarray:
            new_t = pad_tensor([torch.from_numpy(x) for x in inp])
            ret = torch.stack(new_t, 0)
        # elif type(inp[0]) == pyg.data.Data:
        #     ret = pyg.data.Batch.from_data_list(inp)
        elif type(inp[0]) == str:
            ret = inp
        elif type(inp[0]) == tuple:
            ret = inp
        elif type(inp[0]) == nx.Graph:
            ret = inp
        elif type(inp[0]) == np.str_:
            ret = inp
        else:
            raise ValueError('Cannot handle type {}'.format(type(inp[0])))
        return ret

    ret = stack(data)

    ret['batch_size'] = len(data)

    for v in ret.values():
        if type(v) is list:
            ret['num_graphs'] = len(v)
            break

    return ret

