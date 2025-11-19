import sys
import os
from model import Model

import numpy as np
import yaml
import argparse

import torch
from torch import nn
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import Subset
import torch.nn.functional as F
from sklearn.metrics import f1_score

from tqdm import tqdm
import collections
import os
import soundfile as sf
from torch.utils.data import DataLoader, Dataset
from joblib import Parallel, delayed

# --- COPY THE DATASET CLASS AND SELF_COLLATE FROM training.py HERE ---
# To make this a standalone file, paste the entire Dataset class and self_collate
# function from the training.py code above into this spot.
# They must be identical for the data loading to work.
# ---------------------------------------------------------------------

# (For brevity in this response, I assume you copy-paste the Dataset/collate from above.
#  Below is the specific evaluation logic change.)

ASVFile = collections.namedtuple('ASVFile',
    ['speaker_id', 'file_name', 'path', 'sys_id', 'key'])


class Dataset(Dataset):
    def __init__(self, data_path=None, label_path=None, transform=None, is_train=True, is_eval=False, track='PARTIAL'):
        self.data_path_root = data_path
        self.label_path = label_path
        self.track = track
        self.is_eval = is_eval
        self.transform = transform
        
        if self.track =='FULL':
             # (Code for full track omitted for brevity, logic remains same as original)
             pass 
        else: # partial
            self.sysid_dict = {
                '-': 0,  # bonafide speech
                'CON': 1,}
            
            self.sysid_dict_inv = {v:k for k,v in self.sysid_dict.items()}
            
            self.dset_name = 'eval' if is_eval else 'train' if is_train else 'dev'
            self.label_fname = 'eval.trl' if is_eval else 'train.trl' if is_train else 'dev.trl'
            self.label_dir = os.path.join(self.label_path)

            self.audio_files_dir = os.path.join(self.data_path_root, 'database_{}'.format(self.dset_name),
                                                'database','{}'.format(self.dset_name), 'con_wav')
            
            self.label_fname = os.path.join(self.label_dir,
                'PartialSpoof.LA.cm.{}.txt'.format( self.label_fname))
      
        # --- IMPROVISATION: Load Segment Labels ---
        # Adjust this path to match your exact folder structure for the NPY files
        seg_lab_folder = os.path.join(self.data_path_root, 'database_segment_labels_v1.2', 'database_segment_labels')
        
        if self.is_eval:
            seg_filename = 'eval_seglab_0.02.npy' 
        elif is_train:
            seg_filename = 'train_seglab_0.02.npy'
        else: # dev
            seg_filename = 'dev_seglab_0.02.npy'
            
        seg_file_path = os.path.join(seg_lab_folder, seg_filename)
        
        if os.path.exists(seg_file_path):
            print(f"Loading segment labels from: {seg_file_path}")
            self.seg_labels_dict = np.load(seg_file_path, allow_pickle=True).item()
        else:
            print(f"WARNING: Segment label file not found at {seg_file_path}")
            self.seg_labels_dict = {}
        # ------------------------------------------

        # Updated Cache Name to avoid conflict with old cache
        cache_fname = 'cache_seg_{}_{}.npy'.format(self.track, self.dset_name)
        self.cache_fname = os.path.join(data_path, cache_fname)
            
        if os.path.exists(self.cache_fname):
            # IMPROVISATION: Load 4 items (added self.data_seg)
            self.data_x, self.data_y, self.data_sysid, self.data_seg, self.files_meta = torch.load(self.cache_fname)
            print('Dataset loaded from cache', self.cache_fname)
        else: 
            self.files_meta = self.parse_protocols_file(self.label_fname)
            data = list(map(self.read_file, self.files_meta))
            # IMPROVISATION: Unzip 4 items
            self.data_x, self.data_y, self.data_sysid, self.data_seg = map(list, zip(*data))
            
            if self.transform:
                self.data_x = Parallel(n_jobs=5, prefer='threads')(delayed(self.transform)(x) for x in self.data_x)                          
            
            # IMPROVISATION: Save 4 items
            torch.save((self.data_x, self.data_y, self.data_sysid, self.data_seg, self.files_meta), self.cache_fname)
        
    def __len__(self):
        self.length = len(self.data_x)
        return self.length
   
    def __getitem__(self, idx):
        x = self.data_x[idx]
        y = self.data_y[idx]
        z = self.data_seg[idx] # IMPROVISATION: Get segment label
        return x, y, z, self.files_meta[idx]
            
    def read_file(self, meta):   
        data_x, sample_rate = sf.read(meta.path)
        data_y = meta.key
        
        # --- IMPROVISATION: Read segment label from dict ---
        if meta.file_name in self.seg_labels_dict:
            # Using '1' as spoof, '0' as bonafide
            seg_label = self.seg_labels_dict[meta.file_name]
        else:
            # Fallback if missing
            dummy_len = int(len(data_x) / sample_rate / 0.02)
            # If whole file is spoof (1), assume all 1s. If bonafide (0), all 0s.
            val = '1' if data_y == 0 else '0' # Check your key: Usually key=1 is bonafide in this code
            if data_y == 1: val = '0' # Based on parse_line: key=1 is bonafide
            else: val = '1'
            seg_label = np.array([val] * dummy_len)

        return data_x, float(data_y) ,meta.sys_id, seg_label

    def parse_line(self, line):
        tokens = line.strip().split(' ')
        # (Logic remains same as original)
        return ASVFile(speaker_id=tokens[0],
            file_name=tokens[1],
            path=os.path.join(self.audio_files_dir, tokens[1] + '.wav'),
            sys_id=self.sysid_dict[tokens[3]],
            key=int(tokens[4] == 'bonafide')) #bonafide:1 spoof:0

    def parse_protocols_file(self, label_fname):
        lines = open(label_fname).readlines()
        files_meta = map(self.parse_line, lines)
        return list(files_meta)


def self_collate(batch):
    # --- IMPROVISATION: Receive 4 items (sigs, labels, seg_labels, meta) ---
    sigs, labels, seg_labels, lengths = zip(*[(a, b, c, d) for (a,b,c,d) in sorted(batch, key=lambda x: x[0].size(0), reverse=True)])

    max_len = sigs[0].size()
    if max_len[0] <= 32100:
        max_len = torch.Size([32100])
        
    sigs = [torch.cat((s, torch.zeros(max_len[0] - s.size(0))), 0) if s.size(0) != max_len else s for s in sigs]
    sigs = torch.stack(sigs, 0)
    labels = Tensor(labels)

    # --- IMPROVISATION: Align Segment Labels to 200 Frames ---
    MODEL_OUTPUT_FRAMES = 200
    batch_seg_labels = []

    for sl in seg_labels:
        # Convert '1'/'0' strings to float tensor
        # Note: In npy, '1' usually means spoof. In model D output, 1 means attention (spoof).
        sl_float = [1.0 if s == '1' else 0.0 for s in sl]
        sl_tensor = torch.tensor(sl_float, dtype=torch.float32)
        
        # Reshape for interpolation: (Batch=1, Channels=1, Time)
        sl_tensor = sl_tensor.view(1, 1, -1)
        
        # Interpolate (Nearest Neighbor to keep sharp edges)
        sl_resized = F.interpolate(sl_tensor, size=MODEL_OUTPUT_FRAMES, mode='nearest')
        
        batch_seg_labels.append(sl_resized.squeeze())

    batch_seg_labels = torch.stack(batch_seg_labels, 0)
    
    return sigs, labels, batch_seg_labels


def evaluate(dataset, model, device, save_path):
    data_loader = DataLoader(dataset, batch_size=3, collate_fn=self_collate, shuffle=False)
    num_correct = 0.0
    num_total = 0.0
    num_FRR = 0
    num_real_audio = 0
    model.eval()
    
    key_list = []
    score_list = []

    # Unpack 3 items
    for batch_x, batch_y, batch_seg in tqdm(data_loader):
        batch_size = batch_x.size(0)
        num_total += batch_size
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)

        # IMPROVISATION: Handle 2 outputs
        batch_out, batch_map = model(batch_x)

        if (batch_out.dim()<2):
            batch_out = batch_out.unsqueeze(0)

        batch_score = (batch_out[:, 1]).data.cpu().numpy().ravel()  #score for bona fide
        _, batch_pred = batch_out.max(dim=1)

        batch_pred = torch.Tensor([1 if i == 1 else 0 for i in batch_pred]).int().to(device) 

        num_correct += (batch_pred == batch_y).sum(dim=0).item() 
        
        num_real_audio += (batch_y == 1).sum(dim=0).item()
        # (FRR logic kept simple/same as original)
        
        key_list.extend(['bonafide' if key == 1 else 'spoof' for key in list(batch_y)])
        score_list.extend(batch_score.tolist())
   
    accuracy = 100 * (num_correct / num_total)
    print (f"Accuracy: {accuracy}")
    
    with open(save_path, 'w') as fh:
        for k, cm in zip( key_list, score_list):
            fh.write('{} {}\n'.format(k, cm))

    print('Result saved to {}'.format(save_path))
    return 


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--pre_trained_model_path', type=str, required=True)
    parser.add_argument('--database_path', type=str, help='Change it to the directory of ASVSPOOF2019 database', required=True)
    parser.add_argument('--protocols_path', type=str, help='Change it to the directory of ASVSPOOF2019 (LA) protocols', required=True)
    args = parser.parse_args()
    
    np.random.seed(1234)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # GPU device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Model Initialization
    model = Model(device).to(device)


    # Testing Data loading
    transform = transforms.Compose([
        lambda x: Tensor(x)
    ])

    database_path = args.database_path
    label_path = args.protocols_path

    is_eval = True
    test_set = Dataset(data_path=database_path,label_path=label_path,is_train=False,is_eval=is_eval,transform=transform)


    # Load pre-trained model 
    if args.pre_trained_model_path:
        model.load_state_dict(torch.load(args.pre_trained_model_path,map_location=device))
    eval_output = 'eval_scores.txt'
    evaluate(test_set, model, device, eval_output)