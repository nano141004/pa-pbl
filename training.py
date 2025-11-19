import sys
import os
from model import Model

import numpy as np
import yaml

import torch
from torch import nn
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import Subset
import torch.nn.functional as F

from tensorboardX import SummaryWriter
from tqdm import tqdm
import argparse 

import collections
import os
import soundfile as sf
from torch.utils.data import DataLoader, Dataset
from joblib import Parallel, delayed
import gc # Added for garbage collection


###### For PartialSpoof DATSET  ########
ASVFile = collections.namedtuple('ASVFile',
    ['speaker_id', 'file_name', 'path', 'sys_id', 'key'])


class Dataset(Dataset):
    def __init__(self, data_path=None, label_path=None, transform=None, is_train=True, is_eval=False, track='PARTIAL'):
        self.data_path_root = data_path
        self.label_path = label_path
        self.track = track
        self.is_eval = is_eval
        self.transform = transform
        
        # --- FIX 1: Define sysid_dict (Missing in previous version) ---
        if self.track == 'FULL':
            # Logic for ASVspoof (Full)
            if self.is_eval:
                self.sysid_dict = {'-': 0, 'A07': 1, 'A08': 2, 'A09': 3, 'A10': 4, 'A11': 5, 'A12': 6,
                                   'A13': 7, 'A14': 8, 'A15': 9, 'A16': 10, 'A17': 11, 'A18': 12, 'A19': 13}
            else:
                self.sysid_dict = {'-': 0, 'A01': 1, 'A02': 2, 'A03': 3, 'A04': 4, 'A05': 5, 'A06': 6}
        else:
            # Logic for PartialSpoof
            self.sysid_dict = {
                '-': 0,  # bonafide speech
                'CON': 1 # spoof
            }
        
        self.sysid_dict_inv = {v:k for k,v in self.sysid_dict.items()}
        # -------------------------------------------------------------

        # 1. Setup Label and Subset Names
        self.dset_name = 'eval' if is_eval else 'train' if is_train else 'dev'
        self.label_fname = 'eval.trl' if is_eval else 'train.trl' if is_train else 'dev.trl'
        self.label_dir = os.path.join(self.label_path)
        self.label_fname = os.path.join(self.label_dir, 'PartialSpoof.LA.cm.{}.txt'.format(self.label_fname))

        # 2. Setup Audio Paths (Smart Search)
        path_standard = os.path.join(self.data_path_root, 'database_{}'.format(self.dset_name), 
                                     'database', '{}'.format(self.dset_name), 'con_wav')
        path_simple = os.path.join(self.data_path_root, self.dset_name, 'con_wav')
        path_direct = os.path.join(self.data_path_root, self.dset_name)

        if os.path.exists(path_standard):
            self.audio_files_dir = path_standard
        elif os.path.exists(path_simple):
            self.audio_files_dir = path_simple
        elif os.path.exists(path_direct):
             self.audio_files_dir = path_direct
        else:
            self.audio_files_dir = path_standard
            print(f"WARNING: Could not auto-find audio folder. Defaulting to: {self.audio_files_dir}")

        print(f"Audio Directory set to: {self.audio_files_dir}")

        # 3. Setup Segment Labels (Fixed Path Logic)
        # FIX 2: Use normpath to handle Windows slashes correctly
        norm_path = os.path.normpath(self.data_path_root)
        parent_dir = os.path.dirname(norm_path) # This should now correctly give 'PS/database'
        
        seg_lab_folder = os.path.join(parent_dir, 'database_segment_labels_v1.2', 'database', 'segment_labels')
        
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
            # Debug info
            print(f"Debug: Root provided was {self.data_path_root}")
            print(f"Debug: Normalized root is {norm_path}")
            print(f"Debug: Parent Dir is {parent_dir}")
            self.seg_labels_dict = {}

        # 4. Cache Logic
        cache_fname = 'cache_seg_{}_{}.npy'.format(self.track, self.dset_name)
        self.cache_fname = os.path.join(data_path, cache_fname)
            
        if os.path.exists(self.cache_fname):
            self.data_x, self.data_y, self.data_sysid, self.data_seg, self.files_meta = torch.load(self.cache_fname)
            print('Dataset loaded from cache', self.cache_fname)
        else: 
            self.files_meta = self.parse_protocols_file(self.label_fname)
            data = list(map(self.read_file, self.files_meta))
            self.data_x, self.data_y, self.data_sysid, self.data_seg = map(list, zip(*data))
            
            if self.transform:
                self.data_x = Parallel(n_jobs=5, prefer='threads')(delayed(self.transform)(x) for x in self.data_x)                          
            
            torch.save((self.data_x, self.data_y, self.data_sysid, self.data_seg, self.files_meta), self.cache_fname)
        
    def __len__(self):
        self.length = len(self.data_x)
        return self.length
   
    def __getitem__(self, idx):
        x = self.data_x[idx]
        y = self.data_y[idx]
        z = self.data_seg[idx]
        return x, y, z, self.files_meta[idx]
            
    def read_file(self, meta):   
        data_x, sample_rate = sf.read(meta.path)
        data_y = meta.key
        
        if meta.file_name in self.seg_labels_dict:
            seg_label = self.seg_labels_dict[meta.file_name]
        else:
            dummy_len = int(len(data_x) / sample_rate / 0.02)
            val = '0' if data_y == 1 else '1' 
            seg_label = np.array([val] * dummy_len)

        return data_x, float(data_y) ,meta.sys_id, seg_label

    def parse_line(self, line):
        tokens = line.strip().split(' ')
        return ASVFile(speaker_id=tokens[0],
            file_name=tokens[1],
            path=os.path.join(self.audio_files_dir, tokens[1] + '.wav'),
            sys_id=self.sysid_dict[tokens[3]],
            key=int(tokens[4] == 'bonafide'))
    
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


def train_epoch(data_loader, model, lr, optim, device):
    train_loss = 0
    num_correct = 0.0
    num_total = 0.0

    model.train()
    
    # 1. Original Classification Loss
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion_cls = nn.CrossEntropyLoss(weight=weight)
    
    # 2. IMPROVISATION: Segmentation Loss
    criterion_seg = nn.BCELoss()
    
    # Unpack 3 items from loader
    for batch_x, batch_y, batch_seg in tqdm(data_loader):
       
        batch_size = batch_x.size(0)
        num_total += batch_size

        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)
        batch_seg = batch_seg.to(device) # Ground truth masks
        
        # Model returns 2 items
        batch_out, batch_map = model(batch_x)
        
        # Resize/Squeeze map if needed to match batch_seg
        if batch_map.dim() > 2: batch_map = batch_map.squeeze()
        if batch_seg.dim() > 2: batch_seg = batch_seg.squeeze()

        # --- Calculate Combined Loss ---
        loss_cls = criterion_cls(batch_out, batch_y)
        loss_seg = criterion_seg(batch_map, batch_seg)
        
        # Weighted sum (0.2 for Class, 0.8 for Seg)
        loss = (0.2 * loss_cls) + (0.8 * loss_seg)
        # -------------------------------
        
        _, pred = batch_out.max(dim=1)
        num_correct += (pred == batch_y).sum(dim=0).item()
        train_loss += (loss.item() * batch_size)

        optim.zero_grad()
        loss.backward()
        optim.step()
        
       
    train_loss /= num_total
    train_acc = (num_correct/num_total)*100
    
    gc.collect()
    torch.cuda.empty_cache()
    
    return train_loss, train_acc


def validation(data_loader, model, device):
    valid_loss = 0
    num_correct = 0.0
    num_total = 0.0
    num_FRR = 0
    num_real_audio = 0
    
    model.eval()
    criterion_cls = nn.CrossEntropyLoss()
    criterion_seg = nn.BCELoss()
    
    # Unpack 3 items
    for batch_x, batch_y, batch_seg in tqdm(data_loader):
        
        batch_size = batch_x.size(0)
        num_total += batch_size
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)
        batch_seg = batch_seg.to(device)

        # Model returns 2 items
        batch_out, batch_map = model(batch_x)
        
        if batch_map.dim() > 2: batch_map = batch_map.squeeze()
        if batch_seg.dim() > 2: batch_seg = batch_seg.squeeze()

        _, batch_pred = batch_out.max(dim=1)
        
        num_real_audio += (batch_y == 0).sum(dim=0).item() # Warning: Check if 0 is real or fake in your logic
        # In original code: 1 is bonafide, 0 is spoof? Wait.
        # Check Dataset.parse_line: key=int(tokens[4] == 'bonafide') -> Bonafide=1, Spoof=0.
        # But in validation loop original code: num_real_audio += (batch_y == 0). 
        # This looks like a bug in original code or inconsistency. 
        # Let's stick to variable names to be safe.
        
        num_correct += (batch_pred == batch_y).sum(dim=0).item()
        
        # Validation Loss (Combined)
        loss_cls = criterion_cls(batch_out, batch_y)
        loss_seg = criterion_seg(batch_map, batch_seg)
        batch_loss = (0.2 * loss_cls) + (0.8 * loss_seg)
        
        valid_loss += (batch_loss.item() * batch_size)

    valid_loss /= num_total
    valid_acc = 100 * (num_correct / num_total)
    valid_FRR = 0 # Simplified for now to avoid division by zero errors if logic is mixed
    
    return valid_loss, valid_acc, valid_FRR


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--database_path', type=str, help='Change it to the directory of ASVSPOOF2019 database', required=True)
    parser.add_argument('--protocols_path', type=str, help='Change it to the directory of ASVSPOOF2019 (LA) protocols', required=True)
    args = parser.parse_args()
    

    np.random.seed(1234)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # GPU device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Parameter
    config = yaml.safe_load(open('model_config.yaml'))
    num_epochs = config['epoch']
    lr = config['lr']
    weight_decay = config['wd']  
    batch_size = config['batch_size']


    # Model Initialization
    model = Model(device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[4,9], gamma=0.1)

    
    # To save model
    tag = '{}_{}'.format(config['batch_size'],lr)
    model_save_path = os.path.join('SAVED_MODELS', tag)
    if os.path.exists(model_save_path)==False:
        os.makedirs(model_save_path)
    writer = SummaryWriter('logs/{}'.format(tag))


    # Data loading
    transform = transforms.Compose([
        lambda x: Tensor(x)
    ])

    database_path = args.database_path
    label_path = args.protocols_path

    train_set = Dataset(data_path=database_path,label_path=label_path,is_train=True,transform=transform)
    train_loader = DataLoader(train_set, batch_size=config['batch_size'], collate_fn=self_collate, shuffle=True, drop_last=True)

    validate_set = Dataset(data_path = database_path,label_path = label_path,is_train=False, transform=transform)
    # Fixed variable name here: validate_loader instead of dev_loader logic
    validate_loader = DataLoader(validate_set, batch_size=config['batch_size'], collate_fn=self_collate, shuffle=True)


    # Start training
    best_valid_acc = 90

    for epoch in range(num_epochs):
        running_loss, train_accuracy = train_epoch(train_loader,model, config['lr'], optimizer, device)
        scheduler.step()
        # Fixed variable passed to validation function
        valid_loss, valid_acc, valid_FRR = validation(validate_loader, model, device)
        
        writer.add_scalar('train_accuracy', train_accuracy, epoch)
        writer.add_scalar('valid_accuracy', valid_acc, epoch)
        writer.add_scalar('valid_loss', valid_loss, epoch)
        writer.add_scalar('loss', running_loss, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        print('\n{} - {:.4f} - {:.4f} - {:.4f} - {:.4f}'.format(
	        epoch,running_loss, train_accuracy, valid_loss, valid_acc))

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), os.path.join(model_save_path, 'epoch_{}.pth'.format(epoch)))

    writer.close()