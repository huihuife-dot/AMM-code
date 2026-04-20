import torch
import numpy as np
from script.normalization import StandardScaler
import pickle
import os
# from script.TimeFeature import build_time_embedding
from datetime import datetime, timedelta
import json
import random
from script.TimeFeature import build_daily_yearly_time_embedding
        

def load_dataset(data_dir, normalize, batch_size, args, if_time_embedding=False):
    """
    train: (1188, 4, 80, 2), time: (1188, 4)
    """
    data = {}
    for category in ["train", "val", "test"]:
        cat_data = load_pickle(os.path.join(data_dir, category + '.pkl'))
        data['x_' + category] = cat_data['x']
        data['xtime_' + category] = cat_data['xtime']
        data['y_' + category] = cat_data['y']
        data['ytime_' + category] = cat_data['ytime']
    

        
        
    for category in ["train", "val", "test"]:
    
        data['xtime_' + category] = build_daily_yearly_time_embedding(data['xtime_' + category])
        data['ytime_' + category] = build_daily_yearly_time_embedding(data['ytime_' + category])
    

    # dataloader

    # if if_time_embedding:
    data["train_loader"] = Dataloader((data['x_train'], data['xtime_train']), (data['y_train'], data['ytime_train']), 
                            batch_size, shuffle=True, if_time_embedding=True, data=args.data)
    data["val_loader"] = Dataloader((data['x_val'], data['xtime_val']), (data['y_val'], data['ytime_val']),
                            batch_size, shuffle=False, if_time_embedding=True)
    data["test_loader"] = Dataloader((data['x_test'], data['xtime_test']), (data['y_test'], data['ytime_test']),
                            batch_size, shuffle=False, if_time_embedding=True)
    return data


class Dataloader():
    '''
    get the dataloader for the input of every iter.
    '''
    def __init__(self, X, Y, batch_size, shuffle=False, pad_with_last_sample=True, if_time_embedding=False, od_flag=False, constra_time=False, data="SH"):
        self.batch_size = batch_size
        # self.if_time_embedding = if_time_embedding
        self.data = data

        # self.constra_time = constra_time
        self.current_ind = 0
        if pad_with_last_sample:
            num_padding = (batch_size - (len(X) % batch_size)) % batch_size
            # if if_time_embedding:
            X, xtime = X
            Y, ytime = Y
            xtime_padding = np.repeat(xtime[-1:], num_padding, axis=0)
            ytime_padding = np.repeat(ytime[-1:], num_padding, axis=0)
            xtime = np.concatenate([xtime, xtime_padding], axis=0)
            ytime = np.concatenate([ytime, ytime_padding], axis=0)

            x_padding = np.repeat(X[-1:], num_padding, axis=0)
            y_padding = np.repeat(Y[-1:], num_padding, axis=0)
            X = np.concatenate([X, x_padding], axis=0)
            Y = np.concatenate([Y, y_padding], axis=0)

        self.size = len(X)
        self.num_batch = int(self.size // self.batch_size)
        self.X = X
        self.Y = Y
        
        # if if_time_embedding:
        self.xtime = xtime
        self.ytime = ytime

    def shuffle(self):
        permutation = np.random.permutation(self.size)
        self.X, self.Y = self.X[permutation], self.Y[permutation]

        # if self.if_time_embedding:
        self.xtime, self.ytime = self.xtime[permutation], self.ytime[permutation]
        
      

    def gen_iterator(self):
        self.current_ind = 0
        def _wrapper_():
            while self.current_ind < self.num_batch:
                start_ind = self.batch_size * self.current_ind
                end_ind = min(self.size, self.batch_size * (self.current_ind + 1))
                x_i = self.X[start_ind: end_ind, ...]
                y_i = self.Y[start_ind: end_ind, ...]

                cuda = True if torch.cuda.is_available() else False
                TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
                TensorLong = torch.cuda.LongTensor if cuda else torch.LongTensor
                x_i, y_i = TensorFloat(x_i), TensorFloat(y_i)
             
              
                # if self.if_time_embedding:
                xtime_i = self.xtime[start_ind: end_ind, ...]
                ytime_i = self.ytime[start_ind: end_ind, ...]
                xtime_i, ytime_i = TensorFloat(xtime_i), TensorFloat(ytime_i)
                yield(x_i, xtime_i, y_i, ytime_i)
                # else:
                #     yield (x_i, y_i)

                self.current_ind += 1
        return _wrapper_()


def load_pickle(pickle_file):
    try:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print('Unable to load data ', pickle_file, ':', e)
        raise
    return pickle_data


# class Graph_loader(object):
#     def __init__(self, num_stat, triples, n_neighbor=6):
#         super(Graph_loader, self).__init__()
#         self.num_stat = num_stat
#         self.n_neighbor = n_neighbor
#         self.triples = load_pickle(triples)

#         self._consKG_()

#     def _consKG_(self):
#         self.kg = {}
#         for e in self.triples:
#             h, r, t = e[0], e[1], e[2]
#             if h in self.kg:
#                 self.kg[h].append((r,t))
#             else:
#                 self.kg[h] = [(r,t)]

#     def _genA_(self):
#         """
#         generater adjacent matrix by sampling
#         adj_ent[h_idx] = [t1, t2, t3, ....] resample, it's bad.
#         """
#         self.adj_ent = torch.empty(self.num_stat, self.n_neighbor, dtype=torch.long)
#         self.adj_rel = torch.empty(self.num_stat, self.n_neighbor, dtype=torch.long)

#         for e in self.kg:
#             if len(self.kg[e]) >= self.n_neighbor:
#                 neighbors = random.sample(self.kg[e], self.n_neighbor)
#             else:
#                 neighbors = random.choices(self.kg[e], k=self.n_neighbor)
            
#             self.adj_ent[e] = torch.LongTensor([t for _, t in neighbors])
#             self.adj_rel[e] = torch.LongTensor([r for r, _ in neighbors])


def build_constrative_sample(xtime, ytime, batch_size, data):
    samples, samples_index = [], []

    for i in range(xtime.shape[0] // batch_size):
        start_ind = batch_size * i
        end_ind = min(xtime.shape[0], batch_size * (i + 1))
        x, y = xtime[start_ind:end_ind, ...], ytime[start_ind:end_ind, ...] # [B,4], [B,4]
        xy = np.concatenate((x,y),axis=1)
        
        # 根据编解码的长度，确定一个number值
        if data in ["taxi", "bike"]:
            number = 23 # 12+12-1
        else:
            number = 7
        # get anchor
        anchor_index = np.random.randint(low=0, high=number, size=(batch_size))
        anchor = xy[[j for j in range(batch_size)], anchor_index].reshape(-1,1) # [B, 1]

        # get adjacent dependens on anchor_idx
        if number == 7:
            adj = [-2, -1, 1, 2] # relative
        else:
            adj = [-2, -1, 1, 2]
        adjacent_index = np.random.choice(adj, (batch_size)) + anchor_index
        adjacent_index[adjacent_index < 0] += np.random.randint(low=1, high=2, size=1)[0]
        adjacent_index[adjacent_index > number] -= np.random.randint(low=1, high=2, size=1)[0]
        adjacent_index[adjacent_index < 0] = 0
        adjacent_index[adjacent_index > number] = number
        anchor_adj = xy[[j for j in range(batch_size)], adjacent_index].reshape(-1,1)

        # get distant dependes on anchor_idx
        if number == 7:
            dis = [-4, -3, 3, 4]
        else:
            dis = [-4, -3, 3, 4]
        # add or minus the large index value
        dist_index = np.random.choice(dis, (batch_size)) + anchor_index
        if number == 7:
            dist_index[dist_index < 0] += np.random.randint(low=5, high=7, size=1)[0] # 5 and 7, number
            dist_index[dist_index > number] -= np.random.randint(low=5, high=7, size=1)[0]
        else:
            dist_index[dist_index < 0] += np.random.randint(low=19, high=22, size=1)[0] # 5 and 7, number
            dist_index[dist_index > number] -= np.random.randint(low=19, high=22, size=1)[0]
        dist_index[dist_index < 0] = 0
        dist_index[dist_index > number] = number
        anchor_dis = xy[[j for j in range(batch_size)], dist_index].reshape(-1, 1)

        # get another batch sample
        _ = []
        for i in range(batch_size):
            _.append(np.random.choice(np.delete(xy, i, axis=0).flatten(), 1)[0])
        anchor_bat = np.array(_).reshape(batch_size, 1)

        samples.append(np.concatenate((anchor, anchor_adj, anchor_dis, anchor_bat), -1))
        # anchor_index = anchor_index.reshape(batch_size, 1)
        # adjacent_index = adjacent_index.reshape(batch_size, 1)
        # dist_index = dist_index.reshape(batch_size,1)   


    return np.array(samples)


def load_dataset_dynamic(raw_data_path, predict_hours, normalize, batch_size, args, if_time_embedding=False):
    """
    Dynamically generate dataset from raw data without saving to disk.

    Args:
        raw_data_path: path to raw dataset pkl (e.g., dataset.pkl)
        predict_hours: prediction time steps (hours)
        normalize: normalization method (unused in this implementation, kept for compatibility)
        batch_size: batch size for dataloaders
        args: arguments object
        if_time_embedding: whether to use time embedding (default: False)

    Returns:
        dict: Same structure as load_dataset()
    """
    # Import the dynamic dataset generator
    try:
        # Add parent directory to sys.path to import change_pkl
        import sys
        import os
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, current_dir)
        from change_pkl import generate_dataset_in_memory
    except ImportError as e:
        print(f"[ERROR] Failed to import generate_dataset_in_memory: {e}")
        raise

    # Generate dataset in memory
    data_dict = generate_dataset_in_memory(raw_data_path, predict_hours)

    # Apply time embedding if needed
    for category in ["train", "val", "test"]:
        data_dict[f'xtime_{category}'] = build_daily_yearly_time_embedding(data_dict[f'xtime_{category}'])
        data_dict[f'ytime_{category}'] = build_daily_yearly_time_embedding(data_dict[f'ytime_{category}'])

    # Create dataloaders
    data_dict["train_loader"] = Dataloader(
        (data_dict['x_train'], data_dict['xtime_train']),
        (data_dict['y_train'], data_dict['ytime_train']),
        batch_size, shuffle=True, if_time_embedding=True, data=args.data
    )
    data_dict["val_loader"] = Dataloader(
        (data_dict['x_val'], data_dict['xtime_val']),
        (data_dict['y_val'], data_dict['ytime_val']),
        batch_size, shuffle=False, if_time_embedding=True
    )
    data_dict["test_loader"] = Dataloader(
        (data_dict['x_test'], data_dict['xtime_test']),
        (data_dict['y_test'], data_dict['ytime_test']),
        batch_size, shuffle=False, if_time_embedding=True
    )

    print(f"[INFO] Dynamically generated dataset for {predict_hours}h prediction")
    print(f"[INFO] Train samples: {data_dict['x_train'].shape[0]}, "
          f"Val samples: {data_dict['x_val'].shape[0]}, "
          f"Test samples: {data_dict['x_test'].shape[0]}")

    return data_dict





