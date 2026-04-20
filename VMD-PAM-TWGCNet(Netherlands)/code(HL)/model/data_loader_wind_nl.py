from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import numpy as np
from model.dataset_wind_nl import dataset_wind_nl
from torch.utils.data import Subset







def get_train_valid_loader(dataset_path, inputTimesteps, predictTimestep):
    train_val_dataset = dataset_wind_nl(dataset_path=dataset_path, inputTimesteps=inputTimesteps, predictTimestep=predictTimestep, train=True)

    num_train = len(train_val_dataset)
    split = int(np.floor(0.9 * num_train))

    # Split in chronological order
    train_dataset = Subset(train_val_dataset, list(range(split)))
    valid_dataset = Subset(train_val_dataset, list(range(split, num_train)))

    # Load in sequence (random sampler is no longer used)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False)

    return train_loader, valid_loader



def get_test_loader(dataset_path, inputTimesteps, predictTimestep):
    test_dataset = dataset_wind_nl(
        dataset_path=dataset_path, inputTimesteps=inputTimesteps, predictTimestep=predictTimestep, train=False	
    )

    data_loader = DataLoader(test_dataset, batch_size=1,shuffle=False)

    return data_loader