import torch
import pandas as pd
from torch.utils.data import Dataset

class MIMICWSENSITIVE(Dataset):
    def __init__(self, data_path: str, sensitive_col: str, train: bool = True, transform=None):
        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform
        self.sensitive_col = sensitive_col
        print('sensitive col: ', sensitive_col)

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        sample = self.data_df.iloc[idx]

        img_path = sample["tensor_path"]
        label = sample["Y"]
        dicom_id = sample["dicom_id"]
        sensitive = sample[self.sensitive_col]

        image = torch.load(img_path)
        if self.transform is not None:
            image = self.transform(image)

        return image, int(label), int(sensitive), dicom_id
