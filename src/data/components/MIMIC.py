import torch
import pandas as pd
from PIL import Image

class MIMIC(torch.utils.data.Dataset):
    """MIMIC dataset class.
    """
    def __init__(self, data_path: str, train: bool = True, transform=None):
        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self,idx):
        sample = self.data_df.iloc[idx]
        img_path = sample['tensor_path']
        label = sample['Y']
        dicom_id = sample['dicom_id']

        image = torch.load(img_path)
        image = self.transform(image)

        return image, label, dicom_id
