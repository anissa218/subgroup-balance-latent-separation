import torch
import pandas as pd

class MNISTCOLOUR(torch.utils.data.Dataset):
    """MIMIC dataset class.
    """
    def __init__(self, data_path: str, path_to_images : str, train: bool = True, transform=None):
        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform
        self.images = torch.load(path_to_images)

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self,idx):
        sample = self.data_df.iloc[idx]
        label = sample['Y']
        image_idx = sample['image_index']

        image = self.images[image_idx].to(torch.float32) / 255.0 # goes from int to float between 0 and 1
        if self.transform:
            image = self.transform(image)

        return image, label, image_idx
