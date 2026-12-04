import random

import torch
from PIL import Image
from torch.utils.data import Dataset
import pandas as pd


class MIMICRaw(Dataset):
    """MIMIC dataset that loads raw JPEG images and processes them with a HuggingFace processor.

    Unlike the MIMIC dataset (which loads pre-computed .pt tensors), this class reads
    the original JPEG files from the `path` column so that fine-tuned vision encoders
    can be trained end-to-end.
    """

    def __init__(self, data_path: str, processor, train: bool = True):
        self.data_df = pd.read_csv(data_path)
        self.processor = processor
        self.train = train

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        sample = self.data_df.iloc[idx]
        img_path = sample["path"]
        label = int(sample["Y"])
        dicom_id = str(sample["dicom_id"])

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"WARNING: failed to load {img_path}: {e}")
            image = Image.new("RGB", (512, 512), 0)

        if self.train and random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)  # [3, H, W]

        return pixel_values, label, dicom_id
