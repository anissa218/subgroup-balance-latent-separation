import torch
import pandas as pd

# class FMMIMIC(torch.utils.data.Dataset):
#     """Loads all foundation model embeddings into memory at init for fast access."""
#     def __init__(self, data_path: str, train: bool = True, transform=None):
#         self.data_df = pd.read_csv(data_path)
#         self.train = train
#         self.transform = transform

#         # Load all embeddings once
#         self.embeddings = []
#         for path in self.data_df['embed_path']:
#             emb = torch.load(path).to(torch.float32)
#             self.embeddings.append(emb)
#         self.embeddings = torch.stack(self.embeddings)  # shape [N, 1024]

#         # Load labels as tensor
#         self.labels = torch.tensor(self.data_df['Y'].values, dtype=torch.float32)

#     def __len__(self):
#         return len(self.data_df)

#     def __getitem__(self, idx):
#         embed = self.embeddings[idx]
#         label = self.labels[idx]

#         if self.transform is not None:
#             embed = self.transform(embed)

#         dicom_id = self.data_df.iloc[idx]['dicom_id']

#         return embed, label, dicom_id

class FMMIMIC(torch.utils.data.Dataset):
    """Loads all foundation model embeddings into memory at init for fast access."""
    def __init__(self, data_path: str, train: bool = True, transform=None):
        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform

        # Load all embeddings once
        # self.embeddings = []
        # for path in self.data_df['embed_path']:
        #     emb = torch.load(path).to(torch.float32)
        #     self.embeddings.append(emb)
        # self.embeddings = torch.stack(self.embeddings)  # shape [N, 1024]

        # # Load labels as tensor
        # self.labels = torch.tensor(self.data_df['Y'].values, dtype=torch.float32)

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        sample = self.data_df.iloc[idx]
        embed = torch.load(sample['embed_path']).to(torch.float32)

        label = sample['Y']

        if self.transform is not None:
            embed = self.transform(embed)

        dicom_id = self.data_df.iloc[idx]['dicom_id']

        return embed, label, dicom_id