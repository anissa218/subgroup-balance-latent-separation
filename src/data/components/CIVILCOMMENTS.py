import torch
import pandas as pd
from transformers import BertTokenizer

class CIVILCOMMENTS(torch.utils.data.Dataset):
    """CIVILCOMMENTS dataset class.
    """
    def __init__(self, data_path: str, train: bool = True, transform=None):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self,idx):
        sample = self.data_df.iloc[idx]
        text = sample['comment_text']
        label = sample['Y']
        dicom_id = sample['id']

        inputs = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )

        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)

        return (input_ids, attention_mask), label, dicom_id