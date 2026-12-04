import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class CHEXPERT(torch.utils.data.Dataset):
    """CheXpert (small, 320 px) dataset. Reads a CSV with columns `path` (absolute jpg path), `Y`, `p` (id).

    Each image is loaded as grayscale and resized to 256x256 (aspect squashed), then converted to a
    float tensor [1, 256, 256] in [0, 1]. This reproduces the MIMIC pre-caching step in
    final_notebooks/process_data.ipynb (Resize((256, 256)) -> PILToTensor -> ConvertImageDtype(float32)),
    done on the fly instead of from cached .pt files. `transform` then applies the MIMIC tensor transforms.
    Returns `(image_tensor, label, id)`.

    `cache_path` (optional): the .npy written by scripts/chexpert_pack_cache.py (uint8 N x 256 x 256 =
    exactly the grayscale + 256x256 resize above, applied once), with its `<stem>` index CSV next to it
    (chexpert_256_uint8.npy -> chexpert_256_index.csv; columns path, row). Then images are read from the memmap
    instead of the JPEGs; tensors are bit-identical (scripts/chexpert_check_cache.py). Default None =
    original JPEG path.
    """

    def __init__(self, data_path: str, train: bool = True, transform=None, cache_path=None):
        self.data_df = pd.read_csv(data_path)
        self.train = train
        self.transform = transform
        self.paths = self.data_df["path"].tolist()
        self.labels = self.data_df["Y"].astype(int).tolist()
        self.ids = self.data_df["p"].astype(str).tolist()
        self.cache_path = cache_path
        self._mm = None
        if cache_path is not None:
            index_csv = cache_path.replace("_uint8.npy", "_index.csv")
            row = pd.read_csv(index_csv).set_index("path")["row"]
            rows = row.reindex(self.data_df["path"])
            if rows.isna().any():
                raise KeyError(f"{int(rows.isna().sum())} images of {data_path} are not in the cache {cache_path}")
            self.rows = rows.astype(np.int64).to_numpy()

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        if self.cache_path is not None:
            if self._mm is None:  # opened lazily, once per dataloader worker
                self._mm = np.load(self.cache_path, mmap_mode="r")
            img = torch.from_numpy(np.array(self._mm[self.rows[idx]]))[None]  # uint8 [1, 256, 256]
        else:
            img = Image.open(self.paths[idx]).convert("L")
            img = TF.pil_to_tensor(TF.resize(img, [256, 256], interpolation=InterpolationMode.BILINEAR))
        image = TF.convert_image_dtype(img, torch.float32)  # [1, 256, 256]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx], self.ids[idx]
