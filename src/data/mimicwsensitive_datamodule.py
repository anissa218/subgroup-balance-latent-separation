from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms
from torchvision.transforms import InterpolationMode

from src.data.components.MIMICWSENSITIVE import MIMICWSENSITIVE

class MIMICWSENSITIVEDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/",
        train_data_path: str = "data/MIMIC/train_labels.csv.gz",
        val_data_path: str = "data/MIMIC/val_labels.csv.gz",
        test_data_path: str = "data/MIMIC/test_labels.csv.gz",
        sensitive_col: str = "sex",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.transforms_test = transforms.Compose(
            [
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Resize(224, interpolation=InterpolationMode.BILINEAR),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.transforms_train = transforms.Compose(
            [
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
                transforms.RandomCrop(224),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return 2

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = MIMICWSENSITIVE(
                data_path=self.hparams.train_data_path,
                sensitive_col=self.hparams.sensitive_col,
                train=True,
                transform=self.transforms_train,
            )
            self.data_val = MIMICWSENSITIVE(
                data_path=self.hparams.val_data_path,
                sensitive_col=self.hparams.sensitive_col,
                train=False,
                transform=self.transforms_test,
            )
            self.data_test = MIMICWSENSITIVE(
                data_path=self.hparams.test_data_path,
                sensitive_col=self.hparams.sensitive_col,
                train=False,
                transform=self.transforms_test,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass

if __name__ == "__main__":
    _ = MIMICWSENSITIVEDataModule()