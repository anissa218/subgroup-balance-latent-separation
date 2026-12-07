from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from transformers import SiglipImageProcessor

from src.data.components.MIMICRaw import MIMICRaw


class MIMICRawDataModule(LightningDataModule):
    """`LightningDataModule` for MIMIC that loads raw JPEG images.

    Used for fine-tuning vision encoders (e.g. SigLIP with LoRA) end-to-end,
    unlike MIMICDataModule which loads pre-computed tensors.
    """

    def __init__(
        self,
        model_name: str = "StanfordAIMI/XraySigLIP__vit-b-16-siglip-512__webli",
        data_dir: str = "data/",
        train_data_path: str = "data/MIMIC/Pleural_Effusion/train_labels.csv.gz",
        val_data_path: str = "data/MIMIC/Pleural_Effusion/val_labels.csv.gz",
        test_data_path: str = "data/MIMIC/Pleural_Effusion/test_labels.csv.gz",
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.processor = SiglipImageProcessor.from_pretrained(model_name)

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
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of "
                    f"devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = MIMICRaw(
                data_path=self.hparams.train_data_path, processor=self.processor, train=True
            )
            self.data_val = MIMICRaw(
                data_path=self.hparams.val_data_path, processor=self.processor, train=False
            )
            self.data_test = MIMICRaw(
                data_path=self.hparams.test_data_path, processor=self.processor, train=False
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
    _ = MIMICRawDataModule()
