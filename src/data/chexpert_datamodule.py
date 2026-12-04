from typing import Any, Dict, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms

from torchvision.transforms import InterpolationMode

from src.data.components.CHEXPERT import CHEXPERT

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CheXpertDataModule(LightningDataModule):
    """`LightningDataModule` for CheXpert (same structure as the other data modules, with the MIMIC transforms).

    The dataset returns [1, 256, 256] float tensors (MIMIC pre-cache equivalent); the transforms below are
    copied verbatim from `MIMICDataModule`: train Resize(256) -> RandomCrop(224) -> RandomAffine(10, 5%),
    no flip; val/test Resize(224). Channel repeated to 3, ImageNet normalisation.
    `cache_path`: optional packed-image .npy (see CHEXPERT); None = read the JPEGs.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        train_data_path: str = "data/CHEXPERT/Pleural_Effusion/train_labels_pretrain.csv",
        val_data_path: str = "data/CHEXPERT/Pleural_Effusion/val_labels_pretrain.csv",
        test_data_path: str = "data/CHEXPERT/Pleural_Effusion/test_labels.csv",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        cache_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.transforms_test = transforms.Compose(
            [
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Resize(224, interpolation=InterpolationMode.BILINEAR),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        self.transforms_train = transforms.Compose(
            [
                transforms.Lambda(lambda x: x.expand(3, -1, -1)),
                transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
                transforms.RandomCrop(224),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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
            self.data_train = CHEXPERT(data_path=self.hparams.train_data_path, train=True, transform=self.transforms_train,
                                      cache_path=self.hparams.cache_path)
            self.data_val = CHEXPERT(data_path=self.hparams.val_data_path, train=False, transform=self.transforms_test,
                                      cache_path=self.hparams.cache_path)
            self.data_test = CHEXPERT(data_path=self.hparams.test_data_path, train=False, transform=self.transforms_test,
                                      cache_path=self.hparams.cache_path)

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
    _ = CheXpertDataModule()
