from typing import Any, Dict

from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.utilities import rank_zero_info


class FreshEarlyStopping(EarlyStopping):
    """EarlyStopping that ignores the early-stopping state stored in the resumed pre-training
    checkpoint so each LLFT run starts with wait_count=0, best_score unset, patience as configured.

    Everything else restored by `trainer.fit(ckpt_path=...)` (head, optimizer, lr schedule, epoch
    counter, ModelCheckpoint, BN statistics) is left untouched. `state_key` is unchanged.
    """

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        rank_zero_info(
            "FreshEarlyStopping: ignoring early-stopping state from checkpoint "
            f"(ckpt had wait_count={state_dict.get('wait_count')}, "
            f"best_score={state_dict.get('best_score')}, patience={state_dict.get('patience')})"
        )

    def on_train_start(self, trainer, pl_module) -> None:
        super().on_train_start(trainer, pl_module)
        print(
            f"FreshEarlyStopping on_train_start: wait_count={self.wait_count} "
            f"best_score={self.best_score.item()} patience={self.patience} "
            f"stopped_epoch={self.stopped_epoch} current_epoch={trainer.current_epoch}",
            flush=True,
        )
