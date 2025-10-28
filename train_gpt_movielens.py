import uuid
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from Code.Dataset.HypothesisDataset import HypothesisDataset
from Code.Dataset.ReviewDataset import AMZWalkDataset, ReviewsDataset
from Code.Dataset.SyntheticDataset import SyntheticDataset, WalkDataset
from Code.Models.LightningGPT import GPT, GPTConfig

class PrintLossCallback(L.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        avg_train_loss = trainer.callback_metrics.get("train_loss", None)
        if avg_train_loss is not None:
            print(f"Epoch {trainer.current_epoch}: Train Loss = {avg_train_loss:.4f}")

    def on_validation_epoch_end(self, trainer, pl_module):
        avg_val_loss = trainer.callback_metrics.get("val_loss", None)
        if avg_val_loss is not None:
            print(f"Epoch {trainer.current_epoch}: Val Loss = {avg_val_loss:.4f}")

def main(
    size: int,
    walk_length: int,
    train_split: float,
    save_path: Path,
    batch_size: int,
    run_id: str,
    data_file: str,
    dataset_to_train: str = None,
    COUNT_WORKER: int = 4,
):
    # Setup dataset
    dataset = HypothesisDataset(Path(str(save_path)+"/"+data_file))

    data_walks, hyp_walks = dataset.get_walks()

    if dataset_to_train is not None and dataset_to_train in hyp_walks:
        train_walks = hyp_walks[dataset_to_train][: int(len(hyp_walks[dataset_to_train]) * train_split)]
        train_dataset = WalkDataset(train_walks)
        train_loader = DataLoader(
            train_dataset,
            num_workers=COUNT_WORKER,
            batch_size=batch_size,
            shuffle=True,
        )
        val_walks = hyp_walks[dataset_to_train][int(len(hyp_walks[dataset_to_train]) * train_split):]
        val_dataset = WalkDataset(val_walks)
        val_loader = DataLoader(
            val_dataset,
            num_workers=COUNT_WORKER,
            batch_size=batch_size,
        )
        feature_embedding = 1

    config = GPTConfig(
        block_size=walk_length + 1,  # to be able to predict EOS in the end
        vocab_size=size + 2,  # 0 for BOS and 1 for EOS, all other tokens are thus shifted by 2
        n_layer=4,
        n_head=4,
        n_embd=16,
        feature_embd_dim=feature_embedding,
        bias=False,
    )
    model = GPT(config)

    # create a trainer and train the model
    trainer = L.Trainer(
        callbacks=[EarlyStopping(monitor="train_loss", mode="min", check_on_train_epoch_end=False, patience=5),
                   ModelCheckpoint(monitor="train_loss", 
                                   mode="min", 
                                   save_top_k=1, 
                                   dirpath=f"data/{save_path}", 
                                   filename=f"model_{dataset_to_train}_{run_id}"),
                   PrintLossCallback()],
        max_epochs=30,
        # val_check_interval=1,        
        check_val_every_n_epoch=1,
        # fast_dev_run=True,
    )
    trainer.fit(model, train_loader, val_loader )
    trainer.save_checkpoint(Path("data", save_path, f"model_{dataset_to_train}_final_{run_id}.ckpt"))

run_id = str(uuid.uuid4()).split("-")[0]



import argparse
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GPT model on dataset.")
    parser.add_argument(
        "--dataset", type=str, default="random",
        help="Dataset to train on (e.g. 'random', 'romantic', 'action')")
    parser.add_argument(
        "--walk-length", type=int, default=200,
        help="Walk length parameter")
    parser.add_argument(
        "--train-split", type=float, default=0.95,
        help="Fraction of dataset used for training")
    parser.add_argument(
        "--save-path", type=str, required=True,
        help="Path to save data/models")
    parser.add_argument(
        "--run-id", type=str, default="run1",
        help="Run identifier")
    parser.add_argument(
        "--data-file", type=str, default="movielens.jsonl",
        help="Dataset file name")
    parser.add_argument(
        "--batch-size", type=int, default=512,
        help="Batch size for training")
    parser.add_argument(
        "--size", type=int, default=3884,
        help="Size parameter for node vocabulary")

    args = parser.parse_args()

    save_path = Path(args.save_path)

    main(
        size=args.size,
        walk_length=args.walk_length,
        train_split=args.train_split,
        save_path=save_path,
        run_id=args.run_id,
        data_file=args.data_file,
        dataset_to_train=args.dataset,
        batch_size=args.batch_size,
    )


