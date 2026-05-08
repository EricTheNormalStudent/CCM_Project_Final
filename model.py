import os
import glob
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================

@dataclass
class Config:
    games_dir: str = "games"
    seed: int = 42

    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    batch_size: int = 256
    num_workers: int = 0

    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_epochs: int = 20

    policy_loss_weight: float = 1.0
    action_loss_weight: float = 0.2
    value_loss_weight: float = 0.0

    in_channels: int = 2
    board_h: int = 6
    board_w: int = 7

    trunk_channels: int = 64 # NOTE: trunk_channels is currently ignored, architecture is hard-coded
    num_res_blocks: int = 3 # NOTE: num_res_blocks is currently ignored, architecture is hard-coded
    hidden_dim: int = 128

    train_with_soft_policy: bool = True # NOTE: train_with_soft_policy is currently ignored, loss is controlled by three loss weights
    use_reflection_augmentation: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Utilities
# ============================================================

def reflect_action(action: int, board_w: int = 7) -> int:
    return board_w - 1 - action


def reflect_policy(policy: np.ndarray) -> np.ndarray:
    # policy shape: (7,)
    return policy[::-1].copy()


def reflect_board_channels(board_2ch: np.ndarray) -> np.ndarray:
    # board_2ch shape: (2, 6, 7)
    return board_2ch[:, :, ::-1].copy()


def raw_state_to_2ch(state: np.ndarray) -> np.ndarray:
    """
    state: shape (6, 7), values in {-1, 0, 1}
           from current player's perspective:
           1=self, -1=opponent, 0=empty

    returns: shape (2, 6, 7)
        channel 0 = self stones (0/1)
        channel 1 = opponent stones (0/1)
    """
    self_ch = (state == 1).astype(np.float32)
    opp_ch = (state == -1).astype(np.float32)
    return np.stack([self_ch, opp_ch], axis=0)


def legal_moves_from_raw_state(state: np.ndarray) -> np.ndarray:
    """
    Returns legal moves mask as float32 array of shape (7,).
    A move is legal if the column is not full.

    Assumes row 0 is the top row.
    """
    top_row = state[0]  # shape (7,)
    legal = (top_row == 0).astype(np.float32)
    return legal


def masked_log_softmax(logits: torch.Tensor, legal_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    logits:     (B, 7)
    legal_mask: (B, 7), 1 for legal, 0 for illegal

    Illegal logits are set to a large negative number before log_softmax.
    """
    very_neg = torch.finfo(logits.dtype).min
    masked_logits = torch.where(legal_mask > 0, logits, torch.full_like(logits, very_neg))
    return F.log_softmax(masked_logits, dim=dim)


def masked_softmax(logits: torch.Tensor, legal_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    very_neg = torch.finfo(logits.dtype).min
    masked_logits = torch.where(legal_mask > 0, logits, torch.full_like(logits, very_neg))
    return F.softmax(masked_logits, dim=dim)


def top1_accuracy_from_logits(logits: torch.Tensor, target_actions: torch.Tensor, legal_mask: torch.Tensor) -> float:
    probs = masked_softmax(logits, legal_mask, dim=-1)
    pred = probs.argmax(dim=-1)
    acc = (pred == target_actions).float().mean().item()
    return acc


def top1_accuracy_against_policy_argmax(logits: torch.Tensor, target_policy: torch.Tensor, legal_mask: torch.Tensor) -> float:
    probs = masked_softmax(logits, legal_mask, dim=-1)
    pred = probs.argmax(dim=-1)
    target = target_policy.argmax(dim=-1)
    acc = (pred == target).float().mean().item()
    return acc


# ============================================================
# Game-level split
# ============================================================

def get_game_files(games_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(games_dir, "game_*.npz")))
    if not files:
        raise FileNotFoundError(f"No game_*.npz files found in {games_dir}")
    return files


def split_game_files(
    files: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    total = train_ratio + val_ratio + test_ratio
    if not math.isclose(total, 1.0, rel_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    rng = random.Random(seed)
    files = files.copy()
    rng.shuffle(files)

    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    assert len(train_files) + len(val_files) + len(test_files) == n
    return train_files, val_files, test_files


# ============================================================
# Dataset
# ============================================================

class ConnectFourPolicyValueDataset(Dataset):
    """
    Each example corresponds to one pre-action state from one game step.

    Returns a dict with:
        x            : FloatTensor (2, 6, 7)
        policy       : FloatTensor (7,)
        value        : FloatTensor scalar
        action       : LongTensor scalar
        legal_mask   : FloatTensor (7,)
        game_idx     : LongTensor scalar
        step_idx     : LongTensor scalar
    """

    def __init__(
        self,
        game_files: List[str],
        augment_reflection: bool = False,
        preload_metadata_only: bool = True,
    ):
        self.game_files = game_files
        self.augment_reflection = augment_reflection
        self.preload_metadata_only = preload_metadata_only

        # index_map[i] = (game_file_index, step_index)
        self.index_map: List[Tuple[int, int]] = []

        # optional cache for all loaded npz arrays
        self.cache: Dict[int, Dict[str, np.ndarray]] = {}

        self._build_index()

    def _build_index(self) -> None:
        for gfi, path in enumerate(self.game_files):
            with np.load(path, allow_pickle=False) as data:
                states = data["states"]      # (T, 6, 7)
                policies = data["policies"]  # (T, 7)
                values = data["values"]      # (T,)
                actions = data["actions"]    # (T,)
                game_idx = data["game_idx"]

                T = len(states)
                if not (len(policies) == len(values) == len(actions) == T):
                    raise ValueError(f"Length mismatch in {path}")

                # keep all states; user confirmed there is no terminal board state
                for t in range(T):
                    self.index_map.append((gfi, t))

    def __len__(self) -> int:
        return len(self.index_map)

    def _load_game(self, game_file_index: int) -> Dict[str, np.ndarray]:
        if game_file_index in self.cache:
            return self.cache[game_file_index]

        path = self.game_files[game_file_index]
        with np.load(path, allow_pickle=False) as data:
            item = {
                "states": data["states"],
                "policies": data["policies"],
                "values": data["values"],
                "actions": data["actions"],
                "game_idx": data["game_idx"],
            }

        self.cache[game_file_index] = item
        return item

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        game_file_index, step_idx = self.index_map[idx]
        game = self._load_game(game_file_index)

        raw_state = game["states"][step_idx].astype(np.int8)        # (6, 7)
        policy = game["policies"][step_idx].astype(np.float32)      # (7,)
        value = np.float32(game["values"][step_idx])                # scalar
        action = int(game["actions"][step_idx])                     # scalar
        game_idx = int(game["game_idx"]) if np.ndim(game["game_idx"]) == 0 else int(game["game_idx"][()])

        x = raw_state_to_2ch(raw_state)                             # (2, 6, 7)
        legal_mask = legal_moves_from_raw_state(raw_state)          # (7,)

        # Sanity checks
        if action < 0 or action >= 7:
            raise ValueError(f"Invalid action {action}")
        if legal_mask[action] == 0:
            raise ValueError(f"Target action {action} is illegal at idx={idx}, game={game_idx}, step={step_idx}")

        # Normalize policy just in case
        policy_sum = policy.sum()
        if policy_sum <= 0:
            raise ValueError(f"Policy sum <= 0 at idx={idx}, game={game_idx}, step={step_idx}")
        policy = policy / policy_sum

        # Training augmentation: horizontal reflection
        if self.augment_reflection and random.random() < 0.5:
            x = reflect_board_channels(x)
            policy = reflect_policy(policy)
            action = reflect_action(action, board_w=7)
            legal_mask = reflect_policy(legal_mask)  # same reflection for legal columns

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "policy": torch.tensor(policy, dtype=torch.float32),
            "value": torch.tensor(value, dtype=torch.float32),
            "action": torch.tensor(action, dtype=torch.long),
            "legal_mask": torch.tensor(legal_mask, dtype=torch.float32),
            "game_idx": torch.tensor(game_idx, dtype=torch.long),
            "step_idx": torch.tensor(step_idx, dtype=torch.long),
        }


# ============================================================
# Model
# ============================================================

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual
        out = F.relu(out, inplace=True)
        return out


class ConnectFourResNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        board_h: int = 6,
        board_w: int = 7,
        trunk_channels: int = 64,
        num_res_blocks: int = 3,
        hidden_dim: int = 128,
    ):
        # NOTE: trunk_channels and num_res_blocks are currently ignored.
        # Architecture is hard-coded as:
        # stem(64) -> 3xResBlock(64) -> transition(64->128) -> 3xResBlock(128)

        super().__init__()

        self.board_h = board_h
        self.board_w = board_w
        self.num_actions = board_w

        self.input_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(64)

        self.res_blocks1 = nn.Sequential(*[
            ResidualBlock(64) for _ in range(3)
        ])

        self.transition_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.transition_bn = nn.BatchNorm2d(128)

        self.res_blocks2 = nn.Sequential(*[
            ResidualBlock(128) for _ in range(3)
        ])

        flat_dim = 128 * board_h * board_w

        self.fc_shared = nn.Linear(flat_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, self.num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # self.fc_policy = nn.Linear(flat_dim, hidden_dim)
        # self.policy_head = nn.Linear(hidden_dim, self.num_actions)
        # self.fc_value = nn.Linear(flat_dim, hidden_dim)
        # self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 2, 6, 7)

        returns:
            policy_logits: (B, 7)
            value_pred   : (B,)
        """
        out = self.input_conv(x)
        out = self.input_bn(out)
        out = F.relu(out, inplace=True)

        out = self.res_blocks1(out)

        out = self.transition_conv(out)
        out = self.transition_bn(out)
        out = F.relu(out, inplace=True)

        out = self.res_blocks2(out)

        out = torch.flatten(out, start_dim=1)

        out = F.relu(self.fc_shared(out), inplace=True)
        policy_logits = self.policy_head(out)
        value_pred = torch.tanh(self.value_head(out)).squeeze(-1)

        # policy_hidden = F.relu(self.fc_policy(out), inplace=True)
        # policy_logits = self.policy_head(policy_hidden)
        # value_hidden = F.relu(self.fc_value(out), inplace=True)
        # value_pred = torch.tanh(self.value_head(value_hidden)).squeeze(-1)

        return policy_logits, value_pred


# ============================================================
# Loss
# ============================================================

def soft_policy_cross_entropy(
    policy_logits: torch.Tensor,
    target_policy: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """
    policy_logits: (B, 7)
    target_policy: (B, 7), sums to 1
    legal_mask:    (B, 7)
    """
    log_probs = masked_log_softmax(policy_logits, legal_mask, dim=-1)
    loss = -(target_policy * log_probs).sum(dim=-1).mean()
    return loss

def soft_policy_cross_entropy(
    policy_logits: torch.Tensor,
    target_policy: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """
    policy_logits: (B, 7) raw logits
    target_policy: (B, 7) float probabilities, each row sums to 1
    legal_mask:    (B, 7) float/bool, 1 for legal and 0 for illegal

    Returns:
        scalar loss
    """
    very_neg = torch.finfo(policy_logits.dtype).min
    masked_logits = torch.where(legal_mask > 0, policy_logits, torch.full_like(policy_logits, very_neg))
    return F.cross_entropy(masked_logits, target_policy)


def hard_policy_cross_entropy(
    policy_logits: torch.Tensor,
    target_action: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """
    target_action: (B,)
    """
    very_neg = torch.finfo(policy_logits.dtype).min
    masked_logits = torch.where(legal_mask > 0, policy_logits, torch.full_like(policy_logits, very_neg))
    return F.cross_entropy(masked_logits, target_action)


def value_mse_loss(value_pred: torch.Tensor, target_value: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(value_pred, target_value)


# ============================================================
# Data loaders
# ============================================================

def make_dataloaders(cfg: Config):
    files = get_game_files(cfg.games_dir)
    train_files, val_files, test_files = split_game_files(
        files,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )

    train_ds = ConnectFourPolicyValueDataset(
        train_files,
        augment_reflection=cfg.use_reflection_augmentation,
    )
    val_ds = ConnectFourPolicyValueDataset(
        val_files,
        augment_reflection=False,
    )
    test_ds = ConnectFourPolicyValueDataset(
        test_files,
        augment_reflection=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device.startswith("cuda")),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device.startswith("cuda")),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device.startswith("cuda")),
    )

    print(f"Games: total={len(files)}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")
    print(f"Examples: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    return train_loader, val_loader, test_loader


# ============================================================
# Training / Evaluation
# ============================================================

def move_batch_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, cfg: Config) -> Dict[str, float]:
    model.eval()

    total_policy_loss = 0.0
    total_action_loss = 0.0
    total_value_loss = 0.0
    total_loss = 0.0

    total_action_acc = 0.0
    total_policy_argmax_acc = 0.0
    total_value_mse = 0.0

    total_samples = 0

    for batch in loader:
        batch = move_batch_to_device(batch, cfg.device)

        x = batch["x"]
        target_policy = batch["policy"]
        target_value = batch["value"]
        target_action = batch["action"]
        legal_mask = batch["legal_mask"]

        policy_logits, value_pred = model(x)

        p_loss = soft_policy_cross_entropy(policy_logits, target_policy, legal_mask)
        a_loss = hard_policy_cross_entropy(policy_logits, target_action, legal_mask)
        v_loss = value_mse_loss(value_pred, target_value)

        loss = (
            cfg.policy_loss_weight * p_loss + 
            cfg.action_loss_weight * a_loss + 
            cfg.value_loss_weight * v_loss
        )

        bs = x.size(0)
        total_samples += bs

        total_policy_loss += p_loss.item() * bs
        total_action_loss += a_loss.item() * bs
        total_value_loss += v_loss.item() * bs
        total_loss += loss.item() * bs

        total_action_acc += top1_accuracy_from_logits(policy_logits, target_action, legal_mask) * bs
        total_policy_argmax_acc += top1_accuracy_against_policy_argmax(policy_logits, target_policy, legal_mask) * bs
        total_value_mse += F.mse_loss(value_pred, target_value, reduction="mean").item() * bs

    return {
        "loss": total_loss / total_samples,
        "policy_loss": total_policy_loss / total_samples,
        "action_loss": total_action_loss / total_samples,
        "value_loss": total_value_loss / total_samples,
        "action_acc": total_action_acc / total_samples,
        "policy_argmax_acc": total_policy_argmax_acc / total_samples,
        "value_mse": total_value_mse / total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
) -> Dict[str, float]:
    model.train()

    total_policy_loss = 0.0
    total_action_loss = 0.0
    total_value_loss = 0.0
    total_loss = 0.0

    total_action_acc = 0.0
    total_policy_argmax_acc = 0.0
    total_value_mse = 0.0

    total_samples = 0

    for batch in loader:
        batch = move_batch_to_device(batch, cfg.device)

        x = batch["x"]
        target_policy = batch["policy"]
        target_value = batch["value"]
        target_action = batch["action"]
        legal_mask = batch["legal_mask"]

        optimizer.zero_grad()

        policy_logits, value_pred = model(x)

        p_loss = soft_policy_cross_entropy(policy_logits, target_policy, legal_mask)
        a_loss = hard_policy_cross_entropy(policy_logits, target_action, legal_mask)
        v_loss = value_mse_loss(value_pred, target_value)

        loss = (
            cfg.policy_loss_weight * p_loss + 
            cfg.action_loss_weight * a_loss + 
            cfg.value_loss_weight * v_loss
        )

        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_samples += bs

        total_policy_loss += p_loss.item() * bs
        total_action_loss += a_loss.item() * bs
        total_value_loss += v_loss.item() * bs
        total_loss += loss.item() * bs

        total_action_acc += top1_accuracy_from_logits(policy_logits, target_action, legal_mask) * bs
        total_policy_argmax_acc += top1_accuracy_against_policy_argmax(policy_logits, target_policy, legal_mask) * bs
        total_value_mse += F.mse_loss(value_pred, target_value, reduction="mean").item() * bs

    return {
        "loss": total_loss / total_samples,
        "policy_loss": total_policy_loss / total_samples,
        "action_loss": total_action_loss / total_samples,
        "value_loss": total_value_loss / total_samples,
        "action_acc": total_action_acc / total_samples,
        "policy_argmax_acc": total_policy_argmax_acc / total_samples,
        "value_mse": total_value_mse / total_samples,
    }


# ============================================================
# Main training script
# ============================================================

def build_model(cfg: Config) -> nn.Module:
    model = ConnectFourResNet(
        in_channels=cfg.in_channels,
        board_h=cfg.board_h,
        board_w=cfg.board_w,
        trunk_channels=cfg.trunk_channels,
        num_res_blocks=cfg.num_res_blocks,
        hidden_dim=cfg.hidden_dim,
    )
    return model.to(cfg.device)


def print_metrics(prefix: str, metrics: Dict[str, float]) -> None:
    print(
        f"{prefix} | "
        f"loss={metrics['loss']:.4f} | "
        f"policy_loss={metrics['policy_loss']:.4f} | "
        f"action_loss={metrics['action_loss']:.4f} | "
        f"value_loss={metrics['value_loss']:.4f} | "
        f"action_acc={metrics['action_acc']:.4f} | "
        f"policy_argmax_acc={metrics['policy_argmax_acc']:.4f} | "
        f"value_mse={metrics['value_mse']:.4f}"
    )


def plot_learning_curves(history: dict, save_path: str = None) -> None:
    """
    history example:
    {
        "train_loss": [...],
        "val_loss": [...],
        "train_acc": [...],
        "val_acc": [...],
    }

    You can choose whether acc means action_acc or policy_argmax_acc.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss plot
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning Curve: Loss")
    plt.legend()
    plt.grid(True)
    if save_path is not None:
        plt.savefig(save_path.replace(".png", "_loss.png"), bbox_inches="tight")
    plt.show()

    # Accuracy plot
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve: Accuracy")
    plt.legend()
    plt.grid(True)
    if save_path is not None:
        plt.savefig(save_path.replace(".png", "_acc.png"), bbox_inches="tight")
    plt.show()


def main():
    cfg = Config()
    set_seed(cfg.seed)

    train_loader, val_loader, test_loader = make_dataloaders(cfg)

    model = build_model(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best_val_loss = float("inf")
    best_path = "best_connect4_model.pt"

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in tqdm(range(1, cfg.num_epochs + 1), desc="Epochs"):
        train_metrics = train_one_epoch(model, train_loader, optimizer, cfg)
        val_metrics = evaluate(model, val_loader, cfg)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["action_acc"])
        history["val_acc"].append(val_metrics["action_acc"])

        print(f"\nEpoch {epoch}/{cfg.num_epochs}")
        print_metrics("Train", train_metrics)
        print_metrics("Val  ", val_metrics)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                best_path,
            )
            print(f"Saved best model to {best_path}")

    plot_learning_curves(history, save_path='learning_curve.png')

    # Final test using best checkpoint
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=cfg.device)
        model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_loader, cfg)
    print("\nFinal Test")
    print_metrics("Test ", test_metrics)


if __name__ == "__main__":
    main()