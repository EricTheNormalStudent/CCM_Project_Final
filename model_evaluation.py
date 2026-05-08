import numpy as np
import torch
import matplotlib.pyplot as plt
from model import *


@torch.no_grad()
def run_predictions(model, loader, cfg):
    """
    Run model prediction on a dataset loader and return all per-example results.

    Returns a dict with numpy arrays:
        pred_action      : (N,)
        target_action    : (N,)
        target_policy    : (N, 7)
        legal_mask       : (N, 7)
        correct          : (N,) boolean
    """
    model.eval()

    all_pred_action = []
    all_pred_policy = []
    all_pred_value = []
    all_target_action = []
    all_target_policy = []
    all_target_value = []
    all_legal_mask = []

    for batch in loader:
        batch = move_batch_to_device(batch, cfg.device)

        x = batch["x"]                    # (B, 2, 6, 7)
        target_action = batch["action"]   # (B,)
        target_policy = batch["policy"]   # (B, 7)
        target_value = batch["value"]     # (B,)
        legal_mask = batch["legal_mask"]  # (B, 7)

        policy_logits, pred_value = model(x)

        pred_probs = masked_softmax(policy_logits, legal_mask, dim=-1)
        pred_action = pred_probs.argmax(dim=-1)

        all_pred_action.append(pred_action.detach().cpu().numpy())
        all_pred_policy.append(pred_probs.detach().cpu().numpy())
        all_pred_value.append(pred_value.detach().cpu().numpy())
        all_target_action.append(target_action.detach().cpu().numpy())
        all_target_policy.append(target_policy.detach().cpu().numpy())
        all_target_value.append(target_value.detach().cpu().numpy())
        all_legal_mask.append(legal_mask.detach().cpu().numpy())

    pred_action = np.concatenate(all_pred_action, axis=0)
    pred_policy = np.concatenate(all_pred_policy, axis=0)
    pred_value = np.concatenate(all_pred_value, axis=0)
    target_action = np.concatenate(all_target_action, axis=0)
    target_policy = np.concatenate(all_target_policy, axis=0)
    target_value = np.concatenate(all_target_value, axis=0)
    legal_mask = np.concatenate(all_legal_mask, axis=0)

    correct = (pred_action == target_action)

    return {
        "pred_action": pred_action,
        "pred_policy": pred_policy,
        "pred_value": pred_value,
        "target_action": target_action,
        "target_policy": target_policy,
        "target_value": target_value,
        "legal_mask": legal_mask,
        "correct": correct,
    }

def compute_policy_ambiguity_diagnostics(pred_results):
    """
    Given output from run_predictions(), compute ambiguity diagnostics.

    Returns a dict with:
        p1              : (N,)
        p2              : (N,)
        margin          : (N,)
        pred_rank       : (N,)   # 1 = best action under MCTS policy, 2 = second-best, ...
        correct         : (N,) boolean

        correct_p1
        wrong_p1
        correct_margin
        wrong_margin
        correct_pred_rank
        wrong_pred_rank
    """
    pred_action = pred_results["pred_action"]        # (N,)
    target_policy = pred_results["target_policy"]    # (N, 7)
    correct = pred_results["correct"]                # (N,)

    N = target_policy.shape[0]

    p1_list = []
    p2_list = []
    margin_list = []
    pred_rank_list = []

    for i in range(N):
        pi = target_policy[i]  # shape (7,)

        # sort descending: best action first
        sorted_idx = np.argsort(pi)[::-1]

        p1 = pi[sorted_idx[0]]
        p2 = pi[sorted_idx[1]]
        margin = p1 - p2

        pred = pred_action[i]

        # rank of predicted action under MCTS policy
        # +1 because rank should be 1..7 instead of 0..6
        rank = np.where(sorted_idx == pred)[0][0] + 1

        p1_list.append(p1)
        p2_list.append(p2)
        margin_list.append(margin)
        pred_rank_list.append(rank)

    p1 = np.array(p1_list, dtype=np.float32)
    p2 = np.array(p2_list, dtype=np.float32)
    margin = np.array(margin_list, dtype=np.float32)
    pred_rank = np.array(pred_rank_list, dtype=np.int32)

    return {
        "p1": p1,
        "p2": p2,
        "margin": margin,
        "pred_rank": pred_rank,
        "correct": correct,

        "correct_p1": p1[correct],
        "wrong_p1": p1[~correct],
        "correct_margin": margin[correct],
        "wrong_margin": margin[~correct],
        "correct_pred_rank": pred_rank[correct],
        "wrong_pred_rank": pred_rank[~correct],
    }

def print_policy_ambiguity_summary(diag):
    correct = diag["correct"]
    n_total = len(correct)
    n_correct = int(correct.sum())
    n_wrong = n_total - n_correct

    print("=== Policy Ambiguity Diagnostic Summary ===")
    print(f"Total examples: {n_total}")
    print(f"Correct: {n_correct}")
    print(f"Wrong:   {n_wrong}")
    print()

    if n_correct > 0:
        print("Correct group:")
        print(f"  p1 mean        = {diag['correct_p1'].mean():.4f}")
        print(f"  p1 median      = {np.median(diag['correct_p1']):.4f}")
        print(f"  margin mean    = {diag['correct_margin'].mean():.4f}")
        print(f"  margin median  = {np.median(diag['correct_margin']):.4f}")
        print(f"  pred rank mean = {diag['correct_pred_rank'].mean():.4f}")
        print()

    if n_wrong > 0:
        print("Wrong group:")
        print(f"  p1 mean        = {diag['wrong_p1'].mean():.4f}")
        print(f"  p1 median      = {np.median(diag['wrong_p1']):.4f}")
        print(f"  margin mean    = {diag['wrong_margin'].mean():.4f}")
        print(f"  margin median  = {np.median(diag['wrong_margin']):.4f}")
        print(f"  pred rank mean = {diag['wrong_pred_rank'].mean():.4f}")
        print()

        # histogram-like count of wrong predicted ranks
        print("Wrong group predicted-action rank counts:")
        for r in range(1, 8):
            count = np.sum(diag["wrong_pred_rank"] == r)
            print(f"  rank {r}: {count}")


def compute_margin_group_metrics(diag):
    """
    Primary metric: compare margin statistics for correct vs wrong predictions.

    Returns a dict containing mean, median, and counts for each group.
    """
    correct_margin = diag["correct_margin"]
    wrong_margin = diag["wrong_margin"]

    return {
        "correct_count": int(len(correct_margin)),
        "wrong_count": int(len(wrong_margin)),
        "correct_margin_mean": float(correct_margin.mean()) if len(correct_margin) > 0 else float("nan"),
        "correct_margin_median": float(np.median(correct_margin)) if len(correct_margin) > 0 else float("nan"),
        "wrong_margin_mean": float(wrong_margin.mean()) if len(wrong_margin) > 0 else float("nan"),
        "wrong_margin_median": float(np.median(wrong_margin)) if len(wrong_margin) > 0 else float("nan"),
    }


def print_margin_group_metrics(metrics):
    print("=== Primary Metric: Margin by Correctness Group ===")
    print(
        f"Correct: n={metrics['correct_count']}, "
        f"mean={metrics['correct_margin_mean']:.4f}, "
        f"median={metrics['correct_margin_median']:.4f}"
    )
    print(
        f"Wrong:   n={metrics['wrong_count']}, "
        f"mean={metrics['wrong_margin_mean']:.4f}, "
        f"median={metrics['wrong_margin_median']:.4f}"
    )


def compute_accuracy_by_margin_bin(diag, bin_edges=None):
    """
    Secondary metric: CNN accuracy stratified by MCTS margin bins.

    Returns a list of dicts, one per non-empty bin.
    """
    if bin_edges is None:
        bin_edges = [0.0, 0.1, 0.2, 0.4, 1.01]

    margin = diag["margin"]
    correct = diag["correct"]

    rows = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == bin_edges[-1]:
            in_bin = (margin >= lo) & (margin <= hi)
            label = f"[{lo:.2f}, {hi:.2f}]"
        else:
            in_bin = (margin >= lo) & (margin < hi)
            label = f"[{lo:.2f}, {hi:.2f})"

        count = int(in_bin.sum())
        if count == 0:
            continue

        acc = float(correct[in_bin].mean())
        rows.append({
            "bin_label": label,
            "bin_start": lo,
            "bin_end": hi,
            "count": count,
            "accuracy": acc,
        })

    return rows


def print_accuracy_by_margin_bin(rows):
    print("=== Secondary Metric: Accuracy by Margin Bin ===")
    for row in rows:
        print(
            f"margin {row['bin_label']}: "
            f"n={row['count']}, acc={row['accuracy']:.4f}"
        )

def plot_policy_ambiguity_histograms(diag, bins=30, density=True):
    # p1
    plt.figure(figsize=(7, 5))
    plt.hist(diag["correct_p1"], bins=bins, alpha=0.6, label="Correct", density=density)
    plt.hist(diag["wrong_p1"], bins=bins, alpha=0.6, label="Wrong", density=density)
    plt.xlabel("MCTS best-action probability (p1)")
    plt.ylabel("Density" if density else "Count")
    plt.title("MCTS p1: Correct vs Wrong Predictions")
    plt.legend()
    plt.grid(True)
    plt.savefig("MCTS_p1.png", bbox_inches="tight")
    plt.show()

    # margin
    plt.figure(figsize=(7, 5))
    plt.hist(diag["correct_margin"], bins=bins, alpha=0.6, label="Correct", density=density)
    plt.hist(diag["wrong_margin"], bins=bins, alpha=0.6, label="Wrong", density=density)
    plt.xlabel("MCTS margin (p1 - p2)")
    plt.ylabel("Density" if density else "Count")
    plt.title("MCTS Margin: Correct vs Wrong Predictions")
    plt.legend()
    plt.grid(True)
    plt.savefig("MCTS_margin.png", bbox_inches="tight")
    plt.show()

def plot_pred_rank_histogram(diag, wrong_only=True, density=False):
    if wrong_only:
        ranks = diag["wrong_pred_rank"]
        title = "Predicted Action Rank under MCTS Policy (Wrong Predictions Only)"
    else:
        ranks = diag["pred_rank"]
        title = "Predicted Action Rank under MCTS Policy (All Predictions)"

    bins = np.arange(1, 9) - 0.5  # centers bars at 1..7

    plt.figure(figsize=(7, 5))
    plt.hist(ranks, bins=bins, density=density, alpha=0.8)
    plt.xticks(range(1, 8))
    plt.xlabel("Predicted action rank under MCTS policy (1 = best)")
    plt.ylabel("Density" if density else "Count")
    plt.title(title)
    plt.grid(True)
    plt.savefig("predicted_action_rank.png", bbox_inches="tight")
    plt.show()

def plot_pred_rank_barplot(diag, wrong_only=True, normalize=True):
    if wrong_only:
        ranks = diag["wrong_pred_rank"]
        title = "Predicted Action Rank under MCTS Policy (Wrong Predictions Only)"
    else:
        ranks = diag["pred_rank"]
        title = "Predicted Action Rank under MCTS Policy (All Predictions)"

    # count occurrences for ranks 1..7
    counts = np.array([np.sum(ranks == r) for r in range(1, 8)])

    if normalize:
        counts = counts / counts.sum()

    plt.figure(figsize=(7, 5))
    plt.bar(range(1, 8), counts)

    plt.xticks(range(1, 8))
    plt.xlabel("Predicted action rank under MCTS policy (1 = best)")
    plt.ylabel("Proportion" if normalize else "Count")
    plt.title(title)
    plt.grid(axis='y')
    plt.savefig("predicted_action_rank.png", bbox_inches="tight")
    plt.show()

def plot_MCTS_first_move(games_dir: str = "games"):
    n = 10000
    move_1 = {}
    policy_1 = [0] * 7
    for i in range(n):
        data = np.load(games_dir)
        if data['actions'][0] in move_1:
            move_1[data['actions'][0]] += 1
        else:
            move_1[data['actions'][0]] = 1

        for j, p in enumerate(data['policies'][0]):
            policy_1[j] += p

    move_1 = {k.item(): v / n for k, v in sorted(move_1.items(), key=lambda item: item[0])}
    policy_1 = {j: p.item() / n for j, p in enumerate(policy_1)}
    
    actions = sorted(move_1.keys())
    bar_values = [move_1[k] for k in actions]
    line_values = [policy_1[k] for k in actions]

    # Plot
    plt.bar(actions, bar_values, color='skyblue', label='Optimal Action')
    plt.plot(actions, line_values, color='red', marker='o', label='Policy')
    plt.xlabel('Actions')
    plt.ylabel('Probability')
    plt.title('First Move: Optimal Action and Policy')
    plt.legend()
    plt.savefig("first_move.png", bbox_inches="tight")
    plt.show()

@torch.no_grad()
def predict_action(model: nn.Module, raw_state: np.ndarray, device: str = "cpu"):
    model.eval()

    x = raw_state_to_2ch(raw_state)
    legal_mask = legal_moves_from_raw_state(raw_state)

    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)             # (1, 2, 6, 7)
    legal_mask = torch.tensor(legal_mask, dtype=torch.float32).unsqueeze(0).to(device)

    policy_logits, value_pred = model(x)
    probs = masked_softmax(policy_logits, legal_mask, dim=-1)

    action = probs.argmax(dim=-1).item()
    return {
        "action": action,
        "policy": probs.squeeze(0).cpu().numpy(),
        "value": value_pred.item(),
    }


if __name__ == "__main__":
    cfg = Config()
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader = make_dataloaders(cfg)

    ckpt_path = "best_connect4_model.pt"
    ckpt = torch.load(ckpt_path, map_location=cfg.device)

    model = ConnectFourResNet(
        in_channels=cfg.in_channels,
        board_h=cfg.board_h,
        board_w=cfg.board_w,
        hidden_dim=cfg.hidden_dim,
    )
    model = model.to(cfg.device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred_results = run_predictions(model, test_loader, cfg)
    diag = compute_policy_ambiguity_diagnostics(pred_results)

    print_policy_ambiguity_summary(diag)
    margin_metrics = compute_margin_group_metrics(diag)
    print_margin_group_metrics(margin_metrics)
    margin_bin_rows = compute_accuracy_by_margin_bin(diag)
    print_accuracy_by_margin_bin(margin_bin_rows)

    plot_policy_ambiguity_histograms(diag, bins=30, density=True)

    # plot_pred_rank_histogram(diag, wrong_only=True, density=False)

    plot_pred_rank_barplot(diag, wrong_only=True, normalize=True)

    plot_MCTS_first_move()

    predict_action(model, np.zeros((6, 7)), cfg.device)