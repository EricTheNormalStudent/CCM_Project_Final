from collections import Counter
from typing import Dict, Optional

import torch
from tqdm import tqdm

from env import raw_env
from mcts import MCTS
from model import Config, ConnectFourResNet, set_seed
from model_evaluation import predict_action


def play_one_game(
    model,
    device: str,
    resnet_agent: str,          # "player_0" or "player_1"
    num_simulations: int = 500,
    exploration_constant: float = 1.4,
    game_seed: Optional[int] = None,
    render: bool = False,
) -> Dict[str, object]:
    game = raw_env(render_mode="human" if render else None)
    game.reset(seed=game_seed)

    mcts = MCTS(
        num_simulations=num_simulations,
        exploration_constant=exploration_constant,
        seed=game_seed,
    )

    moves = []

    while not game.is_terminal():
        current_agent = game.current_player()
        raw_state = game.observe(current_agent)["observation"]

        if current_agent == resnet_agent:
            out = predict_action(model, raw_state, device=device)
            action = out["action"]
            policy = out["policy"]
            value = out["value"]
            actor = "resnet"
        else:
            out = mcts.search(game)
            action = out["action"]
            policy = out["action_probs"]
            value = None
            actor = "mcts"

        moves.append({
            "player": current_agent,
            "actor": actor,
            "action": action,
            "policy": policy,
            "value": value,
        })

        game.step(action)

    if game.winner is None:
        winner_actor = "draw"
    elif game.winner == resnet_agent:
        winner_actor = "resnet"
    else:
        winner_actor = "mcts"

    return {
        "winner": game.winner,
        "winner_actor": winner_actor,
        "resnet_agent": resnet_agent,
        "mcts_agent": "player_1" if resnet_agent == "player_0" else "player_0",
        "num_moves": len(moves),
        "moves": moves,
        "game_seed": game_seed,
    }


def run_match(
    model,
    device: str,
    games_per_side: int = 100,
    num_simulations: int = 500,
    exploration_constant: float = 1.4,
    seed: int = 0,
) -> Dict[str, object]:
    results = []

    # First 100 games: ResNet is first player.
    for i in tqdm(range(games_per_side), desc="ResNet first"):
        results.append(play_one_game(
            model=model,
            device=device,
            resnet_agent="player_0",
            num_simulations=num_simulations,
            exploration_constant=exploration_constant,
            game_seed=seed + i,
        ))

    # Second 100 games: MCTS is first player, ResNet is second.
    for i in tqdm(range(games_per_side), desc="MCTS first"):
        results.append(play_one_game(
            model=model,
            device=device,
            resnet_agent="player_1",
            num_simulations=num_simulations,
            exploration_constant=exploration_constant,
            game_seed=seed + games_per_side + i,
        ))

    overall = Counter(r["winner_actor"] for r in results)

    resnet_first = Counter(
        r["winner_actor"] for r in results
        if r["resnet_agent"] == "player_0"
    )
    mcts_first = Counter(
        r["winner_actor"] for r in results
        if r["resnet_agent"] == "player_1"
    )

    return {
        "overall": overall,
        "resnet_first": resnet_first,
        "mcts_first": mcts_first,
        "results": results,
    }


def load_model(ckpt_path: str, device: str):
    cfg = Config()
    cfg.device = device

    ckpt = torch.load(ckpt_path, map_location=device)

    model = ConnectFourResNet(
        in_channels=cfg.in_channels,
        board_h=cfg.board_h,
        board_w=cfg.board_w,
        hidden_dim=cfg.hidden_dim,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    cfg = Config()
    set_seed(cfg.seed)

    device = cfg.device
    model = load_model("best_connect4_model.pt", device)

    summary = run_match(
        model=model,
        device=device,
        games_per_side=100,
        num_simulations=1000,
        exploration_constant=1.4,
        seed=10000,
    )

    print("Overall:", summary["overall"])
    print("ResNet first:", summary["resnet_first"])
    print("MCTS first:", summary["mcts_first"])