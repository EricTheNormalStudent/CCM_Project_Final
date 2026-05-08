from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from env import COLUMNS, raw_env
from mcts import MCTS

from tqdm import tqdm

import argparse


def state_to_tensor(game) -> np.ndarray:
    """Encode the board from the current player's perspective."""
    current_agent = game.current_player()
    observation = game.observe(current_agent)["observation"]
    return observation.astype(np.int8)


def policy_dict_to_array(action_probs: Dict[int, float]) -> np.ndarray:
    policy = np.zeros(COLUMNS, dtype=np.float32)
    for action, prob in action_probs.items():
        policy[action] = prob
    return policy


def play_self_play_game(
    num_simulations: int = 200,
    exploration_constant: float = 1.4,
    render_mode: Optional[str] = None,
    seed: Optional[int] = None
) -> List[Dict[str, object]]:
    """Play one MCTS-vs-MCTS game and return training examples."""
    game = raw_env(render_mode=render_mode)
    game.reset()

    searcher = MCTS(
        num_simulations=num_simulations,
        exploration_constant=exploration_constant,
        seed=seed,
    )

    trajectory: List[Dict[str, object]] = []

    while not game.is_terminal():
        current_agent = game.current_player()
        search_result = searcher.search(game)
        action = search_result["action"]
        action_probs = search_result["action_probs"]

        example = {
            "state": state_to_tensor(game),
            "player": current_agent,
            "policy": policy_dict_to_array(action_probs),
            "action": action,
            "value": 0.0,
        }
        trajectory.append(example)

        game.step(action)

    winner = game.winner
    for example in trajectory:
        if winner is None:
            example["value"] = 0.0
        elif example["player"] == winner:
            example["value"] = 1.0
        else:
            example["value"] = -1.0

    return trajectory


def generate_self_play_data(
    num_games: int,
    num_simulations: int = 200,
    exploration_constant: float = 1.4,
    render_mode: Optional[str] = None,
    seed: Optional[int] = None,
    start_index: int = 0,
    output_dir: str = "games/"
) -> None:
    """Generate a dataset by running multiple self-play games."""

    for game_idx in tqdm(range(start_index, num_games)):
        output_path = Path(output_dir) / f"game_{game_idx:05d}.npz"
        if output_path.exists():
            continue

        game_seed = None if seed is None else seed + game_idx

        game_data = play_self_play_game(
            num_simulations=num_simulations,
            exploration_constant=exploration_constant,
            render_mode=render_mode,
            seed=game_seed,
        )

        save_single_game(
            game_data=game_data,
            output_dir=output_dir,
            game_idx=game_idx,
            game_seed=game_seed,
        )


def save_single_game(
    game_data: List[Dict[str, object]],
    output_dir: str,
    game_idx: int,
    game_seed: Optional[int] = None,
) -> str:
    """Save one self-play game to its own compressed NPZ file."""
    if not game_data:
        raise ValueError(f"Game {game_idx} is empty and cannot be saved.")

    states = np.stack([step["state"] for step in game_data]).astype(np.int8)
    policies = np.stack([step["policy"] for step in game_data]).astype(np.float32)
    values = np.array([step["value"] for step in game_data], dtype=np.float32)
    actions = np.array([step["action"] for step in game_data], dtype=np.int64)
    players = np.array([step["player"] for step in game_data], dtype="<U16")

    output_path = Path(output_dir) / f"game_{game_idx:05d}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "states": states,
        "policies": policies,
        "values": values,
        "actions": actions,
        "players": players,
        "game_idx": np.array(game_idx, dtype=np.int64),
    }

    if game_seed is not None:
        save_dict["game_seed"] = np.array(game_seed, dtype=np.int64)

    np.savez_compressed(output_path, **save_dict)
    return str(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-simulations", type=int, default=1000)
    parser.add_argument("--exploration-constant", type=float, default=1.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="games/")
    parser.add_argument("--render-mode", type=str, default=None)

    args = parser.parse_args()

    generate_self_play_data(
        num_games=args.num_games,
        num_simulations=args.num_simulations,
        exploration_constant=args.exploration_constant,
        render_mode=args.render_mode,
        seed=args.seed,
        start_index=args.start_index,
        output_dir=args.output_dir,
    )
