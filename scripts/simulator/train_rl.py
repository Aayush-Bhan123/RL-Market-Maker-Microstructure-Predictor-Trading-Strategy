#!/usr/bin/env python3
"""
Train RL agent for market making on the simulated order book
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import argparse

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.features.microstructure import MicrostructureFeatureExtractor
from src.predictor.short_term_predictor import PredictorWrapper, predictor_path
from src.rl.lob_env import LOBMarketMakingEnv


def train_predictor(n_steps: int = 20_000):
    """
    Fit the predictor to the next move of the mid, in ticks, on the simulated market.

    Returns it with its R-squared on the last 20% of steps, which it has not seen. Zero
    means no better than predicting no change; that is what to expect here, because the
    simulated price is a random walk.
    """
    env = LOBMarketMakingEnv(episode_length=n_steps)
    extractor = MicrostructureFeatureExtractor()
    stand_aside = np.array([1.0, 1.0, -1.0], dtype=np.float32)
    X, mids = [], []
    for _ in range(n_steps):
        env.step(stand_aside)
        book = env.lob.get_book_snapshot()
        features = extractor.extract_features(book["bids"], book["asks"])
        X.append(extractor.get_feature_vector(features))
        mids.append(features["mid"])

    X, y = np.array(X[:-1]), np.diff(mids) / env.tick_size
    cut = int(0.8 * len(y))
    predictor = PredictorWrapper("nn", input_dim=X.shape[1])
    predictor.train(X[:cut], y[:cut])
    error = y[cut:] - predictor.predict_batch(X[cut:])
    return predictor, 1.0 - np.sum(error**2) / np.sum(y[cut:] ** 2)


def evaluate(policy, make_env, episodes: int = 20):
    """Mean P&L, |inventory| and reward per episode of policy(observation, inventory)"""
    pnl, inventory, reward = [], [], 0.0
    for seed in range(episodes):
        env = make_env()
        obs, info = env.reset(seed=1_000_000 + seed)
        done = False
        while not done:
            obs, r, terminated, truncated, info = env.step(policy(obs, info["inventory"]))
            done = terminated or truncated
            reward += r
            inventory.append(abs(info["inventory"]))
        pnl.append(info["pnl"])
    return np.mean(pnl), np.mean(inventory), reward / episodes


def quote_rule(half_spread: float, lean: float):
    """Quote half_spread ticks from mid, moved by lean ticks per share held to shed inventory"""

    def policy(obs, inventory):
        offsets = np.array([half_spread + lean * inventory, half_spread - lean * inventory])
        return np.append(np.clip(offsets, 0, 10) / 5 - 1, 1.0)

    return policy


def main():
    parser = argparse.ArgumentParser(description="Train RL market-making agent")
    parser.add_argument(
        "--episodes", type=int, default=1000, help="Number of training episodes (1,000 steps each)"
    )
    parser.add_argument(
        "--save-path", type=str, default="models/rl_mm_agent", help="Path to save trained model"
    )
    parser.add_argument(
        "--use-predictor",
        action="store_true",
        help="Train the microstructure predictor and add its forecast to the observations",
    )

    args = parser.parse_args()
    torch.set_num_threads(1)  # the networks are tiny; more threads run 10x slower on a busy machine
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    predictor = None
    if args.use_predictor:
        print("Training the predictor...")
        predictor, r2 = train_predictor()
        predictor.save(predictor_path(args.save_path))
        print(f"Predictor R-squared on unseen steps: {r2:+.3f} (0 = no better than 'no change')")

    def make_env():
        return LOBMarketMakingEnv(use_predictor=args.use_predictor, predictor=predictor)

    model = PPO(
        "MlpPolicy",
        make_vec_env(make_env, n_envs=4),
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,  # with 0.01 the quotes stay too random and learning stalls
    )

    print(f"Training for {args.episodes} episodes...")
    model.learn(total_timesteps=args.episodes * 1000)
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}.zip")

    # An agent is only worth using if it beats rules that need no training
    print("\nOn 20 simulated episodes it was not trained on (per episode):")
    print(f"{'':34s}{'P&L $':>8s}{'|inventory|':>13s}{'reward':>10s}")
    for name, policy in [
        ("trained agent", lambda obs, inventory: model.predict(obs, deterministic=True)[0]),
        ("fixed quotes, 2 ticks from mid", quote_rule(2.0, 0.0)),
        ("2.5 ticks, leaning on inventory", quote_rule(2.5, 0.2)),
    ]:
        pnl, inventory, reward = evaluate(policy, make_env)
        print(f"{name:34s}{pnl:8.2f}{inventory:13.1f}{reward:10.0f}")


if __name__ == "__main__":
    main()
