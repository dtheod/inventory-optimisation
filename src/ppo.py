"""A small PPO implementation for the inventory simulator.

HDPO differentiates through `simulate`. PPO treats the same simulator as a
black box: it samples orders, observes the week's cost, and nudges the policy
towards actions whose advantage was positive. The clipped objective is the one
in Schulman et al. and in PyTorch's PPO tutorial:
https://docs.pytorch.org/tutorials/intermediate/reinforcement_ppo.html

This file stays in plain PyTorch so the project does not need TorchRL.
"""

from dataclasses import dataclass

import torch

from data import InventoryData
from policies import PPOPolicy
from simulator import MAX_LEAD_TIME, State, advance, to_valid_order

# Same unscored prefix as train.WARM_UP. Imported here to avoid a cycle with train.py.
WARM_UP = 8

# Defaults follow the usual PPO recipe, scaled to weekly inventory episodes.
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
PPO_EPOCHS = 4
MINIBATCH_SIZE = 4096
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5


@dataclass
class Rollout:
    """One vectorised replay of every series, stored for the PPO update."""

    features: torch.Tensor  # [weeks, series, features]
    raw_actions: torch.Tensor  # [weeks, series], pre-relu samples
    log_probs: torch.Tensor  # [weeks, series]
    values: torch.Tensor  # [weeks, series]
    rewards: torch.Tensor  # [weeks, series]
    scored_cost: torch.Tensor  # total cost on the scored weeks, for logging


def collect_rollout(
    policy: PPOPolicy,
    data: InventoryData,
    start: int,
    end: int,
    warm_up: int = WARM_UP,
    sample: bool = True,
) -> Rollout:
    """Replay weeks `start`..`end` with the same transitions as `simulate`.

    Rewards are zero during warm-up, matching HDPO's unscored prefix. After
    that the reward is minus the week's cost, divided by typical demand so
    slow and fast series produce advantages on a similar scale.
    """
    state = State(
        on_hand=data.initial_stock,
        in_transit=torch.zeros(len(data.initial_stock), MAX_LEAD_TIME),
    )
    order_slot = torch.nn.functional.one_hot(data.lead_time - 1, MAX_LEAD_TIME)

    features, raw_actions, log_probs, values, rewards = [], [], [], [], []
    scored_cost = torch.zeros((), dtype=torch.float32)

    for week in range(start, end):
        obs = policy.features(state, data, week)
        dist = policy.distribution(obs)
        if sample:
            raw = dist.sample()
        else:
            raw = dist.mean
        weeks_of_demand = torch.relu(raw)
        wanted = weeks_of_demand * data.typical_demand
        order = to_valid_order(wanted, data)
        next_state, lost_margin, spoilage, holding, _, _ = advance(
            state, order, data, week, order_slot
        )
        week_cost = lost_margin + spoilage + holding
        if week >= start + warm_up:
            reward = -week_cost / data.typical_demand
            scored_cost = scored_cost + week_cost.sum()
        else:
            reward = torch.zeros_like(week_cost)

        features.append(obs.detach())
        raw_actions.append(raw.detach())
        log_probs.append(dist.log_prob(raw).detach())
        values.append(policy.value(obs).detach())
        rewards.append(reward.detach())
        state = State(next_state.on_hand.detach(), next_state.in_transit.detach())

    return Rollout(
        features=torch.stack(features),
        raw_actions=torch.stack(raw_actions),
        log_probs=torch.stack(log_probs),
        values=torch.stack(values),
        rewards=torch.stack(rewards),
        scored_cost=scored_cost.detach(),
    )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = GAMMA,
    lam: float = GAE_LAMBDA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation, independent across series.

    `rewards` and `values` have shape [weeks, series]. The episode ends after
    the last stored week, so the bootstrap value past that week is zero.
    """
    n_weeks, n_series = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(n_series, dtype=rewards.dtype, device=rewards.device)
    next_value = torch.zeros(n_series, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(n_weeks)):
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def ppo_update(
    policy: PPOPolicy,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = CLIP_EPS,
    epochs: int = PPO_EPOCHS,
    minibatch_size: int = MINIBATCH_SIZE,
    value_coef: float = VALUE_COEF,
    entropy_coef: float = ENTROPY_COEF,
) -> None:
    """Several clipped policy-gradient epochs on one collected rollout."""
    features = rollout.features.reshape(-1, rollout.features.shape[-1])
    raw_actions = rollout.raw_actions.reshape(-1)
    old_log_probs = rollout.log_probs.reshape(-1)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = features.shape[0]
    batch = min(minibatch_size, n)
    for _ in range(epochs):
        permutation = torch.randperm(n)
        for start in range(0, n, batch):
            index = permutation[start : start + batch]
            dist = policy.distribution(features[index])
            new_log_probs = dist.log_prob(raw_actions[index])
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_log_probs - old_log_probs[index])
            unclipped = ratio * advantages[index]
            clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages[index]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(
                policy.value(features[index]), returns[index]
            )
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
