"""Fit both policies on the training weeks."""

import copy
import time
from dataclasses import dataclass

import torch

from data import DEV_END, TRAIN_END, InventoryData
from policies import LOOKBACK, NeuralPolicy, OrderUpToPolicy, PPOPolicy
from simulator import Policy, Result, simulate

WARM_UP = 8  # unscored weeks at the start of every simulation


@dataclass
class TrainStats:
    """How much simulation and time a method needed to reach its best dev cost."""

    best_step: int
    best_dev_cost: float
    simulated_weeks: int  # training weeks replayed up to the best checkpoint
    env_steps: int  # simulated_weeks times the number of series
    wall_seconds: float
    steps_run: int


def cost_per_unit(result: Result) -> torch.Tensor:
    """Total cost divided by total demand: one number to compare policies."""
    return result.cost.sum() / result.demand.sum()


def evaluate(policy: Policy, data: InventoryData, start: int, end: int) -> Result:
    """Score a policy on weeks `start` to `end`, warming up just before them."""
    with torch.no_grad():  # no learning here, so skip the gradient bookkeeping
        return simulate(policy, data, start - WARM_UP, end, WARM_UP)


def tune_order_up_to(
    data: InventoryData, return_stats: bool = False
) -> OrderUpToPolicy | tuple[OrderUpToPolicy, TrainStats]:
    """Find the best safety multiplier for each SKU by trying a grid of values.

    It may use the training and dev weeks, the same weeks the neural policy sees.
    """
    started = time.perf_counter()
    multipliers = torch.arange(0.0, 4.01, 0.25)
    n_skus = int(data.sku.max()) + 1
    n_series = len(data.sku)
    # evaluate() starts WARM_UP weeks before LOOKBACK+WARM_UP and runs to DEV_END.
    weeks_per_grid = DEV_END - LOOKBACK
    costs = []
    for multiplier in multipliers:
        policy = OrderUpToPolicy(multiplier.expand(n_series))
        cost = evaluate(policy, data, LOOKBACK + WARM_UP, DEV_END).cost
        # Add up each SKU's cost over all stores.
        costs.append(torch.zeros(n_skus).index_add(0, data.sku, cost))
    best = torch.stack(costs).argmin(dim=0)  # best grid position per SKU
    policy = OrderUpToPolicy(multipliers[best][data.sku])
    simulated_weeks = int(len(multipliers) * weeks_per_grid)
    stats = TrainStats(
        best_step=len(multipliers) - 1,
        best_dev_cost=float("nan"),
        simulated_weeks=simulated_weeks,
        env_steps=simulated_weeks * n_series,
        wall_seconds=time.perf_counter() - started,
        steps_run=len(multipliers),
    )
    if return_stats:
        return policy, stats
    return policy


def train_neural_policy(
    data: InventoryData,
    steps: int,
    learning_rate: float = 3e-3,
    return_stats: bool = False,
) -> NeuralPolicy | tuple[NeuralPolicy, TrainStats]:
    """Train the network with HDPO.

    PPO would try random orders, see which did well, and nudge the policy that
    way. We do not need to guess: the simulator is differentiable, so backward()
    tells us directly how each weight affects the simulated cost. (Order rounding
    is the one approximation, see to_valid_order.)
    """
    started = time.perf_counter()
    policy = NeuralPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    best_cost, best_weights = float("inf"), policy.state_dict()
    best_step = 0
    train_weeks = TRAIN_END - LOOKBACK
    n_series = data.demand.shape[0]

    for step in range(steps):
        # 1. Replay the training weeks with the current policy.
        loss = cost_per_unit(simulate(policy, data, LOOKBACK, TRAIN_END, WARM_UP))
        # 2. Send the cost back through every week to every weight.
        optimizer.zero_grad()
        loss.backward()
        # 3. Limit the step size, since gradients through many weeks can spike.
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        # 4. Keep the version that does best on weeks it was not trained on.
        dev_cost = cost_per_unit(evaluate(policy, data, TRAIN_END, DEV_END)).item()
        if dev_cost < best_cost:
            best_cost, best_weights = dev_cost, copy.deepcopy(policy.state_dict())
            best_step = step
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  train {loss.item():.4f}  dev {dev_cost:.4f}")

    policy.load_state_dict(best_weights)
    simulated_weeks = (best_step + 1) * train_weeks
    stats = TrainStats(
        best_step=best_step,
        best_dev_cost=best_cost,
        simulated_weeks=simulated_weeks,
        env_steps=simulated_weeks * n_series,
        wall_seconds=time.perf_counter() - started,
        steps_run=steps,
    )
    if return_stats:
        return policy, stats
    return policy


def train_ppo_policy(
    data: InventoryData,
    steps: int,
    learning_rate: float = 3e-4,
    return_stats: bool = False,
) -> PPOPolicy | tuple[PPOPolicy, TrainStats]:
    """Train a stochastic policy with PPO on sampled simulator rewards.

    Each step replays the training weeks once, then runs a few clipped PPO
    epochs on that batch. Early stopping keeps the weights with the lowest
    cost on weeks 52-64, the same rule HDPO uses.
    """
    from ppo import collect_rollout, compute_gae, ppo_update

    started = time.perf_counter()
    policy = PPOPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    best_cost, best_weights = float("inf"), copy.deepcopy(policy.state_dict())
    best_step = 0
    train_weeks = TRAIN_END - LOOKBACK
    n_series = data.demand.shape[0]

    for step in range(steps):
        policy.train()
        with torch.no_grad():
            rollout = collect_rollout(policy, data, LOOKBACK, TRAIN_END, WARM_UP)
            advantages, returns = compute_gae(rollout.rewards, rollout.values)
        ppo_update(policy, optimizer, rollout, advantages, returns)

        policy.eval()
        scored_demand = data.demand[:, LOOKBACK + WARM_UP : TRAIN_END].sum()
        train_cost = (rollout.scored_cost / scored_demand).item()
        dev_cost = cost_per_unit(evaluate(policy, data, TRAIN_END, DEV_END)).item()
        if dev_cost < best_cost:
            best_cost, best_weights = dev_cost, copy.deepcopy(policy.state_dict())
            best_step = step
        if step % 50 == 0 or step == steps - 1:
            print(f"ppo  {step:4d}  train {train_cost:.4f}  dev {dev_cost:.4f}")

    policy.load_state_dict(best_weights)
    policy.eval()
    simulated_weeks = (best_step + 1) * train_weeks
    stats = TrainStats(
        best_step=best_step,
        best_dev_cost=best_cost,
        simulated_weeks=simulated_weeks,
        env_steps=simulated_weeks * n_series,
        wall_seconds=time.perf_counter() - started,
        steps_run=steps,
    )
    if return_stats:
        return policy, stats
    return policy
