"""Checks that PPO sees the same world as HDPO and that its updates are sane."""

import torch

from data import InventoryData
from policies import LOOKBACK, PPOPolicy
from ppo import collect_rollout, compute_gae, ppo_update
from simulator import MAX_LEAD_TIME, State, simulate
from train import evaluate, train_ppo_policy

WEEKS = 20


def make_data(n_series: int = 1, n_weeks: int = WEEKS, **overrides) -> InventoryData:
    """Series selling 10 units a week, with no rounding or spoilage."""
    values = {
        "demand": torch.full((n_series, n_weeks), 10.0),
        "promo": torch.zeros(n_series, n_weeks),
        "margin": torch.full((n_series, n_weeks), 2.0),
        "unit_cost": torch.full((n_series,), 3.0),
        "holding_cost": torch.full((n_series,), 0.5),
        "spoilage_rate": torch.zeros(n_series),
        "lead_time": torch.ones(n_series, dtype=torch.int64),
        "case_pack": torch.ones(n_series),
        "min_order": torch.ones(n_series),
        "initial_stock": torch.zeros(n_series),
        "typical_demand": torch.full((n_series,), 10.0),
        "sku": torch.arange(n_series),
    }
    return InventoryData(**(values | overrides))


def test_ppo_policy_cannot_see_current_or_future_demand():
    policy = PPOPolicy()
    state = State(torch.tensor([5.0]), torch.zeros(1, MAX_LEAD_TIME))
    week = LOOKBACK
    data = make_data()
    before = policy(state, data, week)
    data.demand[:, week:] = 999.0
    assert torch.equal(before, policy(state, data, week))


def test_deterministic_ppo_rollout_matches_simulate():
    torch.manual_seed(0)
    policy = PPOPolicy()
    data = make_data()
    rollout = collect_rollout(policy, data, start=LOOKBACK, end=WEEKS, warm_up=2, sample=False)
    result = simulate(policy, data, start=LOOKBACK, end=WEEKS, warm_up=2)
    assert torch.allclose(rollout.scored_cost, result.cost.sum())


def test_gae_matches_a_hand_calculation():
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.zeros(3, 1)
    advantages, returns = compute_gae(rewards, values, gamma=1.0, lam=1.0)
    assert advantages.squeeze(1).tolist() == [3.0, 2.0, 1.0]
    assert returns.squeeze(1).tolist() == [3.0, 2.0, 1.0]


def test_ppo_update_keeps_parameters_finite():
    torch.manual_seed(0)
    policy = PPOPolicy()
    data = make_data(n_series=4)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    rollout = collect_rollout(policy, data, start=LOOKBACK, end=WEEKS, warm_up=2)
    advantages, returns = compute_gae(rollout.rewards, rollout.values)
    ppo_update(policy, optimizer, rollout, advantages, returns, epochs=2, minibatch_size=16)
    for parameter in policy.parameters():
        assert torch.isfinite(parameter).all()


def test_ppo_training_selects_weights_on_dev_weeks():
    torch.manual_seed(0)
    data = make_data(n_series=2, n_weeks=78)
    policy, stats = train_ppo_policy(data, steps=2, return_stats=True)
    result = evaluate(policy, data, start=65, end=78)
    assert torch.isfinite(result.cost).all()
    assert stats.steps_run == 2
    assert stats.best_step in {0, 1}
    assert stats.simulated_weeks == (stats.best_step + 1) * (52 - LOOKBACK)
    assert stats.env_steps == stats.simulated_weeks * 2
