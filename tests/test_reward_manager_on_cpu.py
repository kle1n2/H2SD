from verl.workers.reward_manager import NaiveRewardManager, get_reward_manager_cls


def test_naive_reward_manager_imports_without_a_registry_cycle() -> None:
    assert get_reward_manager_cls("naive") is NaiveRewardManager
