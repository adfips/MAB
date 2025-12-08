from MAB import *


def main():
    np.random.seed(42)
    # Среда куда передаем список распределений
    env = BanditEnv([
        bernoulli(0.3),  # Ручка 0: вероятность успеха 0.3
        bernoulli(0.5),
        bernoulli(0.7),
        bernoulli(0.3),
    ])
    # Кол-во шагов t
    steps = 300
    # Кол-во прогонок для усреднения
    n_runs = 300
    # Алгоритмы которые хотим тестировать
    results = {
        "EpsilonGreedy e = 0.1": simulate_strategy_many(
            env=env,
            strategy_class=EpsilonGreedy,
            strategy_kwargs={"n_arms": env.n_arms, "epsilon": 0.1},
            steps=steps,
            n_runs=n_runs
        ),
        "Softmax": simulate_strategy_many(
            env=env,
            strategy_class=SoftmaxStrategy,
            strategy_kwargs={"n_arms": env.n_arms},
            steps=steps,
            n_runs=n_runs
        ),
        "UCB c = 0.25": simulate_strategy_many(
            env=env,
            strategy_class=UCBStrategy,
            strategy_kwargs={"n_arms": env.n_arms, "c": 0.5},
            steps=steps,
            n_runs=n_runs
        ),
        "ThompsonSampling": simulate_strategy_many(
            env=env,
            strategy_class=ThompsonSampling,
            strategy_kwargs={"n_arms": env.n_arms},
            steps=steps,
            n_runs=n_runs
        ),
        "AB": simulate_strategy_many(
            env=env,
            strategy_class=FixedABStrategy,
            strategy_kwargs={"n_arms": env.n_arms},
            steps=steps,
            n_runs=n_runs
        )
    }

    # Рисуем усреднённые кривые
    plot_metrics_mean_std(results, steps)


if __name__ == "__main__":
    main()
