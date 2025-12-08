from abc import ABC, abstractmethod
import numpy as np
from scipy.stats import norm, bernoulli
import matplotlib.pyplot as plt

class BanditEnv:
    """Класс среды многорукого бандита с фиксированными распределениями наград."""
    def __init__(self, distributions):
        """
        Инициализируем среду списком распределений наград для каждой ручки.
        :param distributions: список распределений; у каждого должен быть метод rvs() и атрибут/метод mean.
        """
        self.distributions = distributions
        self.n_arms = len(distributions)
        self.means = []
        for dist in distributions:
            m = dist.mean
            if callable(m):
                m = dist.mean()
            self.means.append(float(m))
        self.optimal_arm = int(np.argmax(self.means))
        self.optimal_mean = self.means[self.optimal_arm]

    def step(self, action):
        """
        Выполнить шаг взаимодействия со средой: выбрать ручку и получить награду.
        :param action: индекс выбранной ручки.
        :return: сгенерированное значение награды.
        """
        if action < 0 or action >= self.n_arms:
            raise ValueError(f"Недопустимое действие: {action}. Допустимые значения: 0..{self.n_arms - 1}")
        reward = self.distributions[action].rvs()
        return reward

class BanditStrategy(ABC):
    """
    Абстрактный базовый класс для стратегии многорукого бандита.
    Определяет интерфейс методов выбора действия и обновления по награде.
    """
    def __init__(self, n_arms):
        """
        :param n_arms: количество доступных действий (ручек) в среде.
        """
        self.n_arms = n_arms

    @abstractmethod
    def select_action(self):
        """Выбрать действие (номер ручки) на текущем шаге."""
        raise NotImplementedError("Метод select_action() должен быть реализован в подклассе.")

    @abstractmethod
    def update(self, action, reward):
        """
        Обновить внутреннее состояние стратегии по результатам выбранного действия и полученной награды.
        :param action: индекс выбранной ручки.
        :param reward: наблюдаемая награда.
        """
        raise NotImplementedError("Метод update() должен быть реализован в подклассе.")

class EpsilonGreedy(BanditStrategy):
    """Реализация ε-жадной стратегии многорукого бандита."""
    def __init__(self, n_arms, epsilon=0.1):
        """
        :param n_arms: количество ручек.
        :param epsilon: вероятность случайного (исследовательского) выбора действия.
        """
        super().__init__(n_arms)
        self.epsilon = epsilon
        self.Q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def select_action(self):
        """
        Выбрать действие согласно ε-жадной политике:
        - с вероятностью epsilon выбирается случайная ручка;
        - с вероятностью (1 - epsilon) выбирается ручка с максимальным Q.
        """
        # Исследование
        if np.random.rand() < self.epsilon:
            action = np.random.randint(0, self.n_arms)
        # Эксплуатация
        else:
            max_Q = np.max(self.Q)  # Находим максимальное значение Q(среднее вознаграждения) среди всех ручек
            candidate_actions = np.where(self.Q == max_Q)[0]
            action = np.random.choice(candidate_actions)
        return int(action)

    def update(self, action, reward):
        """
        Обновить оценку Q для выбранной ручки по формуле инкрементального среднего.
        """
        self.counts[action] += 1
        n = self.counts[action]
        q_old = self.Q[action]
        self.Q[action] = q_old + (reward - q_old) / n

class SoftmaxStrategy(BanditStrategy):
    """Стратегия на основе softmax-преобразования оценок Q."""
    def __init__(self, n_arms):
        """
        :param n_arms: количество ручек.
        :param tau: параметр температуры; управляет степенью случайности выбора.
        """
        super().__init__(n_arms)
        self.Q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """
        Численно стабильный softmax:
            softmax(x)_i = exp(x_i - max_x) / sum_j exp(x_j - max_x)
        """
        max_x = np.max(x)
        shifted = x - max_x
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def select_action(self):
        """
        Выбор действия по распределению softmax от текущих Q
        с убывающей температурой:
            theta_t = 1 / log(sum(counts) + 2)
        """
        total_pulls = np.sum(self.counts)
        # Формула температуры из статьи: 1 / log(sum(n) + 2)
        theta = 1.0 / np.log(total_pulls + 2.0)

        # Масштабируем Q температурой theta
        scaled_Q = self.Q / theta
        # Вычисляем вероятности действий через softmax
        probs = self._softmax(scaled_Q)

        # Сэмплируем действие согласно этим вероятностям
        action = np.random.choice(self.n_arms, p=probs)
        return int(action)

    def update(self, action, reward):
        """
        Обновление Q по формуле инкрементального среднего для softmax-стратегии.
        """
        self.counts[action] += 1
        n = self.counts[action]
        q_old = self.Q[action]
        self.Q[action] = q_old + (reward - q_old) / n

class UCBStrategy(BanditStrategy):
    """Реализация стратегии Upper Confidence Bound (UCB1)."""
    def __init__(self, n_arms, c=1.0):
        """
        :param n_arms: количество ручек.
        :param c: коэффициент в формуле бонуса за неопределённость.
        """
        super().__init__(n_arms)
        self.c = c
        self.Q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)
        self.total_count = 0

    def select_action(self):
        """
        Выбор действия по правилу UCB1:
        Q_i + c * sqrt( (2 * ln t) / N_i ),
        где t — номер шага (total_count), N_i — число выборов ручки i.
        """
        self.total_count += 1
        for i in range(self.n_arms):
            if self.counts[i] == 0:
                return i
        ucb_values = np.zeros(self.n_arms)
        for i in range(self.n_arms):
            bonus = np.sqrt(self.c * np.log(self.total_count) / self.counts[i])
            ucb_values[i] = self.Q[i] + bonus
        action = int(np.argmax(ucb_values))
        return action

    def update(self, action, reward):
        """
        Обновление оценки Q для выбранной ручки по формуле инкрементального среднего.
        """
        self.counts[action] += 1
        n = self.counts[action]
        q_old = self.Q[action]
        self.Q[action] = q_old + (reward - q_old) / n

class ThompsonSampling(BanditStrategy):
    """Реализация Thompson Sampling для случая с бинарной наградой (распределение Бернулли)."""
    def __init__(self, n_arms):
        """
        :param n_arms: количество ручек.
        """
        super().__init__(n_arms)
        self.successes = np.zeros(n_arms)
        self.failures = np.zeros(n_arms)
        self.Q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)

    def select_action(self):
        """
        Выбор действия по алгоритму Thompson Sampling:
        для каждой ручки сэмплируем параметр из Beta(α_i, β_i) и выбираем ручку с максимальным сэмплом.
        """
        samples = []  # Список для хранения сэмплов из бета-распределений
        for i in range(self.n_arms):
            alpha = self.successes[i] + 1.0  # Параметр α = успехи + 1
            beta_param = self.failures[i] + 1.0  # Параметр β = неудачи + 1
            sample = np.random.beta(alpha, beta_param)
            samples.append(sample)
        action = int(np.argmax(samples))
        return action

    def update(self, action, reward):
        """
        Обновление параметров бета-распределения и оценок Q по наблюдаемой бинарной награде.
        """
        self.counts[action] += 1
        if reward > 0:
            self.successes[action] += 1
        else:
            self.failures[action] += 1
        total = self.successes[action] + self.failures[action]
        if total > 0:
            self.Q[action] = self.successes[action] / total


class FixedABStrategy(BanditStrategy):
    """
    Классическая A/B/n-стратегия с фиксированным распределением трафика.
    Не использует награды для обучения: доли трафика заданы заранее и не меняются.
    """
    def __init__(self, n_arms, probs=None):
        """
        :param n_arms: количество ручек (вариантов).
        :param probs: список вероятностей длины n_arms.
                      Если None, используется равномерное распределение (1/n_arms для каждой ручки).
        """
        super().__init__(n_arms)
        if probs is None:
            # Равномерное распределение трафика между всеми ручками
            self.probs = np.ones(n_arms) / n_arms
        else:
            probs = np.array(probs, dtype=float)
            if len(probs) != n_arms:
                raise ValueError(f"Длина probs ({len(probs)}) не равна n_arms ({n_arms})")
            if np.any(probs < 0):
                raise ValueError("Вероятности в probs не могут быть отрицательными")
            s = probs.sum()
            if s == 0:
                raise ValueError("Сумма вероятностей в probs не может быть равна 0")
            self.probs = probs / s  # нормализуем, чтобы сумма была 1.0

        self.counts = np.zeros(n_arms, dtype=int)

    def select_action(self):
        """
        Выбрать ручку согласно фиксированному распределению вероятностей self.probs.
        """
        action = np.random.choice(self.n_arms, p=self.probs)
        return int(action)

    def update(self, action, reward):
        """
        Классический A/B/n-эксперимент не меняет распределение трафика
        в зависимости от награды, но для статистики можно считать выборы.
        """
        self.counts[action] += 1


def simulate_strategy(env, strategy, steps):
    """
    Запустить симуляцию заданной стратегии на указанном числе шагов.
    :param env: объект BanditEnv.
    :param strategy: объект стратегии (наследник BanditStrategy).
    :param steps: количество шагов симуляции.
    :return: кортеж списков (avg_rewards, regrets, opt_freqs, total_rewards).
    """
    avg_rewards = []
    regrets = []
    opt_freqs = []
    total_rewards = []
    total_reward = 0.0
    regret = 0.0
    opt_count = 0
    for t in range(1, steps + 1):
        action = strategy.select_action()
        reward = env.step(action)  # Среда генерирует награду за выбранное действие
        strategy.update(action, reward)
        total_reward += reward
        regret += env.optimal_mean - reward
        if action == env.optimal_arm:  # Если выбрана оптимальная ручка
            opt_count += 1  # Увеличиваем счётчик оптимальных выборов
        avg_rewards.append(total_reward / t)
        regrets.append(regret)
        opt_freqs.append(opt_count / t)
        total_rewards.append(total_reward)
    return avg_rewards, regrets, opt_freqs, total_rewards

def plot_metrics(results_dict, steps):
    """
    Построить графики метрик по результатам симуляции нескольких стратегий.
    :param results_dict: словарь формата {"Имя стратегии": (avg_rewards, regrets, opt_freqs, total_rewards)}.
    :param steps: количество шагов симуляции.
    """
    x = np.arange(steps)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    for label, (avg_r, reg, opt_f, total_r) in results_dict.items():
        axs[0, 0].plot(x, avg_r, label=label)
        axs[0, 1].plot(x, reg, label=label)
        axs[1, 0].plot(x, opt_f, label=label)
        axs[1, 1].plot(x, total_r, label=label)

    axs[0, 0].set_title("Средняя награда")
    axs[0, 1].set_title("Кумулятивный regret")
    axs[1, 0].set_title("Доля оптимальных выборов")
    axs[1, 1].set_title("Суммарная награда")

    for ax_row in axs:
        for ax in ax_row:
            ax.set_xlabel("Шаг")
            ax.set_ylabel("Значение")
            ax.grid(True)
            ax.legend()

    plt.tight_layout()
    plt.show()


def simulate_strategy_many(env, strategy_class, strategy_kwargs, steps, n_runs):
    """
    Многократный прогон одной стратегии для сглаживания шума.
    :param env: объект BanditEnv (стационарная среда).
    :param strategy_class: класс стратегии (не экземпляр!), например EpsilonGreedy.
    :param strategy_kwargs: dict с параметрами стратегии, например {"n_arms": 3, "epsilon": 0.1}.
    :param steps: число шагов в одном прогоне.
    :param n_runs: число повторений (сколько раз заново запускать стратегию).
    :return: словарь с средними и std по каждой метрике.
    """
    all_avg_rewards = []
    all_regrets = []
    all_opt_freqs = []
    all_total_rewards = []

    for run_idx in range(n_runs):
        # на каждый прогон создаём НОВУЮ стратегию
        strategy = strategy_class(**strategy_kwargs)
        avg_r, reg, opt_f, total_r = simulate_strategy(env, strategy, steps)
        all_avg_rewards.append(avg_r)
        all_regrets.append(reg)
        all_opt_freqs.append(opt_f)
        all_total_rewards.append(total_r)

    all_avg_rewards = np.array(all_avg_rewards)      # shape: (n_runs, steps)
    all_regrets = np.array(all_regrets)
    all_opt_freqs = np.array(all_opt_freqs)
    all_total_rewards = np.array(all_total_rewards)

    stats = {
        "avg_rewards_mean": all_avg_rewards.mean(axis=0),
        "avg_rewards_std": all_avg_rewards.std(axis=0),
        "regrets_mean": all_regrets.mean(axis=0),
        "regrets_std": all_regrets.std(axis=0),
        "opt_freqs_mean": all_opt_freqs.mean(axis=0),
        "opt_freqs_std": all_opt_freqs.std(axis=0),
        "total_rewards_mean": all_total_rewards.mean(axis=0),
        "total_rewards_std": all_total_rewards.std(axis=0),
    }
    return stats


def plot_metrics_mean_std(results_dict, steps):
    """
    Построить графики метрик по результатам усреднённой симуляции.
    :param results_dict: словарь формата
        {
          "Имя стратегии": {
              "avg_rewards_mean": ...,
              "avg_rewards_std": ...,
              "regrets_mean": ...,
              "regrets_std": ...,
              "opt_freqs_mean": ...,
              "opt_freqs_std": ...,
              "total_rewards_mean": ...,
              "total_rewards_std": ...
          },
          ...
        }
    :param steps: количество шагов симуляции.
    """
    x = np.arange(steps)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    for label, stats in results_dict.items():
        avg_m = stats["avg_rewards_mean"]
        reg_m = stats["regrets_mean"]
        opt_m = stats["opt_freqs_mean"]
        tot_m = stats["total_rewards_mean"]

        axs[0, 0].plot(x, avg_m, label=label)

        axs[0, 1].plot(x, reg_m, label=label)

        axs[1, 0].plot(x, opt_m, label=label)

        axs[1, 1].plot(x, tot_m, label=label)

    axs[0, 0].set_title("Средняя награда")
    axs[0, 1].set_title("Кумулятивный regret")
    axs[1, 0].set_title("Доля оптимальных выборов")
    axs[1, 1].set_title("Суммарная награда")

    for ax_row in axs:
        for ax in ax_row:
            ax.set_xlabel("Шаг")
            ax.set_ylabel("Значение")
            ax.legend()
            ax.grid(True)

    plt.tight_layout()
    plt.show()

