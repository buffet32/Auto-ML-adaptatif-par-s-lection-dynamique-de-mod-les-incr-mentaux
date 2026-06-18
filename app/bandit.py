import random
import math


class EpsilonGreedyBandit:
    def __init__(self, arms, epsilon=0.1):
        self.arms = list(arms)
        self.epsilon = epsilon
        self.reset()

    def reset(self):
        self.counts = {arm: 0 for arm in self.arms}
        self.values = {arm: 0.0 for arm in self.arms}

    def select_arm(self):
        # Exploration aléatoire
        if random.random() < self.epsilon:
            return random.choice(self.arms)

        return self.best_arm()

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]

        value = self.values[arm]

        # moyenne incrémentale
        new_value = value + (reward - value) / n
        self.values[arm] = new_value

    def best_arm(self):
        return max(self.values, key=self.values.get)

    def decay_scores(self, factor=0.5):
        for arm in self.arms:
            self.values[arm] *= factor


class UCB1Bandit:
    def __init__(self, arms, c=2.0):
        self.arms = list(arms)
        self.c = c
        self.reset()

    def reset(self):
        self.counts = {arm: 0 for arm in self.arms}
        self.values = {arm: 0.0 for arm in self.arms}
        self.total_counts = 0

    def select_arm(self):

        # IMPORTANT :
        # explorer chaque modèle au moins une fois
        for arm in self.arms:
            if self.counts[arm] == 0:
                return arm

        ucb_scores = {}

        for arm in self.arms:
            bonus = self.c * math.sqrt(
                math.log(self.total_counts) / self.counts[arm]
            )

            ucb_scores[arm] = self.values[arm] + bonus

        return max(ucb_scores, key=ucb_scores.get)

    def update(self, arm, reward):
        self.total_counts += 1
        self.counts[arm] += 1

        n = self.counts[arm]
        value = self.values[arm]

        new_value = value + (reward - value) / n
        self.values[arm] = new_value

    def best_arm(self):
        return max(self.values, key=self.values.get)

    def decay_scores(self, factor=0.5):
        for arm in self.arms:
            self.values[arm] *= factor


def create_bandit(bandit_type, arms, epsilon=0.1, c=2.0):

    if bandit_type.lower() == "epsilon_greedy":
        return EpsilonGreedyBandit(
            arms=arms,
            epsilon=epsilon,
        )

    if bandit_type.lower() == "ucb1":
        return UCB1Bandit(
            arms=arms,
            c=c,
        )

    raise ValueError(f"Unknown bandit type: {bandit_type}")
