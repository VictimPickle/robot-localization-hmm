"""Log-domain sum-product and max-product on the same sparse graph."""

import numpy as np

from .model import GridWorld, log_values


class ImpossibleObservation(ValueError):
    """No reachable state can emit the supplied observation."""


def normalize(log_weights, step):
    total = np.logaddexp.reduce(log_weights)
    if not np.isfinite(total):
        raise ImpossibleObservation(f"zero probability for observations through step {step}")
    return log_weights - total


class GridWorldHMM(GridWorld):
    def _prior(self, prior):
        if prior is None:
            return np.full(self.n_states, -np.log(self.n_states))
        weights = np.asarray(prior, dtype=float)
        if (weights.shape != (self.n_states,) or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.any(weights > 0)):
            raise ValueError("prior needs one finite nonnegative weight per state and positive mass")
        return normalize(log_values(weights), 0)

    def _steps(self, actions, observations):
        if len(actions) != len(observations):
            raise ValueError("expected one observation per action")
        for action, observation in zip(actions, observations):
            yield self.transitions(action), self.log_likelihood(observation)

    def _forward(self, actions, observations, prior):
        history = [self._prior(prior)]
        for t, (edges, likelihood) in enumerate(self._steps(actions, observations), 1):
            predicted = np.full(self.n_states, -np.inf)
            np.logaddexp.at(
                predicted, edges.target, history[-1][edges.source] + edges.log_probability
            )
            history.append(normalize(predicted + likelihood, t))
        return history

    def forward_filter(self, actions, observations, prior=None):
        """Return P(S_t | observations 1..t), including the prior."""
        return [np.exp(row) for row in self._forward(actions, observations, prior)]

    def smooth(self, actions, observations, prior=None):
        """Return P(S_t | observations 1..T) by passing messages backwards."""
        history = self._forward(actions, observations, prior)
        backward = np.zeros(self.n_states)
        for t in reversed(range(len(actions))):
            edges = self.transitions(actions[t])
            future = backward + self.log_likelihood(observations[t])
            backward = np.full(self.n_states, -np.inf)
            np.logaddexp.at(
                backward, edges.source, edges.log_probability + future[edges.target]
            )
            backward -= backward.max()
            history[t] = normalize(history[t] + backward, t)
        return [np.exp(row) for row in history]

    def viterbi(self, actions, observations, prior=None):
        """Return the MAP path and its joint log probability with the readings."""
        scores = self._prior(prior)
        parents = []
        for t, (edges, likelihood) in enumerate(self._steps(actions, observations), 1):
            candidates = scores[edges.source] + edges.log_probability
            best = np.full(self.n_states, -np.inf)
            np.maximum.at(best, edges.target, candidates)
            # Break ties by the lowest predecessor index, independent of edge order.
            wins = candidates == best[edges.target]
            parent = np.full(self.n_states, self.n_states, dtype=np.intp)
            np.minimum.at(parent, edges.target[wins], edges.source[wins])
            parents.append(parent)
            scores = best + likelihood
            if not np.isfinite(scores).any():
                raise ImpossibleObservation(f"zero probability for observations through step {t}")

        path = [int(scores.argmax())]
        log_probability = float(scores[path[0]])
        for parent in reversed(parents):
            path.append(int(parent[path[-1]]))
        return path[::-1], log_probability
