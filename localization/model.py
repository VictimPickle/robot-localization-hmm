"""Finite grid dynamics and conditionally independent sensor models."""

from dataclasses import dataclass
from operator import index

import numpy as np

WALL_TABLE = (
    (0.70, 0.20, 0.10),
    (0.20, 0.60, 0.20),
    (0.10, 0.30, 0.60),
    (0.05, 0.15, 0.80),
)
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def integer(value, name, minimum=0, stop=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = index(value)
    if value < minimum or (stop is not None and value >= stop):
        raise ValueError(f"{name} out of range: {value}")
    return value


def probabilities(values, shape, name, normalized=False):
    data = np.array(values, dtype=float, copy=True)
    if data.shape != shape or not np.all((0 <= data) & (data <= 1)):
        raise ValueError(f"{name} must have shape {shape} with values in [0, 1]")
    if normalized and not np.allclose(data.sum(axis=-1), 1, atol=1e-12, rtol=0):
        raise ValueError(f"{name} rows must sum to 1")
    return data


def log_values(values):
    """Preserve structural zeros as -inf."""
    with np.errstate(divide="ignore"):
        return np.log(values)


@dataclass(frozen=True)
class Edges:
    source: np.ndarray
    target: np.ndarray
    probability: np.ndarray
    log_probability: np.ndarray
    offsets: np.ndarray

    def dense(self):
        size = len(self.offsets) - 1
        matrix = np.zeros((size, size))
        matrix[self.source, self.target] = self.probability
        return matrix


class GridWorld:
    """Coordinates start at the upper left. Heading indices increase clockwise."""

    ORIENTS = ("N", "E", "S", "W")
    ACTIONS = ("F", "L", "R", "S")

    def __init__(
        self, width=4, height=5, beacon_positions=None, p_forward=0.7,
        p_side=0.25, p_forward_stay=0.05, p_turn_success=0.9,
        beacon_probs=(0.85, 0.4, 0.1), wall_sensor_table=None, seed=None,
    ):
        self.W = integer(width, "width", 1)
        self.H = integer(height, "height", 1)
        self.n_orients = len(self.ORIENTS)
        self.n_states = self.W * self.H * self.n_orients
        self.rng = np.random.default_rng(seed)
        if beacon_positions is None:
            beacon_positions = [(0, 0), (self.W - 1, self.H // 2), (self.W // 3, self.H - 1)]
        self.beacons = list(dict.fromkeys(
            (integer(x, "beacon x", stop=self.W), integer(y, "beacon y", stop=self.H))
            for x, y in beacon_positions
        ))
        motion = probabilities(
            [p_forward, p_side, p_forward_stay], (3,), "forward probabilities", True
        )
        self.p_forward, self.p_side, self.p_forward_stay = motion
        self.p_turn_success = float(probabilities(p_turn_success, (), "p_turn_success"))
        self.beacon_probs = probabilities(beacon_probs, (3,), "beacon_probs")
        self.wall_sensor_table = probabilities(
            WALL_TABLE if wall_sensor_table is None else wall_sensor_table,
            (4, 3), "wall_sensor_table", True,
        )
        self.edges = {a: self._build_edges(a) for a in self.ACTIONS}
        self._prepare_sensors()

    @property
    def transition_matrices(self):
        """Compatibility view for small examples. Inference uses only sparse edges."""
        return {action: edges.dense() for action, edges in self.edges.items()}

    def state_to_tuple(self, idx):
        state = integer(idx, "state", stop=self.n_states)
        heading, cell = divmod(state, self.W * self.H)
        y, x = divmod(cell, self.W)
        return x, y, heading

    def tuple_to_state(self, x, y, d):
        x = integer(x, "x", stop=self.W)
        y = integer(y, "y", stop=self.H)
        d = integer(d, "heading", stop=4)
        return (d * self.H + y) * self.W + x

    def position_grid(self, belief):
        """Marginalize heading before selecting a position estimate."""
        return np.asarray(belief).reshape(4, self.H, self.W).sum(axis=0)

    def _outcomes(self, state, action):
        x, y, d = self.state_to_tuple(state)
        if action == "S":
            yield state, 1.0
        elif action in ("L", "R"):
            turn = -1 if action == "L" else 1
            yield self.tuple_to_state(x, y, (d + turn) % 4), self.p_turn_success
            yield state, 1 - self.p_turn_success
        else:
            yield state, self.p_forward_stay
            for turn, mass in ((0, self.p_forward), (-1, self.p_side / 2), (1, self.p_side / 2)):
                heading = (d + turn) % 4
                dx, dy = DIRECTIONS[heading]
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.W and 0 <= ny < self.H):
                    nx, ny = x, y
                yield self.tuple_to_state(nx, ny, heading), mass

    def _build_edges(self, action):
        source, target, weights, offsets = [], [], [], [0]
        for state in range(self.n_states):
            # At walls, staying and a blocked forward move can yield the same state.
            row = {}
            for dest, mass in self._outcomes(state, action):
                if mass > 0:
                    row[dest] = row.get(dest, 0.0) + mass
            for dest in sorted(row):
                source.append(state)
                target.append(dest)
                weights.append(row[dest])
            offsets.append(len(target))
        return Edges(
            np.array(source), np.array(target), np.array(weights),
            log_values(weights), np.array(offsets),
        )

    def _prepare_sensors(self):
        d, cell = np.divmod(np.arange(self.n_states), self.W * self.H)
        y, x = np.divmod(cell, self.W)
        distance = np.full(self.n_states, 2)
        for bx, by in self.beacons:
            distance = np.minimum(distance, abs(x - bx) + abs(y - by))
        self._detection = self.beacon_probs[distance]
        ahead = np.choose(d, (y, self.W - 1 - x, self.H - 1 - y, x))
        self._wall = self.wall_sensor_table[np.minimum(ahead, 3)]
        self._log_beacon = log_values([1 - self._detection, self._detection])
        self._log_wall = log_values(self._wall.T)

    def log_likelihood(self, observation):
        """None in either channel marginalizes that measurement out."""
        seen, wall = observation
        result = np.zeros(self.n_states)
        if seen is not None:
            if not isinstance(seen, (bool, np.bool_)):
                raise ValueError("beacon observation must be True, False or None")
            result += self._log_beacon[int(seen)]
        if wall is not None:
            result += self._log_wall[integer(wall, "wall reading", stop=3)]
        return result

    def observation_prob(self, state_idx, obs):
        state = integer(state_idx, "state", stop=self.n_states)
        return float(np.exp(self.log_likelihood(obs)[state]))

    def transitions(self, action):
        if action not in self.ACTIONS:
            raise ValueError(f"unknown action {action!r}, expected F, L, R or S")
        return self.edges[action]

    def simulate_step(self, state_idx, action):
        state = integer(state_idx, "state", stop=self.n_states)
        edges = self.transitions(action)
        start, stop = edges.offsets[state:state + 2]
        return int(self.rng.choice(edges.target[start:stop], p=edges.probability[start:stop]))

    def simulate_observation(self, state_idx):
        state = integer(state_idx, "state", stop=self.n_states)
        seen = self.rng.random() < self._detection[state]
        return bool(seen), int(self.rng.choice(3, p=self._wall[state]))

    def simulate_trajectory(self, T_steps, start_state=None, actions=None):
        """Return T+1 states, T actions and T post-action observations."""
        steps = integer(T_steps, "steps")
        if start_state is None:
            start_state = self.rng.integers(self.n_states)
        states = [integer(start_state, "start_state", stop=self.n_states)]
        if actions is None:
            actions = self.rng.choice(self.ACTIONS, size=steps).tolist()
        actions = list(actions)
        if len(actions) != steps:
            raise ValueError("expected one action per step")
        observations = []
        for action in actions:
            states.append(self.simulate_step(states[-1], action))
            observations.append(self.simulate_observation(states[-1]))
        return states, actions, observations
