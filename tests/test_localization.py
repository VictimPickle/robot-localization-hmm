"""Compare exact inference to path enumeration on a tiny controlled world."""

from itertools import product
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from localization import GridWorldHMM, ImpossibleObservation
from localization.experiment import Run, benchmark, mask


class GridTests(unittest.TestCase):
    def test_round_trip_and_default_beacons(self):
        for width, height in [(1, 1), (2, 1), (4, 5), (8, 3)]:
            model = GridWorldHMM(width, height)
            for s in range(model.n_states):
                self.assertEqual(model.tuple_to_state(*model.state_to_tuple(s)), s)
            for x, y in model.beacons:
                self.assertTrue(0 <= x < width and 0 <= y < height)

    def test_transition_and_sensor_mass(self):
        model = GridWorldHMM()
        for matrix in model.transition_matrices.values():
            assert_allclose(matrix.sum(axis=1), 1)
            self.assertTrue(np.all(matrix >= 0))
        for state in range(model.n_states):
            joint = sum(model.observation_prob(state, obs)
                        for obs in product([True, False], range(3)))
            self.assertAlmostEqual(joint, 1)

    def test_blocked_motion_combines_duplicate_edges(self):
        model = GridWorldHMM(2, 2)
        north = model.tuple_to_state(0, 0, 0)
        west = model.tuple_to_state(0, 0, 3)
        east = model.tuple_to_state(1, 0, 1)
        row = model.transition_matrices["F"][north]
        assert_allclose(row[[north, west, east]], [.75, .125, .125])
        self.assertEqual(np.count_nonzero(row), 3)

    def test_known_sensor_likelihoods(self):
        model = GridWorldHMM()
        self.assertAlmostEqual(model.observation_prob(0, (True, 0)), .85 * .7)
        self.assertAlmostEqual(model.observation_prob(0, (False, None)), .15)
        self.assertAlmostEqual(model.observation_prob(0, (None, 1)), .2)
        self.assertAlmostEqual(model.observation_prob(0, (None, None)), 1)
        self.assertAlmostEqual(GridWorldHMM(beacon_positions=[]).observation_prob(
            0, (True, None)), .1)

    def test_rejects_bad_model(self):
        for params in [
            {"width": 0}, {"height": 2.5}, {"beacon_positions": [(4, 1)]},
            {"p_forward": .9}, {"p_turn_success": np.nan},
            {"beacon_probs": [1, -.1, .2]}, {"wall_sensor_table": np.ones((4, 3))},
        ]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                GridWorldHMM(**params)

    def test_validates_inputs_even_in_optimized_python(self):
        model = GridWorldHMM()
        for prior in [[1], [0] * 80, [-1] * 80, [np.inf] * 80]:
            with self.assertRaises(ValueError):
                model.viterbi([], [], prior)
        for actions, observations in [
            ("F", []), ("X", [(True, 0)]), ("S", [(1, 0)]), ("R", [(True, -1)]),
        ]:
            with self.assertRaises(ValueError):
                model.forward_filter(actions, observations)
        with self.assertRaises(ValueError):
            model.simulate_trajectory(2, actions="S")

    def test_sparse_storage(self):
        model = GridWorldHMM(32, 24)
        self.assertLessEqual(sum(len(e.source) for e in model.edges.values()), 9 * model.n_states)
        self.assertEqual(len(model.forward_filter("F", [(None, 1)])), 2)


class InferenceTests(unittest.TestCase):
    def test_all_paths(self):
        model = GridWorldHMM(2, 1)
        prior = np.arange(1, 9, dtype=float)
        prior /= prior.sum()
        actions = "FRF"
        readings = [(False, 1), (None, 0), (True, None)]
        transitions = model.transition_matrices
        filtered = model.forward_filter(actions, readings, prior)
        for end in range(1, len(actions) + 1):
            marginals = np.zeros((end + 1, model.n_states))
            best_weight = 0
            for path in product(range(model.n_states), repeat=end + 1):
                weight = prior[path[0]]
                for i, action in enumerate(actions[:end]):
                    weight *= transitions[action][path[i], path[i + 1]]
                    weight *= model.observation_prob(path[i + 1], readings[i])
                marginals[np.arange(end + 1), path] += weight
                if weight > best_weight:
                    best_weight = weight
            marginals /= marginals.sum(axis=1, keepdims=True)
            assert_allclose(filtered[end], marginals[-1], atol=1e-14)
            smoothed = model.smooth(actions[:end], readings[:end], prior)
            assert_allclose(smoothed, marginals, atol=1e-14)
            path, score = model.viterbi(actions[:end], readings[:end], prior)
            self.assertAlmostEqual(score, math.log(best_weight))
            for i, action in enumerate(actions[:end]):
                self.assertGreater(transitions[action][path[i], path[i + 1]], 0)

    def test_no_teleport_when_staying(self):
        model = GridWorldHMM(2, 2)
        path, score = model.viterbi("S" * 40, [(False, 1)] * 40, [1] + [0] * 15)
        self.assertEqual(path, [0] * 41)
        self.assertAlmostEqual(score, 40 * math.log(.15 * .2))

    def test_impossible_readings(self):
        model = GridWorldHMM(beacon_probs=(0, 0, 0))
        for infer in [model.viterbi, model.forward_filter, model.smooth]:
            with self.assertRaisesRegex(ImpossibleObservation, "step 2"):
                infer("FS", [(False, 1), (True, 0)])

    def test_empty_trace(self):
        model = GridWorldHMM(1, 1)
        assert_allclose(model.smooth([], []), [[.25] * 4])
        self.assertEqual(model.viterbi([], [])[0], [0])
        self.assertEqual(model.simulate_trajectory(0, 2), ([2], [], []))

    def test_extreme_likelihoods(self):
        model = GridWorldHMM(1, 1, beacon_probs=(1e-280, 0, 0))
        actions = "S" * 1000
        readings = [(True, 0)] * 1000
        assert_allclose(model.smooth(actions, readings), .25)
        _, score = model.viterbi(actions, readings)
        self.assertTrue(math.isfinite(score))


class ExperimentTests(unittest.TestCase):
    def test_seed_and_mask(self):
        a = Run.simulate(7, 10)
        b = Run.simulate(7, 10)
        self.assertEqual(a.states, b.states)
        self.assertEqual(a.observations, b.observations)
        self.assertEqual(mask(a.observations, "none"), [(None, None)] * 10)
        self.assertEqual(mask([(False, 0)], "wall"), [(None, 0)])
        self.assertEqual(mask([(False, 0)], "beacon"), [(False, None)])

    def test_exclude_start_and_ignore_heading(self):
        run = Run(GridWorldHMM(2, 2), [2, 4, 7], ["F", "F"], [(True, 0)] * 2)
        assert_allclose(run.errors(np.array([1, 0, 0])), [0, 2])

    def test_single_cell_benchmark(self):
        results = benchmark(0, 2, 5, 1, 1)
        self.assertEqual(len(results), 6)
        for result in results:
            self.assertEqual(result["accuracy"], 1)
            self.assertEqual(result["accuracy_se"], 0)
            self.assertEqual(result["mean_distance"], 0)
