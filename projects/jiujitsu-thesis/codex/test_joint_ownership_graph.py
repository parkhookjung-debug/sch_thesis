import copy
from itertools import product
import unittest

import numpy as np

import joint_ownership_graph as graph


def leg(x=0., ident=0, anchor=True, cost=None):
    return dict(xy=[[x, 0.], [x, 10.], [x, 20.]], peak_ids=[ident, ident+1, ident+2],
                direct_anchor=anchor, unary=(-1. if anchor else .35) if cost is None else cost)


def frame(options, time=0.):
    return dict(options=options, pts_s=time, scales=[100., 100.], conflict_radius=1.)


class GraphTests(unittest.TestCase):
    def test_single_unique_direct(self):
        r = graph.decode([frame([[leg()], [], [], []])])
        self.assertEqual(r['decisions'][0][0]['reason'], 'direct_body_link')
        self.assertFalse(r['decisions'][0][0]['measurement_eligible'])

    def test_shared_peak_exclusion(self):
        a, b = leg(), leg(30, ident=2)
        self.assertFalse(graph.exclusive(a, b, 1.))
        states, _ = graph.frame_states([[a], [], [b], []], 1.)
        self.assertNotIn([1, 0, 1, 0], states.tolist())

    def test_cross_label_duplicate_exclusion(self):
        self.assertFalse(graph.exclusive(leg(), leg(.5, 50), 1.))
        self.assertTrue(graph.exclusive(leg(), leg(5., 50), 1.))

    def test_equal_owner_tie_withheld(self):
        r = graph.decode([frame([[leg()], [], [leg()], []])])
        self.assertTrue(all(d['xy'] is None for d in r['decisions'][0]))

    def test_empty_does_not_fill(self):
        frames = [frame([[leg()], [], [], []]), frame([[], [], [], []], .1),
                  frame([[leg()], [], [], []], .2)]
        r = graph.decode(frames)
        self.assertIsNone(r['decisions'][1][0]['xy'])

    def test_future_resolves_current_tie(self):
        frames = [frame([[leg(0., 0), leg(50., 10)], [], [], []]),
                  frame([[leg(0., 0)], [], [], []], .1)]
        a, b = graph.decode(frames, False), graph.decode(frames, True)
        self.assertIsNone(a['decisions'][0][0]['xy'])
        self.assertEqual(b['decisions'][0][0]['xy'], leg()['xy'])

    def test_two_sided_bridge_observed_only(self):
        frames = [frame([[leg()], [], [], []]), frame([[leg(1., anchor=False)], [], [], []], .1),
                  frame([[leg(2.)], [], [], []], .2)]
        r = graph.decode(frames)
        self.assertEqual(r['decisions'][1][0]['reason'], 'two_sided_observed_bridge')
        self.assertEqual(r['decisions'][1][0]['xy'], frames[1]['options'][0][0]['xy'])

    def test_unanchored_alone_not_owner(self):
        r = graph.decode([frame([[leg(anchor=False)], [], [], []])])
        self.assertIsNone(r['decisions'][0][0]['xy'])

    def test_one_sided_bridge_withheld(self):
        frames = [frame([[leg()], [], [], []]), frame([[leg(anchor=False)], [], [], []], .1)]
        r = graph.decode(frames)
        self.assertIsNone(r['decisions'][1][0]['xy'])

    def test_long_bridge_not_approved(self):
        frames = [frame([[leg(anchor=i in (0, 4), cost=-1.)], [], [], []], .1*i) for i in range(5)]
        r = graph.decode(frames)
        self.assertTrue(all(r['decisions'][i][0]['xy'] is None for i in (1, 2, 3)))

    def test_jump_forbidden(self):
        self.assertTrue(np.isinf(graph.step_cost(leg(), leg(100.), 100., .1)))

    def test_long_time_link_forbidden(self):
        self.assertTrue(np.isinf(graph.step_cost(leg(), leg(), 100., .2)))

    def test_time_and_scale_validate(self):
        for scale, time in ((0, .1), (100, 0), (100, float('nan'))):
            with self.assertRaises(ValueError):
                graph.step_cost(None, None, scale, time)

    def test_input_not_mutated(self):
        f = [frame([[leg()], [], [], []])]
        before = copy.deepcopy(f)
        graph.decode(f)
        self.assertEqual(f, before)

    def test_predicted_upper_not_observed(self):
        state = dict(decision='lost', seed_only=False, observed_upper={}, anchor_memory={'1': [3., 4.]})
        self.assertIsNone(graph.observed_neck(state))
        state.update(decision='unverified_candidate', observed_upper={'1': [3., 4.], '2': [4., 4.]})
        self.assertEqual(graph.observed_neck(state), [3., 4.])

    def test_exact_dp_vs_exhaustive(self):
        frames = [frame([[leg(0.), leg(30., 10)], [], [], []]),
                  frame([[leg(5.), leg(35., 10)], [], [], []], .1),
                  frame([[leg(10.)], [], [], []], .2)]
        tables = [graph.frame_states(f['options'], f['conflict_radius']) for f in frames]
        links = [graph.transitions(frames[t-1]['options'], frames[t]['options'], tables[t-1][0], tables[t][0],
                                   [100., 100.], .1) for t in (1, 2)]
        costs = []
        for path in product(*(range(len(s)) for s, u in tables)):
            cost = sum(tables[t][1][j] for t, j in enumerate(path))
            cost += sum(links[t-1][path[t-1], path[t]] for t in (1, 2))
            costs.append(cost)
        self.assertAlmostEqual(graph.decode(frames)['total_cost'], min(costs))

    def test_no_available_candidates(self):
        r = graph.decode([frame([[], [], [], []])])
        self.assertEqual(r['selected'], [[0, 0, 0, 0]])
        self.assertEqual(r['total_cost'], 0.)

    def test_no_probability_or_verified_output(self):
        r = graph.decode([frame([[leg()], [], [], []])])
        for d in r['decisions'][0]:
            self.assertFalse(d['identity_verified'])
            self.assertFalse(d['measurement_eligible'])


if __name__ == '__main__':
    unittest.main()
