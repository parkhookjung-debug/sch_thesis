import copy
import unittest

import numpy as np

from upper_hypothesis_groups import observation, compatibility, complete_groups, group_candidates


def person(dx=0, lower_dx=0):
    xy = [[-1., -1.] for _ in range(17)]
    scores = [0.] * 17
    for j, p in {0:(50,20),5:(30,50),6:(70,50),11:(35,90),12:(65,90),13:(30,120),14:(70,120),15:(30,150),16:(70,150)}.items():
        xy[j] = [p[0]+dx+(lower_dx if j >=11 else 0), p[1]]
        scores[j] = .9
    return dict(xy=xy, scores=scores)


class GroupTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(group_candidates([], 400, 400)['groups'], [])

    def test_single_unverified(self):
        r = group_candidates([person()], 400, 400)
        self.assertEqual(r['group_count'],1)
        self.assertIsNone(r['selected_athlete_pair'])
        self.assertFalse(r['groups'][0]['identity_verified'])

    def test_duplicate_merged(self):
        r = group_candidates([person(),person(2)],400,400)
        self.assertEqual(r['groups'][0]['source_indices'],[0,1])

    def test_different_heads_not_merged(self):
        other = person()
        other['xy'][0][0] += 25
        self.assertEqual(group_candidates([person(),other],400,400)['group_count'],2)

    def test_missing_shoulders_retained(self):
        other = person()
        other['scores'][5] = .1
        r = group_candidates([person(),other],400,400)
        self.assertEqual(r['group_count'],2)
        self.assertFalse(r['groups'][1]['upper_group_eligible'])

    def test_missing_head_can_match_shoulders(self):
        other = person(1)
        other['scores'][0] = .1
        self.assertEqual(group_candidates([person(),other],400,400)['group_count'],1)

    def test_distinct_bodies_preserved(self):
        self.assertEqual(group_candidates([person(),person(80)],400,400)['group_count'],2)

    def test_complete_link_rejects_chain_bridge(self):
        groups = complete_groups([[0,.2,1e6],[.2,0,.2],[1e6,.2,0]])
        self.assertEqual(len(groups),2)
        self.assertFalse(any(0 in g and 2 in g for g in groups))

    def test_conflicting_lower_retained_not_averaged(self):
        people = [person(),person(lower_dx=30)]
        original = copy.deepcopy(people)
        r = group_candidates(people,400,400)
        g = r['groups'][0]
        self.assertEqual(g['lower'][0]['status'],'conflicting_hypotheses')
        self.assertEqual(len(g['lower'][0]['hypotheses']),2)
        self.assertEqual(g['representative_xy'],people[0]['xy'])
        self.assertEqual(people,original)
        self.assertFalse(g['lower'][0]['measurement_eligible'])

    def test_lower_control_ablation(self):
        people = [person(),person(lower_dx=30)]
        self.assertEqual(group_candidates(people,400,400,True)['group_count'],2)
        self.assertEqual(group_candidates(people,400,400,False)['group_count'],1)

    def test_missing_lower_control_abstains(self):
        a,b=person(),person()
        b['scores'][11:]=[0.]*6
        self.assertEqual(group_candidates([a,b],400,400,True)['group_count'],2)

    def test_similar_lower_does_not_merge_distinct_upper(self):
        b=person(50,lower_dx=-50)
        self.assertEqual(group_candidates([person(),b],400,400)['group_count'],2)

    def test_nonfinite_rejected(self):
        a=person()
        a['xy'][0][0]=float('nan')
        with self.assertRaises(ValueError):
            observation(a,400,400)

    def test_outside_shoulders_not_anchor(self):
        a=person()
        a['xy'][5]=[-1.,50.]
        self.assertFalse(observation(a,400,400)['eligible'])

    def test_partition_and_deterministic(self):
        people=[person(),person(2),person(80),person(81)]
        r=group_candidates(people,400,400)
        self.assertEqual(r,group_candidates(people,400,400))
        self.assertEqual(sorted(i for g in r['groups'] for i in g['source_indices']),list(range(4)))

    def test_asymmetric_matrix_rejected(self):
        with self.assertRaises(ValueError):
            complete_groups([[0,.2],[.3,0]])


if __name__ == '__main__':
    unittest.main()
