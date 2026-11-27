import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from vicos_expansion import family, screen_pair, weak_rows, verify, select


def example():
    xy = [[50,10],[45,8],[55,8],[40,10],[60,10],[30,30],[70,30],
          [20,60],[80,60],[10,90],[90,90],[35,80],[65,80],
          [35,130],[65,130],[35,180],[65,180]]
    return dict(image='0001234',position='open_guard1',frame=1234,
                pose1=[[x,y,.95] for x,y in xy],pose2=[[x+220,y,.96] for x,y in xy])


class ExpansionTests(unittest.TestCase):
    def test_families(self):
        self.assertEqual(family('closed_guard2'),'closed_guard')
        self.assertIsNone(family('standing'))

    def test_clean_chains(self):
        result=screen_pair(example())
        self.assertTrue(result['eligible'])
        self.assertEqual(result['lower_counts'],[6,6])
        self.assertFalse(result['identity_verified'])

    def test_near_opponent_holds_whole_leg(self):
        row=example()
        row['pose2'][9]=copy.deepcopy(row['pose1'][15])
        result=screen_pair(row)
        self.assertTrue(all(j not in result['keep'][0] for j in (11,13,15)))

    def test_low_score_holds_chain(self):
        row=example()
        row['pose1'][13][2]=.3
        self.assertTrue(all(j not in screen_pair(row)['keep'][0] for j in (11,13,15)))

    def test_collapsed_leg(self):
        row=example()
        row['pose1'][13]=row['pose1'][15].copy()
        self.assertNotIn(15,screen_pair(row)['keep'][0])

    def test_finite_scores_not_probabilities(self):
        row=example()
        row['pose1'][0][2]=1.2
        self.assertIn(0,screen_pair(row)['keep'][0])
        row['pose1'][0][2]=float('nan')
        with self.assertRaises(ValueError):
            screen_pair(row)

    def test_unknown_visibility_source_preserved(self):
        source=example()
        original=copy.deepcopy(source)
        rows=weak_rows(source,400,240,'images/a.jpg','abc')
        self.assertEqual(source,original)
        self.assertTrue(all(p['visibility'] is None for r in rows for p in r['keypoints']))
        self.assertTrue(all(not r['identity_verified'] and not r['training_eligible'] for r in rows))

    def test_outside_image(self):
        result=screen_pair(example(),(400,150))
        self.assertFalse(result['eligible'])

    def test_incomplete_completion_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                verify(Path(directory),dict(files={},status='complete',selected=2,completed=['a']))

    def test_selection_strata_time_diversity_and_exclusion(self):
        rows=[]
        for prefix in ('00','01'):
            for i in range(40):
                row=example()
                row['image']=prefix+f'{i*100:05d}'
                rows.append(row)
        chosen,counts=select(rows,['0003900'])
        self.assertEqual(len(chosen),4)
        self.assertNotIn('0003900',[r['image'] for r in chosen])
        self.assertEqual(len({r['image'] for r in chosen}),4)
        self.assertGreater(counts['eligible'],20)

    def test_invalid_image_id_rejected(self):
        row=example()
        row['image']='../escape'
        with self.assertRaises(ValueError):
            select([row],[])


if __name__=='__main__':
    unittest.main()
