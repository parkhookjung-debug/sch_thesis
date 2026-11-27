import copy
import unittest
from lower_candidate_review_revision_v24 import differences


def snapshot(revision='old'):
    return dict(revision=revision,packet=dict(packet_id='packet',frames=[dict(key='f')]),
        review=dict(submitted=True,annotation_source='human_model_assisted',descriptors={},
            frames=dict(f=dict(scope='two_athletes',labels=dict(p=dict(kind='knee',owner='A',xy=[1.,2.])),extra=[]))))


class RevisionTests(unittest.TestCase):
    def test_exclusion_diff_not_negative(self):
        a=snapshot();b=snapshot('new');b['review']['frames']['f']['labels']['p'].update(kind='uncertain',owner=None)
        d=differences(a,b);self.assertEqual(len(d['changes']),1);self.assertEqual(d['changes'][0]['after']['kind'],'uncertain')
        self.assertFalse(d['automatic_relabeling']);self.assertIsNone(d['model_improvement'])

    def test_unchanged_no_diff(self):
        self.assertEqual(differences(snapshot(),snapshot('new'))['changes'],[])

    def test_packet_mismatch_rejected(self):
        b=snapshot('new');b['packet']['packet_id']='other'
        with self.assertRaises(ValueError):differences(snapshot(),b)

    def test_draft_revision_rejected(self):
        b=snapshot('new');b['review']['submitted']=False
        with self.assertRaises(ValueError):differences(snapshot(),b)

    def test_qa_rejected(self):
        b=snapshot('new');b['review']['annotation_source']='qa'
        with self.assertRaises(ValueError):differences(snapshot(),b)

    def test_inputs_unchanged(self):
        a=snapshot();b=snapshot('new');b['review']['frames']['f']['labels']['p']['xy']=[2.,3.]
        old=copy.deepcopy((a,b));differences(a,b);self.assertEqual((a,b),old)

    def test_manual_point_add_recorded(self):
        b=snapshot('new');b['review']['frames']['f']['extra']=[dict(id='manual_1',kind='ankle',owner='B',xy=[4.,5.])]
        d=differences(snapshot(),b);self.assertIsNone(d['changes'][0]['before']);self.assertEqual(d['changes'][0]['after']['kind'],'ankle')

    def test_scope_change_recorded(self):
        b=snapshot('new');b['review']['frames']['f']['scope']='uncertain'
        self.assertEqual(differences(snapshot(),b)['metadata_changes'][0]['field'],'scope')


if __name__=='__main__':unittest.main()
