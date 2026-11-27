import unittest
from heel_youtube_bulk_v73 import merge, metadata_choices, topic_eligible, clean, QUERIES, CC_QUERIES


def row(i,category='heel_match',channel=None,cc=False,known=False):
    return dict(id=f'{i:011d}',title='BJJ heel hook match',duration=300,channel_id=channel or str(i),
                query_strata=[category],cc_filter_hit=cc,previously_discovered=known)


class BulkTests(unittest.TestCase):
    def test_exact_video_id_deduplication(self):
        rows={}; merge(rows,dict(id='12345678901',title='BJJ'), 'heel_match','q1',False,set(),set())
        merge(rows,dict(id='12345678901',title='BJJ'),'sparring','q2',True,set(),set())
        self.assertEqual(len(rows),1); self.assertEqual(rows['12345678901']['query_strata'],['heel_match','sparring'])
        self.assertTrue(rows['12345678901']['cc_filter_hit'])

    def test_search_hits_not_human_truth(self):
        rows={}; merge(rows,dict(id='12345678901'),'heel_match','q',True,set(),set())
        self.assertFalse(rows['12345678901']['scene_verified'])
        self.assertFalse(rows['12345678901']['human_truth'])
        self.assertEqual(rows['12345678901']['split'],'unassigned')

    def test_bad_video_id_rejected(self):
        rows={}; merge(rows,dict(id='../notid'),'heel_match','q',False,set(),set()); self.assertFalse(rows)

    def test_prior_and_local_flags(self):
        rows={}; merge(rows,dict(id='12345678901'),'heel_match','q',False,{'12345678901'},{'12345678901'})
        self.assertTrue(rows['12345678901']['previously_discovered']); self.assertTrue(rows['12345678901']['prior_local_file'])

    def test_duration_pending_not_auto_eligible(self):
        r=row(1); r['duration']=None; self.assertFalse(topic_eligible(r))

    def test_long_source_is_link_only(self):
        r=row(1); r['duration']=1800; self.assertFalse(topic_eligible(r))

    def test_gameplay_not_selected(self):
        r=row(1); r['title']='BJJ leg lock gameplay'; self.assertFalse(topic_eligible(r))

    def test_compilation_not_selected(self):
        r=row(1); r['title']='BJJ heel hook compilation'; self.assertFalse(topic_eligible(r))

    def test_old_candidates_not_metadata_budget(self):
        self.assertEqual(metadata_choices([row(1,known=True)]),[])

    def test_metadata_dedup_and_cap(self):
        rows=[row(i,cc=(i<50)) for i in range(200)]
        selection=metadata_choices(rows)
        self.assertEqual(len(selection),64); self.assertEqual(len(set(selection)),64)

    def test_publisher_cap(self):
        self.assertEqual(len(metadata_choices([row(i,channel='same') for i in range(10)])),3)

    def test_category_round_robin(self):
        rows=[row(i,category=('heel_match' if i%2 else 'sparring')) for i in range(10)]
        selection=metadata_choices(rows); chosen=[next(r for r in rows if r['id']==i) for i in selection[:2]]
        self.assertEqual({r['query_strata'][0] for r in chosen},{'heel_match','sparring'})

    def test_markdown_titles_sanitized(self):
        self.assertEqual(clean('[hi]|<text>\n'),'(hi)/(text) ')

    def test_unknown_title_safe(self):
        self.assertEqual(clean(None),'')

    def test_search_scope(self):
        self.assertEqual(len(QUERIES),48); self.assertEqual(len(CC_QUERIES),8)
        self.assertEqual(len({q for _,q in QUERIES}),48)

    def test_known_irrelevant_cc_result_rejected(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='KUDO Clinch Body lock';self.assertFalse(relevance(r)[0])

    def test_leg_technique_kept_as_candidate_only(self):
        from heel_youtube_relevance_v73 import relevance
        keep,reason=relevance(row(1));self.assertTrue(keep);self.assertIn('not verified',reason)

    def test_portuguese_accents(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='Jiu jitsu chave de pé';self.assertTrue(relevance(r)[0])

    def test_news_without_domain_rejected(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='Local daily news';self.assertFalse(relevance(r)[0])

    def test_bjj_match_context(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='Player A vs Player B';r['channel']='BJJ Grappling';self.assertTrue(relevance(r)[0])

    def test_sample_times(self):
        from heel_youtube_health_v73 import sample_times
        self.assertEqual(sample_times(100),[20.,50.,80.])

    def test_bad_media_duration(self):
        from heel_youtube_health_v73 import sample_times
        for value in (-1,0,float('nan'),float('inf')):
            with self.assertRaises(ValueError):sample_times(value)

    def test_samples_inside_media(self):
        from heel_youtube_health_v73 import sample_times
        self.assertTrue(all(0<t<1 for t in sample_times(1)))

    def test_korean_title_normalization(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='주짓수 힐훅 탈출';self.assertTrue(relevance(r)[0])

    def test_climbing_heel_hook_rejected(self):
        from heel_youtube_relevance_v73 import relevance
        r=row(1);r['title']='Rock climbing heel hook';self.assertFalse(relevance(r)[0])


if __name__=='__main__': unittest.main()
