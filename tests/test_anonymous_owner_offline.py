"""Offline tests for anonymous-speaker ownership and duplicate handling.

Run from project root after installing backend dependencies:
    python -m unittest discover -s tests -p test_anonymous_owner_offline.py -v
No Groq requests are made.
"""
import json
import unittest
from pathlib import Path
from backend.action_extractor import (
    build_hybrid_actions, reconcile_action_lifecycle, check_final_actions,
    _commitment_speaker_for_action,
)


def make_action(task, owner, deadline, ids):
    return {'task': task, 'owner': owner, 'deadline': deadline,
            'evidence_segment_ids': ids, 'evidence': ' '.join(ids)}


class AnonymousOwnerTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            {'speaker': 'SPEAKER_02', 'text': 'Hello everyone. Today, we discuss our website.'},
            {'speaker': 'SPEAKER_02', 'text': 'Our deadline is November 20.'},
            {'speaker': 'SPEAKER_00', 'text': 'I finished the homepage. I will complete the login page by November 7th.'},
            {'speaker': 'SPEAKER_01', 'text': "I'm working on the database. I'll finish the user authentication system within five days."},
            {'speaker': 'SPEAKER_02', 'text': 'Sarah, could you also test the website on mobile devices by November 10th?'},
            {'speaker': 'SPEAKER_00', 'text': "Yes, I'll handle the mobile testing by November 10th."},
            {'speaker': 'SPEAKER_01', 'text': 'We have a problem with the API connection. I will investigate it tomorrow.'},
            {'speaker': 'SPEAKER_02', 'text': 'Ahmad, can you also prepare the API documentation?'},
            {'speaker': 'SPEAKER_01', 'text': "Sorry, I can't do that because I'm busy with authentication."},
            {'speaker': 'SPEAKER_02', 'text': 'Okay, Sarah, could you prepare the API documentation instead?'},
            {'speaker': 'SPEAKER_00', 'text': "Yes, I can do that. I'll finish it within one week."},
            {'speaker': 'SPEAKER_01', 'text': 'Maybe we should add a chatbot in the future.'},
            {'speaker': 'SPEAKER_02', 'text': 'Not approved yet.'},
            {'speaker': 'SPEAKER_00', 'text': 'Navigation was completed yesterday.'},
            {'speaker': 'SPEAKER_02', 'text': "Excellent. I'll prepare the final presentation by November 18th."},
            {'speaker': 'SPEAKER_02', 'text': 'Thank you.'},
        ]
        self.timeline = {'SEG_004': 'Sarah', 'SEG_007': 'Ahmad', 'SEG_009': 'Sarah'}

    def test_first_person_overrides_nearby_addressee(self):
        r = {'results': [{'is_action': True, 'task': 'investigate the API connection',
                          'owner': None, 'deadline': 'tomorrow',
                          'candidate_segment_ids': ['SEG_006'], 'evidence_segment_ids': ['SEG_006']}]}
        actual = build_hybrid_actions(self.segments, r, self.timeline, 'English')['action_items'][0]
        self.assertEqual(actual['owner'], 'SPEAKER_01')
        self.assertNotIn('review_required', actual)

    def test_explicit_commitments_have_speaker_ids(self):
        for sid, task, expected in [
            ('SEG_002', 'complete the login page', 'SPEAKER_00'),
            ('SEG_003', 'finish user authentication system', 'SPEAKER_01'),
            ('SEG_006', 'investigate the API connection', 'SPEAKER_01'),
            ('SEG_014', 'prepare the final presentation', 'SPEAKER_02'),
        ]:
            self.assertEqual(_commitment_speaker_for_action(self.segments, [sid], [sid], task), expected)

    def test_acceptance_uses_actual_speaker_not_addressee(self):
        owner = _commitment_speaker_for_action(
            self.segments, ['SEG_009'], ['SEG_009', 'SEG_010'], 'prepare the API documentation')
        self.assertEqual(owner, 'SPEAKER_00')

    def test_refusal_does_not_count_as_commitment(self):
        self.assertIsNone(_commitment_speaker_for_action(
            self.segments, ['SEG_008'], ['SEG_008'], 'prepare the API documentation'))

    def test_duplicate_with_missing_deadline_merges(self):
        a = make_action('prepare the API documentation', 'SPEAKER_00', 'within one week', ['SEG_009','SEG_010'])
        b = make_action('prepare the API documentation', 'SPEAKER_00', None, ['SEG_009','SEG_010'])
        out = reconcile_action_lifecycle([a,b], self.segments)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['deadline'], 'within one week')

    def test_distinct_tasks_same_evidence_not_merged(self):
        a = make_action('test mobile website on Android', 'SPEAKER_00', None, ['SEG_009','SEG_010'])
        b = make_action('test mobile website on iOS', 'SPEAKER_00', 'within one week', ['SEG_009','SEG_010'])
        self.assertEqual(len(reconcile_action_lifecycle([a,b], self.segments)), 2)

    def test_kazakh_and_russian_keep_anonymous_speaker_id(self):
        from backend.action_extractor import normalize_action_owners
        for language in ('Kazakh', 'Russian'):
            actions = [make_action('prepare report', 'SPEAKER_01', None, ['SEG_006'])]
            actual = normalize_action_owners(actions, {'SEG_004': 'Sarah'}, meeting_language=language)
            self.assertEqual(actual[0]['owner'], 'SPEAKER_01')

    def test_named_speaker_keeps_confirmed_name(self):
        segments = [dict(s) for s in self.segments]
        segments[6] = dict(segments[6], speaker='Ahmad')
        owner = _commitment_speaker_for_action(
            segments, ['SEG_006'], ['SEG_006'], 'investigate the API connection')
        self.assertEqual(owner, 'Ahmad')

    def test_anonymous_id_is_warning_not_invented_name(self):
        result = check_final_actions([make_action('investigate API connection', 'SPEAKER_01', 'tomorrow', ['SEG_006'])])
        self.assertTrue(result['valid'])
        self.assertTrue(result['identity_confirmation_required'])
        self.assertEqual(result['warnings'][0]['type'], 'real_name_not_confirmed')

    def test_complete_pipeline_with_saved_error_pattern(self):
        from unittest.mock import patch
        from backend import action_extractor as module
        specs = [
            ('complete the login page', None, 'by November 7th', ['SEG_002'], 'SEG_002'),
            ('finish the user authentication system', None, 'within five days', ['SEG_003'], 'SEG_003'),
            ('test the website on mobile devices', 'Sarah', 'by November 10th', ['SEG_004','SEG_005'], 'SEG_004'),
            ('investigate the API connection', 'Sarah', 'tomorrow', ['SEG_006'], 'SEG_006'),
            ('prepare the API documentation', 'Sarah', 'within one week', ['SEG_007','SEG_009','SEG_010'], 'SEG_007'),
            ('prepare the API documentation', 'Sarah', None, ['SEG_009','SEG_010'], 'SEG_009'),
            ('prepare the final presentation', None, 'by November 18th', ['SEG_014'], 'SEG_014'),
        ]
        resolved = {'results': [
            {'is_action': True, 'task': task, 'owner': owner, 'deadline': deadline,
             'candidate_segment_ids': [anchor], 'evidence_segment_ids': ids}
            for task, owner, deadline, ids, anchor in specs
        ]}
        candidates = {'candidates': [{'segment_ids': [anchor]} for *_, anchor in specs]}
        with patch.object(module, 'find_action_candidates', return_value=candidates), \
             patch.object(module, 'resolve_candidates_batched', return_value=resolved), \
             patch.object(module, 'detect_addressee_context', return_value=self.timeline):
            result = module.extract_meeting_actions(self.segments, 'English')
        self.assertEqual(len(result['action_items']), 6)
        self.assertEqual([a['owner'] for a in result['action_items']], [
            'SPEAKER_00','SPEAKER_01','SPEAKER_00','SPEAKER_01','SPEAKER_00','SPEAKER_02'])
        self.assertTrue(result['validation']['valid'])
        self.assertTrue(result['validation']['identity_confirmation_required'])

    def test_original_six_tasks_with_duplicate_removed(self):
        # Simulates the saved live-audio API response, with no model calls.
        specs = [
            ('complete the login page', None, 'by November 7th', ['SEG_002']),
            ('Finish the user authentication system within five days.', None, 'within five days', ['SEG_003']),
            ('test the website on mobile devices', 'Sarah', 'by November 10th', ['SEG_004','SEG_005']),
            ('investigate the API connection', 'Sarah', 'tomorrow', ['SEG_006']),
            ('prepare the API documentation', 'Sarah', 'within one week', ['SEG_007','SEG_009','SEG_010']),
            ('prepare the API documentation', 'Sarah', None, ['SEG_009','SEG_010']),
            ('prepare the final presentation', None, 'by November 18th', ['SEG_014']),
        ]
        results = []
        for task, owner, deadline, evidence in specs:
            results.append({'is_action': True, 'task': task, 'owner': owner,
                            'deadline': deadline, 'candidate_segment_ids': [evidence[0]],
                            'evidence_segment_ids': evidence})
        built = build_hybrid_actions(self.segments, {'results': results}, self.timeline, 'English')['action_items']
        cleaned = reconcile_action_lifecycle(built, self.segments)
        self.assertEqual(len(cleaned), 6)
        self.assertEqual([a['owner'] for a in cleaned], [
            'SPEAKER_00','SPEAKER_01','SPEAKER_00','SPEAKER_01','SPEAKER_00','SPEAKER_02'
        ])
        self.assertEqual(cleaned[4]['deadline'], 'within one week')


if __name__ == '__main__':
    unittest.main()
