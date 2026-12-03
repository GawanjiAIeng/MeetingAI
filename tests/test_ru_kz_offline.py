"""Run: python test_ru_kz_offline.py (no Groq network calls)."""
import sys, types, unittest
from pathlib import Path
from unittest.mock import patch

try:
    import groq
except ImportError:
    stub = types.ModuleType('groq')
    class Groq:
        def __init__(self, *args, **kwargs): pass
    stub.Groq = Groq
    sys.modules['groq'] = stub

sys.path.insert(0, str(Path(__file__).parent))
from backend import action_extractor as a
from backend import diarization as d

class RuKzFixTests(unittest.TestCase):
    def test_russian_tomorrow(self):
        self.assertEqual(a.find_ru_kz_deadline('Я проверю подключение завтра.', 'Russian'), 'завтра')
    def test_russian_three_days(self):
        self.assertEqual(a.find_ru_kz_deadline('Я проверю проекторы в течение трех дней.', 'Russian'), 'в течение трех дней')
    def test_russian_one_week(self):
        self.assertEqual(a.find_ru_kz_deadline('Я свяжусь в течение одной недели.', 'Russian'), 'в течение одной недели')
    def test_russian_old_dates(self):
        self.assertEqual(a.deadline_for_action([{'text':'Программу закончу до 12 ноября.'}], ['SEG_000'], ['SEG_000'], None, 'Russian'), 'до 12 ноября')
    def test_kazakh_ordinal_date(self):
        self.assertEqual(a.find_ru_kz_deadline('Тіркеу формаларын 15-ші қарашаға дейін дайындаймын.', 'Kazakh'), '15-ші қарашаға дейін')
    def test_kazakh_asr_no_space(self):
        self.assertEqual(a.find_ru_kz_deadline('20-ші қарашаға дейіндайын дайымын', 'Kazakh'), '20-ші қарашаға дейін')
    def test_kazakh_asr_tomorrow(self):
        self.assertEqual(a.find_ru_kz_deadline('Мен қосылымды ертін тексерем.', 'Kazakh'), 'ертең')
    def test_kazakh_asr_week(self):
        self.assertEqual(a.find_ru_kz_deadline('Мен демеушілермен бір апта үшінде қабарласамын.', 'Kazakh'), 'бір апта ішінде')
    def test_no_deadline_cross_task(self):
        seg=[{'text':'Я подготовлю проект завтра.'},{'text':'Я подготовлю другую задачу в течение трех дней.'}]
        self.assertEqual(a.deadline_for_action(seg,['SEG_001'],['SEG_000'],None,'Russian'),'в течение трех дней')
    def test_russian_program_owner(self):
        seg=[{'speaker':'SPEAKER_02','text':'Я уже подготовила список. Программу конференции я закончу до 12 ноября.'}]
        self.assertEqual(a._commitment_speaker_for_action(seg,['SEG_000'],['SEG_000'],'закончить программу конференции'),'SPEAKER_02')
    def test_russian_sponsor_owner(self):
        seg=[{'speaker':'SPEAKER_01','text':'Да, я могу это сделать. Я свяжусь со спонсорами в течение одной недели.'}]
        self.assertEqual(a._commitment_speaker_for_action(seg,['SEG_000'],['SEG_000'],'связаться со спонсорами'),'SPEAKER_01')
    def test_kazakh_internet_owner(self):
        seg=[{'speaker':'SPEAKER_03','text':'Конференция залында интернетке қосылу мәселесі бар. Мен қосылымды ертін тексерем.'}]
        self.assertEqual(a._commitment_speaker_for_action(seg,['SEG_000'],['SEG_000'],'интернетке қосылу мәселесін тексеру'),'SPEAKER_03')
    def test_kazakh_speech_owner(self):
        seg=[{'speaker':'SPEAKER_03','text':'Өте жақсы, мен Криспе сөзімді 20-ші қарашаға дейіндайын дайымын'}]
        self.assertEqual(a._commitment_speaker_for_action(seg,['SEG_000'],['SEG_000'],'Криспе сөзімді дайындау'),'SPEAKER_03')
    def test_russian_hybrid_owner_deadline(self):
        seg=[{'speaker':'SPEAKER_02','text':'Я уже подготовила список гостей. Программу конференции я закончу до 12 ноября.'}]
        r={'results':[{'is_action':True,'task':'закончить программу конференции','owner':None,'candidate_segment_ids':['SEG_000'],'evidence_segment_ids':['SEG_000']} ]}
        out=a.build_hybrid_actions(seg,r,{'SEG_000':'Ахмад'},'Russian')['action_items'][0]
        self.assertEqual((out['owner'],out['deadline']),('SPEAKER_02','до 12 ноября'))
    def test_kazakh_hybrid_owner_deadline(self):
        seg=[{'speaker':'SPEAKER_03','text':'Мен қосылымды ертін тексерем.'}]
        r={'results':[{'is_action':True,'task':'қосылымды тексеру','owner':None,'candidate_segment_ids':['SEG_000'],'evidence_segment_ids':['SEG_000']} ]}
        out=a.build_hybrid_actions(seg,r,{'SEG_000':'Сара'},'Kazakh')['action_items'][0]
        self.assertEqual((out['owner'],out['deadline']),('SPEAKER_03','ертең'))
    def test_sponsor_duplicate(self):
        seg=[{'speaker':'SPEAKER_03','text':'Дана, демеушілермен байланыс аласың ба?'},
             {'speaker':'SPEAKER_00','text':'Иә, мен демеушілермен бір апта ішінде хабарласамын.'}]
        actions=[{'task':'демеушілермен байланыс жасау','owner':'Дана','deadline':None,'evidence_segment_ids':['SEG_000','SEG_001'],'evidence':'...'},
                 {'task':'демеушілермен байланыс алу','owner':'SPEAKER_00','deadline':'бір апта ішінде','evidence_segment_ids':['SEG_001'],'evidence':'...'}]
        out=a.reconcile_ru_kz_same_evidence_duplicates(actions,seg,'Kazakh')
        self.assertEqual(len(out),1)
        self.assertEqual(out[0]['deadline'],'бір апта ішінде')
        self.assertEqual(out[0]['owner'],'SPEAKER_00')
    def test_distinct_tasks_preserved(self):
        seg=[{'speaker':'SPEAKER_00','text':'Мен баяндаманы және тіркеу формаларын дайындаймын.'}]
        actions=[{'task':'баяндаманы дайындау','owner':'SPEAKER_00','deadline':None,'evidence_segment_ids':['SEG_000']},
                 {'task':'тіркеу формаларын дайындау','owner':'SPEAKER_00','deadline':None,'evidence_segment_ids':['SEG_000']}]
        self.assertEqual(len(a.reconcile_ru_kz_same_evidence_duplicates(actions,seg,'Kazakh')),2)
    def test_sparse_speech_window(self):
        turns=[{'speaker':'SPEAKER_00','start':0,'end':25}]
        self.assertEqual(d._speech_overlap_seconds(0,30,turns),25)
    def test_no_sparse_retry_if_silent(self):
        import numpy as np
        orig=[{'start':0,'end':30,'text':'Баршаңызға сәлем!'}]
        out,warnings=d._recover_sparse_segments(orig,np.zeros((480000,1),dtype='float32'),16000,[], 'Kazakh')
        self.assertEqual(len(out),1)
        self.assertEqual(warnings,[])
    def test_sparse_retry_recovery(self):
        import numpy as np
        from types import SimpleNamespace
        orig=[{'start':0,'end':29.98,'text':'Баршаңызға сәлем!'}]
        chunks=iter([
            [{'start':0,'end':5,'text':'Баршаңызға сәлем. Бүгін конференцияны талқылаймыз.'}],
            [{'start':1,'end':7,'text':'Мен бағдарламаны он екі қарашаға дейін дайындаймын.'}],
            [{'start':1,'end':7,'text':'Мен проекторларды үш күн ішінде тексеремін.'}],
        ])
        calls=[]
        def fake_create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(segments=next(chunks))
        mock=SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=fake_create)))
        turns=[{'speaker':'SPEAKER_00','start':0,'end':28}]
        with patch.object(d,'_get_groq_client',return_value=mock):
            out,warnings=d._recover_sparse_segments(orig,np.ones((480000,1),dtype='float32')*.02,16000,turns,'Kazakh')
        self.assertEqual(len(out),3)
        self.assertEqual(len(calls),3)
        self.assertEqual([x['start'] for x in out],[0,11,21])
        self.assertTrue(any('Recovered' in w for w in warnings))

if __name__=='__main__': unittest.main(verbosity=2)
