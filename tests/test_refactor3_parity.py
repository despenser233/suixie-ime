"""Isolated verification tests for the 3-step personalization refactor (2026-12-20)."""
import json
import shutil
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _paths
_paths.setup()

# Stub PIME base modules if needed
if 'textService' not in sys.modules:
    ts_mod = types.ModuleType('textService')
    class _FakeTS:
        def __init__(self, client):
            self.client = client
            self.showCandidates = False
        def setCompositionString(self, s): pass
        def setCompositionCursor(self, i): pass
        def setCandidateList(self, l): self._cand_list = list(l)
        def setCandidateCursor(self, i): pass
        def setShowCandidates(self, b): self.showCandidates = b
        def setCommitString(self, s): self._committed = s
        def customizeUI(self, **kw): pass
        def setSelKeys(self, s): pass
        def onCompositionTerminated(self, f): pass
    ts_mod.TextService = _FakeTS
    sys.modules['textService'] = ts_mod
if 'keycodes' not in sys.modules:
    kc = types.ModuleType('keycodes')
    for name, val in [('VK_CONTROL', 17), ('VK_MENU', 18), ('VK_CAPITAL', 20), ('VK_SHIFT', 16),
                      ('VK_TAB', 9), ('VK_BACK', 8), ('VK_ESCAPE', 27), ('VK_UP', 38),
                      ('VK_DOWN', 40), ('VK_SPACE', 32), ('VK_RETURN', 13)]:
        setattr(kc, name, val)
    sys.modules['keycodes'] = kc

from input_methods.suixie import habits, ime, personal_vocab, rerank, shadow_eval


class TestRefactor3Parity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._orig_pv_file = personal_vocab.FILE
        self._orig_h_file = habits.FILE
        self._orig_h_def = habits._DEFAULT_FILE
        self._orig_h_code = habits.CODE_FILE
        self._orig_h_def_code = habits._DEFAULT_CODE_FILE
        self._orig_h_leg = habits.LEGACY_FILE
        self._orig_h_leg_code = habits.LEGACY_CODE_FILE
        self._orig_pv_root = personal_vocab.ROOT

        personal_vocab.ROOT = self.tmp
        personal_vocab.FILE = self.tmp / 'personal_vocab.json'
        habits.FILE = self.tmp / 'phrase_counts.json'
        habits._DEFAULT_FILE = habits.FILE
        habits.CODE_FILE = self.tmp / 'code_prefs.json'
        habits._DEFAULT_CODE_FILE = habits.CODE_FILE
        habits.LEGACY_FILE = self.tmp / 'phrase_counts.dpapi'
        habits.LEGACY_CODE_FILE = self.tmp / 'code_prefs.dpapi'

    def tearDown(self):
        personal_vocab.ROOT = self._orig_pv_root
        personal_vocab.FILE = self._orig_pv_file
        habits.FILE = self._orig_h_file
        habits._DEFAULT_FILE = self._orig_h_def
        habits.CODE_FILE = self._orig_h_code
        habits._DEFAULT_CODE_FILE = self._orig_h_def_code
        habits.LEGACY_FILE = self._orig_h_leg
        habits.LEGACY_CODE_FILE = self._orig_h_leg_code
        self._tmp.cleanup()

    def test_beam_pick_undo_and_recall(self):
        from types import SimpleNamespace
        from input_methods.suixie import user_words
        svc = ime.SuixieTextService(client=object())
        svc.sync = lambda: None
        svc.keyboardOpen = True
        svc.options = {'ai': 0, 'learning': 1, 'count': 8, 'mode': 2}
        svc._shadow.enabled = False
        self.addCleanup(svc.onDeactivate)

        def key(k):
            return SimpleNamespace(keyCode=k, charCode=0, isKeyDown=lambda _: False,
                                   isKeyToggled=lambda _: False)

        def pick():
            svc.code = 'xie yi duan'
            svc._inc_meta = {'写一段': {'depth': 2, 'consumed_len': 9, 'full_cover': True}}
            svc.display(['些一段', '协议', '谢意', '写一段'])
            svc.onKeyDown(key(52))
            self.assertIn('写一段', svc.memory.recall('xyd'))
        pick()
        for _ in range(3):
            svc.filterKeyDown(key(8))
        self.assertNotIn('写一段', svc.memory.recall('xyd'))
        self.assertTrue(svc._learning.flush())
        self.assertNotIn('写一段', personal_vocab.load()['personal_words'])
        pick()
        self.assertTrue(svc._learning.flush())
        fresh = rerank.PersonalMemory()
        user_words.UserWordStore().sync_to_memory(fresh)
        for code in ('xieyiduan', 'xyd', 'xieyd'):
            self.assertIn('写一段', fresh.recall(code))
        self.assertNotIn('写一段', fresh.recall('xy'))
        self.assertEqual(personal_vocab.load()['user_words']['写一段']['hits'], 2)

    def test_one_entry_multiple_recall_paths(self):
        import import_mspinyin
        from input_methods.suixie import user_words, en_dict
        personal_vocab.save({
            'en_words': ['MyCustomTool'],
            'phrases': {'mycustomtool': 3, 'TestToolName': 4, '写一段': 5},
            'phrase_candidates': {'未收录': 1},
        })
        mem = rerank.PersonalMemory()
        user_words.UserWordStore().sync_to_memory(mem)
        self.assertIn('写一段', mem.recall('xieyd'))
        self.assertNotIn('未收录', mem.recall('wsl'))
        self.assertEqual(en_dict.lookup('mycustomtoo').count('MyCustomTool'), 1)
        self.assertIn('TestToolName', en_dict.lookup('testtoolna'))
        self.assertNotIn('TestToolName', en_dict.lookup('testtoolna', use_user=False))
        self.assertGreater(mem.score('mycustom', 'MyCustomTool')[0], 0)
        with patch.object(habits, 'vocabulary', return_value={}):
            sections = {s['key']: s for s in import_mspinyin.collect_vocab_sections(rime_user_dir=self.tmp)}
        self.assertEqual(sections['personal_words']['count'], 4)
        self.assertNotIn('auto_phrases', sections)
        self.assertNotIn('en_user', sections)

    def test_step2_single_write_and_single_thread(self):
        update_calls = []
        orig_update = personal_vocab.update
        def _spy_update(fn, path=None, **kwargs):
            update_calls.append(1)
            return orig_update(fn, path=path, **kwargs)
        personal_vocab.update = _spy_update

        thread_creates = []
        orig_thread_init = threading.Thread.__init__
        def _spy_thread(self_t, *args, **kwargs):
            thread_creates.append(kwargs.get('target'))
            return orig_thread_init(self_t, *args, **kwargs)
        threading.Thread.__init__ = _spy_thread

        svc = None
        try:
            svc = ime.SuixieTextService(client=object())
            svc.options = {'learning': 1, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}
            svc._shadow = shadow_eval.ShadowEvaluator(stats_path=self.tmp / 'shadow_stats.json')
            svc._shadow.set_enabled(False)
            thread_creates.clear()

            # Queue all three before the consumer starts, independent of OS scheduling.
            with patch.object(svc._learning, '_ensure_thread', lambda: None):
                svc._learning.enqueue_commit('随写测试', code='sxc', hits=2, phrase_word='随写测试')
                svc._learning.enqueue_commit('输入法词', code='srf', hits=2, phrase_word='输入法词')
                svc._learning.enqueue_commit('人工智能', code='rgzn', hits=3, phrase_word='人工智能')
            with svc._learning._lock:
                svc._learning._ensure_thread()
            self.assertTrue(svc._learning.flush(timeout=10.0))

            self.assertEqual(len(thread_creates), 1, f'Expected 1 coalesced writer thread, got {len(thread_creates)}')
            self.assertEqual(len(update_calls), 1, f'Expected 1 personal_vocab.update call, got {len(update_calls)}')

            store = personal_vocab.load()
            self.assertIn('sxc\t随写测试', store['code_prefs'])
            self.assertEqual(store['code_prefs']['sxc\t随写测试'], 2)
            self.assertIn('rgzn\t人工智能', store['code_prefs'])
            self.assertIn('随写测试', store['phrase_candidates'])
            self.assertIn('随写测试', store['personal_words'])
        finally:
            threading.Thread.__init__ = orig_thread_init
            personal_vocab.update = orig_update
            if svc is not None:
                svc._learning.close()
                svc._habits.close()
                svc._code_prefs.close()

    def test_step2_hai_explicit_pick_survives_restart(self):
        # 1. User pages down on 'hai' and explicitly picks '氦'
        svc1 = ime.SuixieTextService(client=object())
        svc1.options = {'learning': 1, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}
        svc1._shadow = shadow_eval.ShadowEvaluator(stats_path=self.tmp / 'shadow_stats.json')
        svc1._shadow.set_enabled(False)
        svc1.memory.record('hai', '氦', '', now=10.0, delta=2)
        svc1._pending_disk_commit = {'code': 'hai', 'word': '氦', 'hits': 2}
        svc1._flush_pending_disk_commit()
        self.assertTrue(svc1._learning.flush(timeout=10.0))

        self.assertIn('氦', svc1.memory.recall('hai'))
        svc1._learning.close()
        svc1._habits.close()
        svc1._code_prefs.close()

        # 2. Simulate full restart: brand new SuixieTextService restores from personal_vocab.json
        svc2 = ime.SuixieTextService(client=object())
        svc2.options = {'learning': 1, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}
        svc2._shadow = shadow_eval.ShadowEvaluator(stats_path=self.tmp / 'shadow_stats.json')
        svc2._shadow.set_enabled(False)
        svc2._habits_restored = False
        svc2._restore_habits()
        self.assertIn('氦', svc2.memory.recall('hai'))
        svc2._learning.close()
        svc2._habits.close()
        svc2._code_prefs.close()
        rt = getattr(svc2, '_restore_thread', None)
        if rt is not None and rt.is_alive():
            rt.join(timeout=3.0)

    def test_step3_personal_words_idempotent_no_cross_source_sum(self):
        raw = {
            'version': 1,
            'counts': {'文件': 10},
            'code_prefs': {'hai\t氦': 1},
            'explicit_code_prefs': {'hai\t氦': 1700000000.0},
            'user_words': {'随写词': {'codes': ['suixieci', 'sxc'], 'hits': 2}},
            'en_words': ['DeepSeek', 'Codex'],
            'phrases': {'DeepSeek': 5, '测试短语': 3},
            'phrase_candidates': {'新候选': 2},
        }
        norm1 = personal_vocab._normalize(raw)
        # Re-normalizing must be 100% idempotent
        norm2 = personal_vocab._normalize(norm1)
        self.assertEqual(norm1, norm2)

        pw = norm1['personal_words']
        # DeepSeek must appear ONCE under canonical lowercase key, preserving proper case and separate sources
        self.assertIn('deepseek', pw)
        self.assertNotIn('DeepSeek', pw)
        ds = pw['deepseek']
        self.assertEqual(ds['word'], 'DeepSeek')
        self.assertEqual(ds['sources']['en_dict'], {'enabled': True})
        self.assertEqual(ds['sources']['phrase'], {'enabled': True, 'hits': 5, 'variants': {'DeepSeek': 5}})

        # Views must round-trip every source without mixing counts or dropping entries
        views = personal_vocab.source_views_from_personal_words(pw)
        self.assertEqual(views['user_words'], raw['user_words'])
        self.assertEqual(views['en_words'], raw['en_words'])
        self.assertEqual(views['phrases'], raw['phrases'])
        self.assertEqual(views['phrase_candidates'], raw['phrase_candidates'])

        # Updating en_words alone MUST NOT wipe user_words, phrases, or manual flag
        norm1['personal_words']['deepseek']['manual'] = True
        norm1['en_words'] = ['Codex']
        after_en_rebuild = personal_vocab._normalize(norm1)
        self.assertTrue(after_en_rebuild['personal_words']['deepseek']['manual'])
        self.assertEqual(after_en_rebuild['personal_words']['deepseek']['sources']['phrase']['hits'], 5)
        self.assertNotIn('en_dict', after_en_rebuild['personal_words']['deepseek']['sources'])
        self.assertIn('随写词', after_en_rebuild['user_words'])

    def test_user_words_dirty_kept_on_write_failure_and_retried(self):
        from input_methods.suixie import user_words
        store = user_words.UserWordStore()
        store.load()
        orig_update = personal_vocab.update
        calls = []
        def _fail_once(fn, path=None, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise OSError('simulated write failure')
            return orig_update(fn, path=path, **kwargs)
        personal_vocab.update = _fail_once
        try:
            store.record_partial_commit('重试新词', raw_code='chongshixinci')
            # First write failed -> word MUST remain in _dirty_words and NOT yet on disk
            self.assertIn('重试新词', store._dirty_words)
            self.assertNotIn('重试新词', personal_vocab.get_section('user_words'))
            # Retry succeeds -> persisted and cleared from _dirty_words
            store.save()
            self.assertNotIn('重试新词', store._dirty_words)
            self.assertIn('重试新词', personal_vocab.get_section('user_words'))
        finally:
            personal_vocab.update = orig_update

    def test_user_words_clear_not_resurrected_by_stale_instance(self):
        from input_methods.suixie import user_words
        personal_vocab.update(lambda s: s['user_words'].update({
            '待删一': {'codes': ['daishanyi', 'dsy'], 'hits': 3},
            '待删二': {'codes': ['daishaner', 'dse'], 'hits': 2},
        }))
        store_a = user_words.UserWordStore()
        store_b = user_words.UserWordStore()
        store_a.load()
        store_b.load()
        self.assertEqual(len(store_a.words), 2)
        self.assertEqual(len(store_b.words), 2)

        # A explicitly clears all user_words
        store_a.clear()
        self.assertEqual(personal_vocab.get_section('user_words'), {})

        # B still holds stale 2 words in memory, adds 1 new word -> MUST NOT resurrect cleared 2 words
        store_b.record_partial_commit('新增词', raw_code='xinzengci')
        disk_uw = personal_vocab.get_section('user_words')
        self.assertEqual(set(disk_uw.keys()), {'新增词'})
        store_c = user_words.UserWordStore()
        store_c.load()
        self.assertEqual(set(store_c.words.keys()), {'新增词'})

    def test_user_words_stale_process_merge_never_overwrites(self):
        from input_methods.suixie import user_words
        # 1. Old store loads empty user_words
        old_store = user_words.UserWordStore()
        old_store.load()
        self.assertEqual(old_store.words, {})
        # 2. External process restores 2 user_words to disk
        personal_vocab.update(lambda s: s['user_words'].update({
            '旧词一': {'codes': ['jiuciyi', 'jcy'], 'hits': 3},
            '旧词二': {'codes': ['jiucier', 'jce'], 'hits': 2},
        }))
        # 3. Old store learns 1 new word and saves -> MUST merge, NOT overwrite
        old_store.record_partial_commit('新词三', raw_code='xincisan')
        # 4. All 3 words must exist on disk and in old_store.words with original codes & hits
        disk_uw = personal_vocab.get_section('user_words')
        self.assertIn('旧词一', disk_uw)
        self.assertIn('旧词二', disk_uw)
        self.assertIn('新词三', disk_uw)
        self.assertEqual(disk_uw['旧词一'], {'codes': ['jiuciyi', 'jcy'], 'hits': 3})
        self.assertEqual(disk_uw['旧词二'], {'codes': ['jiucier', 'jce'], 'hits': 2})
        self.assertIn('旧词一', old_store.words)
        self.assertIn('旧词二', old_store.words)

    def test_sync_habits_missing_files_never_clear_user_words(self):
        # Seed user_words in isolated personal_vocab.json
        personal_vocab.update(lambda s: s['user_words'].update({'测试自造': {'codes': ['ceshizizao', 'cszz'], 'hits': 3}}))
        # Point habits.FILE & CODE_FILE to separate files (simulating test_rerank.py / transient missing files)
        habits.FILE = self.tmp / 'sep_counts.json'
        habits._DEFAULT_FILE = self.tmp / 'other_counts.json'
        habits.CODE_FILE = self.tmp / 'sep_code.json'
        habits._DEFAULT_CODE_FILE = self.tmp / 'other_code.json'
        habits.FILE.write_text('{}', encoding='utf8')
        habits.CODE_FILE.write_text('{}', encoding='utf8')

        svc = ime.SuixieTextService(client=object())
        try:
            svc.options = {'learning': 1, 'ai': 0, 'rerank': 1, 'count': 5, 'mode': 2, 'probability': 0}
            svc._shadow = shadow_eval.ShadowEvaluator(stats_path=self.tmp / 'shadow_stats.json')
            svc._shadow.set_enabled(False)
            svc._sync_habits()
            # Delete temp habits file -> MUST NOT wipe user_words
            habits.FILE.unlink()
            svc._sync_habits()
            self.assertEqual(personal_vocab.get_section('user_words'), {'测试自造': {'codes': ['ceshizizao', 'cszz'], 'hits': 3}})
            # Delete temp code prefs file -> MUST NOT wipe user_words
            habits.CODE_FILE.unlink()
            svc._sync_habits()
            self.assertEqual(personal_vocab.get_section('user_words'), {'测试自造': {'codes': ['ceshizizao', 'cszz'], 'hits': 3}})
        finally:
            svc._learning.close()
            svc._habits.close()
            svc._code_prefs.close()

    def test_step3_live_snapshot_migration_roundtrip_on_temp_copy(self):
        live_snap = Path(r'E:\AI\local\personal_vocab.json')
        if not live_snap.exists():
            self.skipTest('live personal_vocab.json not present')
        dst = self.tmp / 'personal_vocab.json'
        shutil.copy2(live_snap, dst)
        before = json.loads(dst.read_text(encoding='utf8'))
        after1 = personal_vocab.load(path=dst)
        after2 = personal_vocab._normalize(after1)
        self.assertEqual(after1, after2)
        views = personal_vocab.source_views_from_personal_words(after1['personal_words'])
        self.assertEqual(views['user_words'], after1['user_words'])
        self.assertEqual(set(w.lower() for w in views['en_words']), set(w.lower() for w in after1['en_words']))
        self.assertEqual(views['phrases'], after1['phrases'])
        self.assertEqual(views['phrase_candidates'], after1['phrase_candidates'])
        self.assertEqual(after1['counts'], before.get('counts', {}))
        self.assertEqual(after1['code_prefs'], before.get('code_prefs', {}))


if __name__ == '__main__':
    unittest.main()
