"""Bounded speculative continuation search for the append-only PIME page."""

from collections import defaultdict, OrderedDict
from math import log


class SentenceSearch:
    def __init__(self, index, direct):
        self.direct = direct
        self.singles = defaultdict(list)
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        for tid, word in getattr(index, "words", {}).items():
            word = word.lstrip()
            if len(word) == 1:
                keys = set()
                for py in direct.char_pinyins.get(word, ()):
                    keys.update((py, py[0]))
                for key in keys:
                    self.singles[key].append((tid, word))

    def matches(self, segments, distribution, opening=False, limit=6, exact=False):
        weights, total = distribution
        best = {}
        key = ""
        for count, segment in enumerate(segments[:8], 1):
            key += segment
            if (opening and count == len(segments)) or (exact and count != len(segments)):
                continue
            bucket = self.direct.by_abbr if len(key) == count else self.direct.by_opening
            entries = self.singles.get(key, ()) if count == 1 else bucket.get(key, ())
            for tid, word in entries:
                if len(word) != count:
                    continue
                raw = float(weights[tid])
                if raw <= 0 or (word in best and best[word][0] >= raw):
                    continue
                if count > 1 and len(key) != count:
                    if not all(
                        seg in self.direct.char_pinyins[ch]
                        or (
                            len(seg) == 1
                            and any(p.startswith(seg) for p in self.direct.char_pinyins[ch])
                        )
                        for ch, seg in zip(word, segments)
                    ):
                        continue
                best[word] = raw, int(tid)
        for word in sorted(best, key=lambda w: -best[w][0])[:limit]:
            raw, tid = best[word]
            yield word, tid, log(raw / float(total))

    def _select_3syl_beam(self, segments, dist, beam_width):
        """Select up to beam_width opening prefixes covering both 1+2 and 2+1 splits."""
        cands = list(self.matches(segments, dist, opening=True, limit=max(8, beam_width * 2)))
        if not cands:
            cands = [
                it for it in self.matches(segments, dist, limit=max(8, beam_width * 2))
                if len(it[0]) < len(segments)
            ]
        if not cands:
            return []
        chosen = []
        used = set()
        # Guarantee one length-1 (1+2) and one length-2 (2+1) prefix if available.
        for want_len in (1, 2):
            for w, tid, lp in cands:
                if len(w) == want_len and w not in used:
                    chosen.append((w, [tid], lp))
                    used.add(w)
                    break
        for w, tid, lp in cands:
            if len(chosen) >= beam_width:
                break
            if w not in used and len(w) in (1, 2):
                chosen.append((w, [tid], lp))
                used.add(w)
        return chosen

    def _get_continuation(self, session, ctx, ids):
        """Shared 64-entry LRU cache keyed by (adapter_key, context, token_ids)."""
        key = (session.opening_key, ctx, tuple(ids))
        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.cache_misses += 1
        # Empty context uses the dominant seed of the opening mixture.
        dist = session.engine.continuation_distribution(ctx or "用户：", ids)
        self.cache[key] = dist
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return dist

    def warm(self, session, ctx, segments, cancelled):
        """Fill only the first-token paths that a longer page can reuse."""
        if len(segments) not in (1, 2) or (ctx and ctx != session.cached_context):
            return
        dist = session.engine.distribution if ctx else session.opening
        if dist is None or cancelled():
            return
        for _, tid, _ in self.matches(segments, dist, limit=len(segments), exact=True):
            if cancelled():
                break
            self._get_continuation(session, ctx, [tid])

    def expand(self, session, request):
        ctx = request["context"]
        segments = request["segments"]
        depth = request["depth"]
        beam_width = max(2, min(6, int(request.get("beam_width", 4))))
        target_len = len(segments)
        is_3syl = (target_len == 3)
        if not 2 <= depth <= 4 or not 3 <= target_len <= 96:
            return {}
        if is_3syl and depth != 2:
            return {}
        if ctx and ctx != session.cached_context:
            return {}
        dist = session.engine.distribution if ctx else session.opening
        if dist is None:
            return {}
        beam = request.get("beam")
        if depth == 2:
            if is_3syl:
                beam = self._select_3syl_beam(segments, dist, beam_width)
            else:
                beam = [(w, [tid], lp) for w, tid, lp in self.matches(segments, dist, opening=True, limit=beam_width)]
                if not beam:
                    beam = [
                        (w, [tid], lp)
                        for w, tid, lp in self.matches(segments, dist, limit=beam_width)
                        if len(w) < target_len
                    ]
        choices = {}
        for prefix, ids, lp in beam or ():
            if session.bg_cancel.is_set():
                return {"cancelled": True}
            cont = self._get_continuation(session, ctx, ids)
            if session.bg_cancel.is_set():
                return {"cancelled": True}
            rem = segments[len(prefix) :]
            for word, tid, score in self.matches(rem, cont):
                text = prefix + word
                if is_3syl and len(text) != 3:
                    continue
                if text not in choices or choices[text][2] < lp + score:
                    choices[text] = (text, ids + [tid], lp + score)
        complete = sorted(
            (item for item in choices.values() if len(item[0]) == target_len),
            key=lambda item: -item[2],
        )
        if is_3syl:
            ranked = complete
            next_beam = []
            max_out = 5
        else:
            partial = sorted(
                (item for item in choices.values() if len(item[0]) < target_len),
                key=lambda item: -item[2] / len(item[0]),
            )
            ranked = complete + partial
            next_beam = partial[:beam_width] if depth < 4 else []
            max_out = 4
        return dict(
            beam=next_beam,
            words=[
                dict(
                    text=w,
                    consumed_len=sum(map(len, segments[: len(w)])),
                    depth=depth,
                    score=round(lp, 4),
                    full_cover=(len(w) == target_len),
                )
                for w, _, lp in ranked[:max_out]
            ],
        )
