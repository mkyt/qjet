"""Engine process (Phase 6): owns libq27 and schedules the requests (docs/architecture.md §10).

The API server (server.py) starts this in its own process and talks to it over a multiprocessing pipe,
so a crash of the engine (a CUDA error) leaves the server up: it answers 503 and starts a new engine.

Scheduling: up to MAX_SEQS requests run at once (the rest wait in arrival order). They take turns on the
GPU: the engine parks the running sequence's state in a device area and resumes another one (~0.5 ms,
Model::seq_swap), so a turn is a prefill chunk or a few decode steps. Prefills go first (shortest rest
first: a short warm turn of an agent is not stuck behind a long cold prompt; the rest counts PREFILL_AGING
tokens shorter per second waited, so a stream of short turns does not starve a long prompt), but each second of prefill
gives the decoding requests DECODE_SHARE seconds, so their output does not stop during a long prompt.
Decoding requests take turns of SCHED_QUANTUM_MS, or with BATCH_DECODE (P6-10, speculative decoding) step
together: one batched step drafts and verifies all of them (Model::spec_step_lanes; each gets the tokens
it would get alone), so the GEMMs read the weights once for up to MAX_SEQS requests. When the KV pool runs
out, the latest request (the one that ran out, if it is the latest) is suspended to the prefix cache (its
state becomes a checkpoint, its pages go back) and goes back to the head of the queue.

Admission (P7-14): the engine has room for MAX_SEQS requests (parking areas, lanes); how many run is decided
while it runs. A waiting request starts only while fewer than the target (max_seqs, MAX_SEQS at the start,
set by /admin/concurrency) run, the KV pool has room for it (ADMIT_KV: free pages and pages only checkpoints
hold cover the rest of every running prompt, KV_RESERVE_TOKENS of output for each request, and one more
parking area), and one more request would not slow each one below MIN_SEQ_TPS (measured tok/s per request
for each number of requests decoding together). With nothing running, the first waiting request always
starts. A request waiting for room rather than one suspended later keeps its turn and its KV.

Messages (pickled tuples). In: ("submit", rid, request), ("cancel", rid), ("config", changes, n), ("stop", seconds to
save the prefix cache to disk).
Out: ("ready", info), ("start", rid, info), ("tok", rid, [ids][, logprobs: per id (logprob, [(id, logprob)])]), ("done", rid, finish, info),
("prefilled", rid, info: the prompt side of "done"'s info after a prefill ends, for a request a stop string ends),
("error", rid, message[, HTTP status: 400 for an image or video that cannot be decoded]), ("metrics", dict), ("config", settings, n: the change answered, or None),
("memory", the pools: once after "ready"), ("stats", snapshot: the requests, KV pool and device memory, every STATS_INTERVAL s while busy),
("event", rid, kind, text: an admission wait, a preemption, an engine error).
"""

import array
import collections
import ctypes
import os
import random
import re
import sys
import time
import traceback

PREFILL, DECODE = "prefill", "decode"
PAGE = 64  # tokens of a KV page (kernels.h kPageTokens)
ADMIT_RECHECK = 0.05  # s between checks of a request kept waiting by the admission
RATE_WINDOW = 10.0    # s of decoding the measured tok/s per request averages over
STATS_INTERVAL = 0.5  # s between stats snapshots (the stats UI) while requests run
STATS_IDLE = 5.0      # s between them while idle
PREFILL_AGING = 2000  # tokens a waiting prompt's rest counts as shorter per second it has waited (no starvation)


class ImageError(Exception):
    """An image or video of the request cannot be decoded (the client's error: 400)."""


def log(msg):
    print(f"[sched] {msg}", file=sys.stderr, flush=True)


class Seq:
    """A request: its prompt, sampling settings, progress and place in the engine."""

    def __init__(self, rid, req, now):
        self.rid = rid
        self.prompt = list(req["ids"])
        self.max_new = req["max_new"]
        self.temperature, self.top_k, self.top_p = req["temperature"], req["top_k"], req["top_p"]
        self.min_p = req.get("min_p", 0.0)
        self.presence, self.frequency = req.get("presence_penalty", 0.0), req.get("frequency_penalty", 0.0)
        self.logprobs = req.get("logprobs", -1)  # top logprobs per token (0..20; -1: none)
        # logit_bias ({token id: value}), min_tokens (the end-of-sequence ids are banned until that many tokens are
        # out) and ignore_eos (they are ordinary tokens): the engine's logit bias (Engine.bias_set) and its steps.
        self.bias = {int(k): float(v) for k, v in (req.get("logit_bias") or {}).items()}
        self.min_tokens, self.ignore_eos = req.get("min_tokens", 0), bool(req.get("ignore_eos"))
        # The engine draws the token at sequence index i by (seed, i): one key for the whole request, so with a seed its
        # tokens do not depend on preemptions, forced outputs, speculative steps or the other requests running with it.
        # Without one the key has bit 63 set (engine spec.h kUnkeyed): the 27B engine's speculative steps then accept
        # by rejection sampling, which accepts more sampled drafts but makes the tokens depend on the drafts.
        seed = req.get("seed")
        self.seed = random.Random(seed).getrandbits(63) | (0 if seed is not None else 1 << 63)
        # (spans [(start, gh, gw)], [source per span], [(encoded video, plan)]) or None: server.py Images.prepare
        self.images = req.get("images")
        self.decoding = {}       # image index -> Future of its pixels (imageproc.rgb), ("video", k) -> of the
        #                          video's frames (videoproc.frames), started on arrival
        # The images in the engine's image table while the prompt runs (Scheduler.mm_ready): span index -> row, and
        # video k -> (first pair, its frames from there) until the prompt has passed the video.
        self.mm_rows, self.mm_frames = {}, {}
        self.mm_waited = 0.0     # seconds decoding images or waiting for their decode (log)
        self.arrival = now
        self.out = []            # generated tokens (EOS excluded)
        self.eng_ids = self.prompt  # what the engine runs (prompt + earlier output after a preemption)
        # Forced output (tool_choice): (token id, ids) continues the output with ids after that token (the end of the
        # reasoning); with no token id, the output starts with them. unsent: forced tokens the server has not got yet
        # (they go out with the next generated ones).
        self.force, self.unsent = req.get("force"), []
        if self.force is not None and self.force[0] is None:
            self.out, self.force = list(self.force[1]), None
            self.eng_ids, self.unsent = self.prompt + self.out, list(self.out)
        # Thinking budget: (the ids an output that reasons starts with, the token that ends the reasoning, the ids that
        # close it, the reasoning tokens allowed). The engine runs up to stop_at output tokens, exactly there whatever
        # the steps' drafts, and the reasoning still open then is closed (Scheduler.close_reasoning).
        self.think, self.stop_at = req.get("think"), None
        # Structured output: the llguidance grammar, and the tokens after which it applies, one after the other (the end
        # of the reasoning, the start of a tool call; empty: from the start). matcher: made on arrival (Scheduler.submit); gm: the same once the grammar
        # applies (every output token after that goes through it, and the engine masks the logits by it).
        self.grammar, self.grammar_after = req.get("grammar"), list(req.get("grammar_after") or ())
        self.matcher = self.gm = None
        if self.think is not None and self.think_end() == 0:  # (a budget of 0 in a prompt that opened the reasoning)
            self.out = self.closing()
            self.eng_ids, self.unsent = self.prompt + self.out, list(self.out)
        self.started = False     # prefix_begin done (the engine holds its state: running or parked)
        self.area = None         # parking area while parked
        self.phase = PREFILL
        self.fed = 0             # tokens of eng_ids the engine has run
        self.est_cached = 0      # expected cache hit (to order prefills before they start)
        self.at = []             # checkpoint positions of the prompt
        self.cached = None       # tokens restored by the first prefix_begin
        self.reusable = 0
        self.last_run = 0.0
        self.first_token = None
        self.preempted = 0
        self.dead = False
        self.share_with, self.share_len = None, 0  # an earlier request still computing a prefix this one shares
        self.held = False        # kept waiting by the admission (counted once)
        self._bytes = None
        self.begun = None        # time of the first prefix_begin
        self.computed = 0        # prompt tokens prefilled (not restored from the cache)
        self.prefill_s = self.decode_s = 0.0  # time in its prefill turns / decode turns (a batched turn counts for each)
        self.steps = 0           # decode steps (speculative: verify steps)
        self.drafted = self.draft_accepted = 0  # draft tokens verified, and those accepted (as llama.cpp counts them)
        self.marks = [0, 0, 0]   # end of the first message, starts of the last message and the generation prompt

    @property
    def biased(self):
        return bool(self.bias) or self.min_tokens > 0

    def think_end(self):
        """The output length at which the reasoning's budget is used up, or None: no budget, or no open reasoning."""
        if self.think is not None:
            opens, end, _, budget = self.think
            if self.out[:len(opens)] == opens[:len(self.out)] and end not in self.out:
                return len(opens) + budget
            self.think = None
        return None

    def closing(self):
        """The ids that close the reasoning, and those a forced output continues with after its end. A grammar that
        starts there applies from now on."""
        _, end, close, _ = self.think
        self.think, ids = None, list(close)
        if self.force is not None and self.force[0] == end:
            ids, self.force = ids + list(self.force[1]), None
        if self.grammar_after and self.grammar_after[0] == end:
            self.grammar_after = self.grammar_after[1:]
        return ids

    def rest(self):
        return len(self.eng_ids) - (self.fed if self.started else self.est_cached)

    def ids_bytes(self):
        if self._bytes is None or len(self._bytes) != 4 * len(self.eng_ids):
            self._bytes = array.array("i", self.eng_ids).tobytes()
        return self._bytes


class Scheduler:
    def __init__(self, conn, cfg):
        import diskcache
        import q27lib
        from q27lib import Engine, EngineError, KvFull

        self.conn, self.cfg, self.KvFull, self.EngineError = conn, cfg, KvFull, EngineError
        for k, v in cfg.get("env", {}).items():  # (the start settings, launch.py; None: unset)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.engine = Engine(cfg["model"], max_tokens=cfg["max_tokens"], prefill_chunk=cfg["prefill_chunk"],
                             kv_dtype=cfg["kv_dtype"], draft=cfg.get("draft"))
        self.disk = diskcache.opened(self.engine, cfg, q27lib.LIB_PATH, log)
        self.spec = cfg.get("draft") is not None and self.engine.has_draft
        # What depends on the model comes from the engine (EngineInfo in engine/src/common/capi.h has the meanings).
        # Draft tokens are reported as a step's verified rows but the first, where that is what was drafted.
        self.info = self.engine.info()
        self.engine_seqs = max(1, min(cfg["max_seqs"], self.engine.park_slots + 1))
        self.max_seqs = self.engine_seqs  # the target number of running requests (<= engine_seqs)
        self.admit_kv, self.kv_reserve, self.min_tps = True, 4096, 0.0
        self.configure({k: cfg[k] for k in ("target_seqs", "admit_kv", "kv_reserve", "min_seq_tps") if k in cfg})
        self.rates = {}          # n -> [tokens per request, seconds] with n requests decoding together (decayed sums)
        self.blocked = None      # why the first waiting request waits ("kv", "speed") or None
        self.held_until = (None, 0.0)  # (request, time): skip checking it again until then
        self.batch = cfg.get("batch_decode", True) and self.engine.max_lanes > 1
        self.share = cfg["decode_share"]
        self.quantum = cfg["quantum_ms"] / 1000.0
        self.eos = set(cfg["eos"])
        self.im_start = cfg["im_start"]
        self.user = cfg.get("user")
        self.breaks = frozenset(cfg.get("breaks", ()))
        self.ckpt_min_gap = max(0, int(os.environ.get("QJET_CKPT_MIN_GAP", "0")))
        self.waiting = collections.deque()
        self.alive = []          # admitted, unfinished
        self.by_id = {}
        self.cur = None          # the sequence in the engine's working state (may be finished)
        self.credit = 0.0        # decode time owed to decoding requests by the prefills (DECODE_SHARE)
        self.history = collections.deque(maxlen=64)  # recent sequences (prompt + output) as int32 bytes
        self.decoder = None      # threads that decode images (prefetch)
        # Loans of KV pool memory for decoding videos on NVDEC (Engine.kv_lend: the driver allocates the decoder's
        # surfaces outside the engine's pools), made and returned on this thread; a decoder thread queues its loan
        # here when it is done.
        self.returns = collections.deque()
        self.m = collections.Counter()
        self.last_metrics = self.last_stats = 0.0
        self.cache_full = False  # every state slot of the prefix cache allocated (poll)
        self.lltok = None        # llguidance's tokenizer (structured output; made with the first grammar)

    # ------------------------------------------------------------ messages

    def send(self, *msg):
        self.conn.send(msg)

    def poll(self, block):
        self.unlend()
        # Idle: allocate the prefix cache's state slots one by one (not at startup, so the engine is ready sooner),
        # then wake up now and then for a stats snapshot.
        if block and not self.cache_full:
            self.cache_full = self.engine.cache_grow(1) == 0
            block = self.cache_full
        if block:
            self.conn.poll(STATS_IDLE)
        while self.conn.poll(0):
            msg = self.conn.recv()
            if msg[0] == "submit":
                self.submit(msg[1], msg[2])
            elif msg[0] == "cancel":
                self.cancel(msg[1])
            elif msg[0] == "config":
                self.configure(msg[1])
                self.send("config", self.settings(), msg[2])
            elif msg[0] == "stop":
                if self.disk:
                    self.disk.save(msg[1])
                raise SystemExit(0)

    def submit(self, rid, req):
        # (the server checks the request; a malformed one that gets past it fails alone, not the engine)
        try:
            s = Seq(rid, req, time.time())
            array.array("i", s.prompt)  # (integers that fit int32)
            # (an image's positions hold ids above the vocabulary: image_tokens.image_token_ids)
            if s.prompt and (min(s.prompt) < 0 or (max(s.prompt) >= self.info["vocab"] and not s.images)):
                raise ValueError(f"a prompt token id is out of the vocabulary (0..{self.info['vocab'] - 1})")
        except (TypeError, ValueError, KeyError, OverflowError) as e:
            self.send("error", rid, f"bad request: {e}", 400)
            return
        if s.grammar is not None:
            try:
                s.matcher = self.matcher(s.grammar)
            except ValueError as e:
                self.send("error", rid, str(e), 400)
                return
            s.gm = None if s.grammar_after else s.matcher
            self.m["q27:structured_requests_total"] += 1
        s.reusable = self.reusable(s.prompt)
        # Requests that arrive together (an agent and its sub-agents) often share a long prefix (the system
        # prompt and tools) that no checkpoint holds yet: the later one waits until the earlier one has run
        # past it (with a checkpoint planned there) instead of computing it again.
        p = array.array("i", s.prompt).tobytes()
        unplanned = 0
        for o in list(self.alive) + list(self.waiting):
            n = lcp_bytes(p, array.array("i", o.eng_ids).tobytes())
            n = min(n, len(s.prompt) - 1) // 64 * 64
            if n <= max(s.reusable, s.share_len) + 256 or (o.started and o.fed >= n):
                continue
            if o.started:  # (its checkpoints are planned: the last one inside the shared prefix, if that is worth it)
                cut = max((a // 64 * 64 for a in o.at if a // 64 * 64 <= n), default=0)
                if n > cut + 256:
                    unplanned = max(unplanned, n)
                if cut <= max(s.reusable, s.share_len) + 256 or o.fed >= cut:
                    continue
                n = cut
            s.share_with, s.share_len = o, n
        if s.share_with is not None:
            o = s.share_with
            if not o.started:
                o.at = sorted(set(o.at) | {s.share_len})
            s.reusable = s.share_len
        # (a prefix shared with a started request that saves nothing there: this one saves it for those that follow)
        s.at = self.checkpoints(s.prompt, max(s.reusable, unplanned))
        # (stats: where the first message ends, the last message and the generation prompt start)
        starts = [i for i, t in enumerate(s.prompt) if t == self.im_start]
        s.marks = (starts[1:2] or [0]) + (starts[-2:-1] or [0]) + (starts[-1:] or [0])
        s.est_cached = s.reusable
        if s.images:
            self.prefetch(s)
        self.by_id[rid] = s
        self.waiting.append(s)
        self.m["q27:requests_total"] += 1

    def matcher(self, grammar):
        """An llguidance matcher of a grammar (structured output); ValueError when it cannot be used."""
        import llguidance

        if self.lltok is None:
            t0 = time.time()
            words = self.engine.mask_row(0)[1] * 8  # (the engine's mask rows: one bit per token of its vocabulary)
            self.lltok = llguidance.LLTokenizer(self.cfg["tokenizer"], n_vocab=words, eos_token=sorted(self.eos))
            log(f"grammar tokenizer ready ({time.time() - t0:.2f} s)")
        m = llguidance.LLMatcher(self.lltok, grammar, log_level=0)
        if m.is_error():
            raise ValueError(f"the output format cannot be used: {m.get_error()}")
        return m

    def prefetch(self, s):
        """Starts decoding the images and videos that lie past the reusable prefix, which begin() will likely
        encode, on threads while the request waits (those inside the prefix are decoded only if the cache misses
        them)."""
        if self.decoder is None:
            from concurrent.futures import ThreadPoolExecutor

            self.decoder = ThreadPoolExecutor(2, thread_name_prefix="image")
        spans, srcs, _ = s.images
        for i, ((start, gh, gw), src) in enumerate(zip(spans, srcs)):
            if start + gh * gw > s.reusable:
                key = i if src[0] == "image" else ("video", src[1])
                if key not in s.decoding:  # (a video: from its first pair past the prefix on)
                    g = src[2] if src[0] == "video" else 0
                    sessions, loan = self.lend(s, key, g)
                    f = self.decoder.submit(self.decode, s, key, sessions, g)
                    if loan >= 0:
                        f.add_done_callback(lambda _, loan=loan: self.returns.append(loan))  # (cancelled too)
                    f.first_pair = g
                    s.decoding[key] = f

    def lend(self, s, key, g=0):
        """(sessions, loan): the parallel decoders for video `key` from its pair g on and a loan of KV pool memory
        covering what they take (-1: none; an image, or a pool that cannot spare it: then one decoder, the memory
        taken beyond the budget)."""
        if not isinstance(key, tuple):
            return 0, -1
        import videoproc

        raw, plan = s.images[2][key[1]]
        plan = videoproc.tail(plan, g)
        try:
            need, sessions = videoproc.memory(raw, plan)
        except ValueError:  # (the decode reports it)
            return 0, -1
        loan = self.engine.kv_lend(need)
        if loan < 0 and self.cur is not None and self.cur.dead:
            self.engine.reset()
            self.cur = None
            loan = self.engine.kv_lend(need)
        if loan < 0 and sessions > 1:
            need, sessions = videoproc.memory(raw, plan, 1)
            loan = self.engine.kv_lend(need)
        if loan < 0:
            log(f"{s.rid}: decoding a video with {need / 2**20:.0f} MiB of device memory not lent by the KV pool")
        return sessions, loan

    def unlend(self):
        while self.returns:
            self.engine.kv_unlend(self.returns.popleft())

    def decode(self, s, key, sessions=0, g=0):
        """The pixels of image `key` (imageproc) or the frames of video ("video", k) from its pair g on
        (videoproc.frames; only the samples from the closed key frame before them are decoded)."""
        spans, srcs, videos = s.images
        if isinstance(key, tuple):
            import videoproc

            raw, plan = videos[key[1]]
            return videoproc.frames(raw, videoproc.tail(plan, g), sessions=sessions)
        import imageproc

        _, raw, size, _, *resample = srcs[key]  # (Muse Glimmer: its filter, imageproc.GlimmerImageProcessor)
        if self.info["image_input"] == "image":
            return imageproc.rgb_as_is(raw)
        return imageproc.rgb(raw, size, *resample)

    def drop_decoding(self, s):
        for f in s.decoding.values():
            f.cancel()
        s.decoding.clear()

    def cancel(self, rid):
        s = self.by_id.get(rid)
        if s is None:
            return
        if s in self.waiting:
            self.waiting.remove(s)
        self.finish(s, "cancelled", save=False)

    def configure(self, c):
        """Admission settings (cfg at the start, then /admin/concurrency); values are clamped to valid ones."""
        if c.get("target_seqs") is not None:
            self.max_seqs = max(1, min(int(c["target_seqs"]), self.engine_seqs))
        if c.get("admit_kv") is not None:
            self.admit_kv = bool(c["admit_kv"])
        if c.get("kv_reserve") is not None:
            self.kv_reserve = max(0, int(c["kv_reserve"]))
        if c.get("min_seq_tps") is not None:
            self.min_tps = max(0.0, float(c["min_seq_tps"]))

    def settings(self):
        return {"target_seqs": self.max_seqs, "engine_seqs": self.engine_seqs, "admit_kv": self.admit_kv,
                "kv_reserve": self.kv_reserve, "min_seq_tps": self.min_tps,
                "rates": {n: round(self.rate(n), 1) for n in sorted(self.rates)},
                "running": len(self.alive), "waiting": len(self.waiting), "blocked": self.blocked}

    # ------------------------------------------------------------ admission (P7-14)

    def admit(self, s):
        """Whether the first waiting request may start now (below the target number of requests)."""
        held, until = self.held_until
        if held is s and time.time() < until:
            return False
        reason = None
        if self.alive:
            # (a suspended request waits for room even without ADMIT_KV: let in at once, it would run out again)
            if (self.admit_kv or s.preempted) and not self.kv_room(s):
                reason = "kv"
            elif self.min_tps > 0 and self.predicted_rate(len(self.alive) + 1) < self.min_tps:
                reason = "speed"
        if reason and not s.held:
            s.held = True
            self.m[f'q27:admission_waits_total{{reason="{reason}"}}'] += 1
            log(f"{s.rid}: waits for room ({reason}), {len(self.alive)} running")
            self.send("event", s.rid, "wait", f"waits for room ({reason}), {len(self.alive)} running")
        self.blocked = reason
        self.held_until = (s, time.time() + ADMIT_RECHECK) if reason else (None, 0.0)
        return reason is None

    def live_prefix(self, s):
        """Tokens of s's prompt whose KV pages a running request holds already (a shared prefix)."""
        p = s.ids_bytes()
        n = max((lcp_bytes(p, o.ids_bytes()[:4 * o.fed]) for o in self.alive if o.started and o is not s), default=0)
        return n // PAGE * PAGE

    def kv_room(self, s):
        """Whether the KV pool holds s next to the running requests: the free pages and the pages only
        checkpoints hold (evicted when needed) cover the rest of each prompt, kv_reserve tokens of output of
        each request, and the parking areas of one more request."""
        st = self.engine.cache_stats()
        room = st["free_pages"] + st["checkpoint_only_pages"]
        parked = sum(1 for o in self.alive if o.area is not None)
        room -= max(0, len(self.alive) - parked) * st["park_pages"]  # (n + 1 requests park n at most)
        need = 0
        for o in self.alive + [s]:
            prompt = len(o.eng_ids) - (o.fed if o.started else self.live_prefix(o))
            out = min(max(0, o.max_new - len(o.out)), self.kv_reserve)
            need += -(-max(0, prompt) // PAGE) + -(-out // PAGE)
        return need <= room

    def predicted_rate(self, n):
        """tok/s per request with n requests decoding together: measured, or scaled from the largest measured
        number below n by the step time; no limit before anything was measured."""
        if n in self.rates:
            return self.rate(n)
        below = [m for m in self.rates if m < n]
        if not below:
            return float("inf")
        m = max(below)
        cost = self.info["lane_cost"]
        return self.rate(m) * (1 + cost * m) / (1 + cost * n)

    def rate(self, n):
        tokens, seconds = self.rates[n]
        return tokens / seconds

    def measure(self, n, tokens, dt):
        """A decode turn of n requests: tokens in all, dt seconds. The sums decay with a time constant of about
        RATE_WINDOW seconds of decoding with n requests, so a slow turn (a graph capture) weighs by its time."""
        if dt <= 0:
            return
        k = max(0.0, 1.0 - dt / RATE_WINDOW)
        t, sec = self.rates.get(n, (0.0, 0.0))
        self.rates[n] = [t * k + tokens / n, sec * k + dt]

    # ------------------------------------------------------------ prefix cache helpers

    def reusable(self, prompt):
        """Tokens of the prompt an ideal prefix cache could reuse: the longest common prefix with a recent
        prompt + output (the rest is new to the server). cached / reusable measures the cache itself."""
        p = array.array("i", prompt).tobytes()
        best = 0
        for h in self.history:
            lo, hi = best, min(len(p), len(h)) // 4  # binary search on memcmp'd slices
            if p[:4 * lo] != h[:4 * lo]:
                continue
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if p[4 * lo:4 * mid] == h[4 * lo:4 * mid] else (lo, mid - 1)
            best = lo
        return max(0, min(best, len(prompt) - 1))  # (the engine always runs the last prompt token)

    def checkpoints(self, prompt, reusable):
        """Checkpoints of a prompt (docs/architecture.md §9): the end of the first message (the shared system prompt
        and tools), the starts of the last message and of the generation prompt (a retried request, or a
        client that rewrites the last turn), and where the prompt leaves the longest earlier sequence (a
        prefix shared inside a message), and after the last blank line of a final user message (a document followed
        by a question: the next question about it shares the document). The end of the generation is saved
        after it."""
        starts = [i for i, t in enumerate(prompt) if t == self.im_start]
        if self.user is None:  # (NemoChonk: the mark opens a user message, the generation prompt is the end)
            b = next((i + 1 for i in range(len(prompt) - 1, starts[-1], -1) if prompt[i] in self.breaks), 0) if starts else 0
            at = {*starts[:1], *starts[-1:], len(prompt), b, reusable} - {0}
            must = {*starts[:1], reusable} - {0}
        else:
            at, b = set(starts[1:2] + starts[-2:]), 0
            if len(starts) >= 2 and starts[-2] + 1 < len(prompt) and prompt[starts[-2] + 1] == self.user:
                # (positions are rounded down to 64 in the engine: the generation prompt's start can land past the end of
                # the document and miss a follow-up question that differs only after it)
                b = next((i + 1 for i in range(starts[-1] - 1, starts[-2], -1) if prompt[i] in self.breaks), 0)
                g = starts[-1] // 64 * 64
                if b and b // 64 * 64 < g:
                    if g - b // 64 * 64 <= 64:  # (one block apart: a chunk of 64 tokens would take the decode GEMMs)
                        at.discard(starts[-1])
                    at.add(b)
            if reusable > 0:
                at.add(reusable)
            must = set(starts[1:2]) | ({reusable} if reusable > 0 else set())
        if self.ckpt_min_gap > 0 and len(at) > 1:
            # (QJET_CKPT_MIN_GAP: fewer checkpoints near the prompt's end. A document's end keeps its own: a retried
            # prompt then runs the few tokens after it again, where another question would run the whole document.)
            if b:
                at = {p for p in at if p in must or not 0 < p - b < self.ckpt_min_gap}
            kept = sorted(must | {max(at)})
            for pos in sorted(at - set(kept), reverse=True):
                if all(abs(pos - k) >= self.ckpt_min_gap for k in kept):
                    kept.append(pos)
            return sorted(kept)
        return sorted(at)

    # ------------------------------------------------------------ scheduling

    def run(self):
        self.send("ready", {"max_tokens": self.engine.max_tokens, "max_seqs": self.engine_seqs, "spec": self.spec,
                            "vision": self.engine.has_vision})
        self.send("memory", self.engine.memory_report())
        self.send("config", self.settings(), None)
        log(f"{self.engine_seqs} sequences at once (target {self.max_seqs}, KV admission {'on' if self.admit_kv else 'off'}, "
            f"min {self.min_tps:g} tok/s per request), decode share {self.share}, quantum {self.quantum * 1000:.0f} ms, "
            f"{'speculative decoding (' + str(self.engine.spec_block) + '-row blocks)' if self.spec else 'no speculative decoding'}, "
            f"{'batched decode steps' if self.batch else 'decode in turns'}"
            f"{f', ckpt_min_gap {self.ckpt_min_gap}' if self.ckpt_min_gap else ''}")
        self.warm()
        while True:
            self.poll(block=not self.alive and not self.waiting)
            if not self.waiting or self.held_until[0] is not self.waiting[0]:
                self.blocked = None
            while self.waiting and len(self.alive) < self.max_seqs and self.admit(self.waiting[0]):
                self.alive.append(self.waiting.popleft())
            job = self.pick()
            if job:
                self.guarded(*job)
            # (stats also once more when the work is done, and after each idle wait)
            self.report(force=not (self.alive or self.waiting))

    def warm(self):
        """The first calls after a load pay for one-time set-up (kernels, clocks: 0.1 to 0.2 s): paid here, after "ready",
        by a short and a longer made-up prompt with a few steps each."""
        e = self.engine
        for n in (24, min(1100, self.info["prefill_chunk"], e.max_tokens - 64)):
            e.reset()
            ids = list(range(1000, 1000 + n))
            if self.use_spec_api:
                e.spec_begin(ids, max_new=32, ignore_eos=True)
                for _ in range(4):
                    e.spec_step()
            else:
                tok = e.forward_sample(ids)
                for _ in range(4):
                    tok = e.forward_sample([tok])
        e.reset()

    def report(self, force=False):
        """Metrics and admission settings every 2 s, stats snapshots every STATS_INTERVAL (also from inside a
        long decode turn: one request alone decodes until it ends or a message arrives)."""
        now = time.time()
        if now - self.last_metrics > 2.0:
            self.send("metrics", self.metrics())
            self.send("config", self.settings(), None)
        if force or now - self.last_stats > STATS_INTERVAL:
            self.send("stats", self.stats())

    def can_prefill(self, s):
        o = s.share_with
        if not s.started and o is not None and not o.dead and o.phase == PREFILL and not (o.started and o.fed >= s.share_len):
            return False
        # Image embeddings of a request live in one shared pinned table until its prompt has run, so only one
        # request with images may be part-way through its prompt.
        if s.images and not s.started:
            return not any(o.images and o.started and o.phase == PREFILL for o in self.alive)
        return True

    def pick(self):
        prefills = [s for s in self.alive if s.phase == PREFILL and self.can_prefill(s)]
        decodes = [s for s in self.alive if s.phase == DECODE]
        if not prefills:
            self.credit = 0.0
        if prefills and (not decodes or self.credit <= 0):
            now = time.time()  # (shortest rest first, aged: a long prompt overtakes after about rest / PREFILL_AGING s)
            return ("prefill", min(prefills, key=lambda s: (s.rest() - PREFILL_AGING * (now - s.arrival), s.arrival)))
        if self.batch and len(decodes) >= 2:
            # By parking area, the running one last: the engine's batched CUDA graphs are captured per lane order, and a
            # request that takes the place of a finished one then finds them again (by age every lane would move up).
            # (more than a step takes, e.g. 16 requests with DFlash 2: those that waited longest)
            if len(decodes) > self.engine.max_lanes:
                decodes = sorted(decodes, key=lambda s: s.last_run)[:self.engine.max_lanes]
            return ("batch", sorted(decodes, key=lambda s: (s.area is None, s.area or 0)))
        if decodes:
            return ("decode", min(decodes, key=lambda s: s.last_run))
        return None

    def guarded(self, kind, s):
        """Runs a turn; KV pool full: preempts another request and retries; engine errors end the request."""
        t0 = time.time()
        try:
            return self._guarded(kind, s)
        finally:
            self.m["q27:engine_busy_seconds_total"] += time.time() - t0

    def _guarded(self, kind, s):
        while True:
            if kind == "batch":  # (s: the decoding requests; a retry after a preemption keeps the rest)
                s = [o for o in s if o.phase == DECODE and not o.dead]
                if len(s) < 2:
                    if not s:
                        return None
                    kind, s = "decode", s[0]
            try:
                if kind == "batch":
                    return self.batch_turn(s)
                return self.prefill_turn(s) if kind == "prefill" else self.decode_turn(s)
            except self.KvFull:
                if kind != "batch" and s.started and s is self.cur:
                    s.fed = self.engine.pos  # (a prompt may have run part of the way)
                # The latest request gives way, also when it is the one that ran out: suspending an earlier
                # one instead lets the two take turns suspending each other (P7-14).
                started = [o for o in self.alive if o.started and not o.dead]
                victim = max(started, key=lambda o: o.arrival, default=None)
                if victim is None or (kind != "batch" and started == [s]):
                    log(f"{s.rid}: the KV pool cannot hold it ({self.engine.pos} tokens)")
                    self.finish(s, "length")
                    return None
                self.suspend(victim)
                if victim is s:
                    return None
            except ImageError as e:  # (an image the server could read the size of but not decode)
                log(f"{s.rid}: {e}")
                self.send("error", s.rid, str(e), 400)
                self.finish(s, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None
            except self.EngineError as e:  # (any other error, a CUDA one: the engine is unusable, the process ends)
                msg = str(e)
                for o in s if kind == "batch" else [s]:
                    log(f"{o.rid}: {msg}")
                    self.send("event", o.rid, "error", msg)
                    self.send("error", o.rid, msg)
                    self.finish(o, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None

    @property
    def use_spec_api(self):
        """Steps through spec_begin / spec_step: with a drafter, or batched steps without one (D = 0 lanes)."""
        return self.spec or self.batch

    def load(self, s):
        """Makes s the engine's running sequence (parks the running one, if it is still alive)."""
        if self.cur is s:
            return
        cur = self.cur
        t0 = time.time()
        if cur is not None and not cur.dead and cur.started:
            if s.area is not None:
                a = s.area
                self.engine.seq_swap(a)
                cur.area, s.area = a, None
            else:
                cur.area = self.engine.seq_park()
            self.m["q27:sequence_switches_total"] += 1
            self.m["q27:switch_seconds_total"] += time.time() - t0
        elif s.area is not None:
            self.engine.seq_unpark(s.area)
            s.area = None
        self.cur = s
        if not s.started:
            self.begin(s)

    def begin(self, s):
        """prefix_begin: restores the deepest cached prefix (the engine's state is reset first)."""
        self.cur = None  # (prefix_begin drops whatever the engine held)
        cached = self.engine.prefix_begin(s.eng_ids, at=s.at, spec=self.spec)
        self.cur = s
        s.started, s.fed = True, cached
        if s.cached is None:
            s.cached, s.begun = cached, time.time()
            self.m["q27:prompt_tokens_total"] += len(s.prompt)
            self.m["q27:cached_tokens_total"] += cached
            self.m["q27:reusable_tokens_total"] += s.reusable
            log(f"{s.rid}: prompt {len(s.prompt)} tokens, cached {cached} of {s.reusable} reusable, "
                f"waited {time.time() - s.arrival:.2f} s, checkpoints at {s.at}")
            self.send("start", s.rid, {"cached": cached})
        else:  # (after a preemption or a forced output)
            log(f"{s.rid}: resumed at {len(s.eng_ids)} tokens, {cached} restored from the prefix cache")
        if s.images:
            spans = s.images[0]
            self.engine.mm_set(spans)
            s.mm_rows, s.mm_frames = {}, {}  # (the engine has no embeddings yet: mm_ready encodes them)
            past = [gh * gw for start, gh, gw in spans if start + gh * gw > cached]
            log(f"{s.rid}: images {len(spans)} ({sum(gh * gw for _, gh, gw in spans)} tokens), "
                f"{len(past)} ({sum(past)} tokens) past the restored prefix")

    def pixels(self, s, key, g=0):
        """The pixels of image `key`, or the frames of video ("video", k) from its pair g on: prefetched, or decoded
        now."""
        t1, f = time.time(), s.decoding.pop(key, None)
        loan, lost = -1, False
        try:
            if f is not None and f.first_pair <= g:  # (prefetched from its first pair past the prefix)
                out = f.result()
                return out[2 * (g - f.first_pair):] if isinstance(key, tuple) else out
            if f is not None:  # (the cache restored less than the prefetch expected: earlier pairs too)
                f.cancel()
            sessions, loan = self.lend(s, key, g)
            return self.decode(s, key, sessions, g)
        except Exception as e:  # noqa: BLE001 - any decoder error is the client's, but a lost CUDA context
            if getattr(e, "device_lost", False):  # (videoproc.DeviceLost: the process ends, the server's 503)
                lost = True
                raise
            raise ImageError(f"cannot decode {'video' if isinstance(key, tuple) else 'image'}: {e}") from e
        finally:
            if not lost:  # (on a dead context the return would fail and hide the decode's error)
                if loan >= 0:
                    self.engine.kv_unlend(loan)
                self.unlend()
            s.mm_waited += time.time() - t1

    def mm_ready(self, s, lo, hi):
        """Makes the embeddings of the images and video pairs at positions lo .. hi - 1 (what the next prefill call
        may run) ready in the engine's image table: places and encodes those not in it, reusing the rows of images
        before lo, which the prompt has passed. The table (IMAGE_TOKENS rows) then only needs to hold the images
        near one prefill call, so a request may hold any number of images; an image the prompt passes again (a
        cache miss: a new prefix_begin) is encoded again."""
        spans, srcs, _ = s.images
        table = self.info["image_tokens"]
        size = [gh * gw for _, gh, gw in spans]
        need = [i for i, (start, _, _) in enumerate(spans) if start < hi and start + size[i] > lo]
        for k in list(s.mm_frames):  # (the frames of a video the prompt has passed)
            if all(spans[i][0] + size[i] <= lo for i in range(len(spans)) if srcs[i][0] == "video" and srcs[i][1] == k):
                del s.mm_frames[k]
        new = [i for i in need if i not in s.mm_rows]
        if not new:
            return
        if sum(size[i] for i in need) > table:
            raise ImageError(f"the images near positions {lo}..{hi} take {sum(size[i] for i in need)} tokens, "
                             f"more than IMAGE_TOKENS ({table}; the server's setting)")

        def units(idx):
            """Images to encode together: an image alone, a video's consecutive pairs."""
            out = []
            for i in idx:
                if out and srcs[i][0] == "video" and out[-1][-1] == i - 1 and srcs[i - 1][0] == "video" \
                        and srcs[i - 1][1] == srcs[i][1]:
                    out[-1].append(i)
                else:
                    out.append([i])
            return out

        def place(groups, used):
            """First fit of each group's rows between the `used` (start, end) rows; None when one does not fit."""
            used, out = sorted(used), []
            for u in groups:
                n, row = sum(size[i] for i in u), 0
                for a, b in used:
                    if row + n <= a:
                        break
                    row = max(row, b)
                if row + n > table:
                    return None
                used = sorted(used + [(row, row + n)])
                out.append((u, row))
            return out

        keep = {i: r for i, r in s.mm_rows.items() if i in need}
        plan = place(units(new), [(r, r + size[i]) for i, r in keep.items()])
        if plan is None:  # (no gap large enough between the kept images: all of them again from row 0)
            keep, plan = {}, place(units(need), [])
        s.mm_rows = dict(keep)
        t0, waited0, rows = time.time(), s.mm_waited, 0
        for u, row in plan:
            self.engine.mm_place(u[0], len(u), row)
            src = srcs[u[0]]
            if src[0] == "image":
                px = self.pixels(s, u[0])
                if self.info["image_input"] == "image":  # (as it is, with its size: the engine resizes it)
                    self.engine.mm_encode_image(u[0], *px, src[3])
                else:
                    self.engine.mm_encode_rgb(u[0], px, src[3])
            else:  # (a video's pairs: the frames are decoded once, from the first pair the prompt runs)
                k, g = src[1], src[2]
                first, frames = s.mm_frames.get(k, (None, None))
                if frames is None or g < first or 2 * (g - first + len(u)) > len(frames):
                    first, frames = g, self.pixels(s, ("video", k), g)
                    s.mm_frames[k] = (first, frames)
                self.engine.mm_encode_frames(u[0], frames[2 * (g - first):2 * (g - first + len(u))], src[3])
            for i in u:
                s.mm_rows[i], row = row, row + size[i]
                rows += size[i]
        log(f"{s.rid}: images at {lo}..{hi}: encoded {sum(len(u) for u, _ in plan)} ({rows} tokens) in "
            f"{time.time() - t0:.3f} s ({s.mm_waited - waited0:.3f} s decoding or waiting for it)")

    def prefill_turn(self, s):
        self.load(s)
        t0, fed0 = time.time(), s.fed
        rest = s.eng_ids[s.fed:]
        # (the turn's time includes the vision tower: the engine runs the chunks asynchronously, and the encode waits
        # for the previous chunk, so the two cannot be told apart without another synchronization)
        shared = s.images or any(o is not s for o in self.alive)
        chunk = self.info["prefill_shared" if shared else "prefill_chunk"]
        if s.images:  # (Engine.prefill runs whole chunks up to the budget: under two chunks)
            self.mm_ready(s, s.fed, s.fed + (len(rest) if len(rest) <= chunk else min(len(rest), 2 * chunk)))
        if len(rest) > chunk:
            s.fed += self.engine.prefill(rest, chunk, spec=self.spec)
        else:
            left, s.stop_at = s.max_new - len(s.out), None
            end = s.think_end()
            if end is not None and end - len(s.out) < left:
                left, s.stop_at = max(1, end - len(s.out)), end
            if s.presence or s.frequency:
                self.engine.penalty_init(s.out)  # (after a preemption the earlier output counts too)
            if s.biased:  # (min_tokens: output token j is at position len(prompt) + j)
                self.engine.bias_set(s.bias, len(s.prompt) + s.min_tokens if s.min_tokens > len(s.out) else 0)
            extra = dict(min_p=s.min_p, presence=s.presence, frequency=s.frequency, logprobs=s.logprobs,
                         masked=s.gm is not None, biased=s.biased)
            # A step ends at the end of the reasoning when a forced output or a grammar follows it, so the engine holds
            # no tokens past it (sampled without the forced tokens, or the masks).
            until = s.force[0] if s.force is not None else s.grammar_after[-1] if s.matcher is not None and s.gm is None \
                else None
            if s.gm is not None:
                write_mask(self.engine, s.gm, 0)
            if self.use_spec_api:
                tok = self.engine.spec_begin(rest, s.temperature, s.top_k, s.top_p, seed=s.seed, max_new=left,
                                             until=until, ignore_eos=s.ignore_eos, **extra)
            else:
                tok = self.engine.forward_sample(rest, s.temperature, s.top_k, s.top_p, s.seed, **extra)
            s.fed = len(s.eng_ids)
            s.phase = DECODE
            if s.images:  # (the pixels are not kept: a suspended request that needs them decodes again)
                self.drop_decoding(s)
                s.mm_rows, s.mm_frames = {}, {}
            if s.first_token is None:
                s.first_token = time.time()
        fed = s.fed  # (a forced output in the emit starts the request again: s.fed is 0 after it)
        if s.phase == DECODE:
            self.emit(s, [tok], self.engine.logprobs() if s.logprobs >= 0 else None)
        dt = time.time() - t0
        s.last_run = time.time()
        s.prefill_s += dt
        s.computed += fed - fed0
        if s.phase == DECODE and not s.dead:
            # The server answers a request its stop string ends with this and its own count of the steps after
            # it, rather than wait for "done", which follows the cancel only after the engine's next step.
            self.send("prefilled", s.rid, {"ttft": s.first_token - s.arrival, "prefill_s": s.prefill_s,
                                           "computed_tokens": s.computed, "drafted": s.drafted,
                                           "draft_accepted": s.draft_accepted})
        self.m["q27:prefill_tokens_total"] += fed - fed0
        if any(o.phase == DECODE for o in self.alive if o is not s):
            self.credit += self.share * dt

    def decode_turn(self, s):
        self.load(s)
        t0 = time.time()
        others = sum(1 for o in self.alive if o is not s) > 0
        has_prefill = any(o.phase == PREFILL for o in self.alive)
        turn = min(self.quantum, max(self.credit, 0.0)) if has_prefill else self.quantum
        step, n0 = 0.0, len(s.out)
        while not s.dead and s.phase == DECODE:  # (a forced output makes it a prefill again)
            now = time.time()
            last = (others and now + step >= t0 + turn) or self.conn.poll(0) or bool(self.returns)
            ts = time.time()
            if self.use_spec_api:
                if s.gm is not None:
                    write_masks(self.engine, s.gm, self.engine.spec_draft(), 0, self.eos)
                toks = self.engine.spec_step(ahead=not last)
                self.m["q27:spec_verify_calls_total"] += 1
                if self.spec:
                    self.count_draft(s, toks, self.engine.last_step_block - 1)
            else:
                if s.gm is not None:
                    write_mask(self.engine, s.gm, 0)
                toks = [self.engine.forward_sample([s.out[-1]], s.temperature, s.top_k, s.top_p, s.seed,
                                                   min_p=s.min_p, presence=s.presence, frequency=s.frequency,
                                                   logprobs=s.logprobs, masked=s.gm is not None,
                                                   biased=s.biased)]
            step = max(step * 0.8, time.time() - ts)
            s.steps += 1
            self.emit(s, toks, self.engine.logprobs() if s.logprobs >= 0 else None)
            if last:
                break
            self.report()
        dt = time.time() - t0
        s.last_run = time.time()
        s.decode_s += dt
        if not others and self.use_spec_api:
            self.measure(1, len(s.out) - n0, dt)
        if has_prefill:
            self.credit -= dt

    def batch_turn(self, seqs):
        """Batched speculative steps of the decoding requests (each one parked or the running one) until the
        turn ends, a request finishes, or a message arrives."""
        t0 = time.time()
        has_prefill = any(o.phase == PREFILL for o in self.alive)
        turn = min(self.quantum, max(self.credit, 0.0)) if has_prefill else self.quantum
        lanes = [None if s is self.cur else s.area for s in seqs]
        n0 = sum(len(s.out) for s in seqs)
        while True:
            if any(s.gm is not None for s in seqs):  # (structured output: drafted, masked by the grammars, verified)
                for z, (s, chain) in enumerate(zip(seqs, self.engine.spec_draft_lanes(lanes))):
                    if s.gm is not None:
                        write_masks(self.engine, s.gm, chain, 16 * z, self.eos)
            new = self.engine.spec_step_lanes(lanes)
            self.m["q27:spec_verify_calls_total"] += len(seqs)
            self.m["q27:batched_steps_total"] += 1
            blocks = [max(1, self.engine.last_lane_block(z)) - 1 for z in range(len(seqs))] if self.spec else None
            lps = [self.engine.logprobs(z) if s.logprobs >= 0 else None for z, s in enumerate(seqs)]
            for z, (s, toks) in enumerate(zip(seqs, new)):
                s.steps += 1
                if self.spec:
                    self.count_draft(s, toks, blocks[z])
                self.emit(s, toks, lps[z])
            if (any(s.dead or s.phase != DECODE for s in seqs) or time.time() >= t0 + turn or self.conn.poll(0)
                    or self.returns):
                break
        dt = time.time() - t0
        self.measure(len(seqs), sum(len(s.out) for s in seqs) - n0, dt)
        for s in seqs:
            s.last_run = time.time()
            s.decode_s += dt
        if has_prefill:
            self.credit -= dt

    def count_draft(self, s, toks, drafted):
        """A verify step's tokens are the accepted drafts and the bonus token. The server gets the counts so far too
        (the timings of a request a stop string ends before the engine reports it)."""
        if not self.info["counts_drafts"]:
            return
        s.drafted += drafted
        s.draft_accepted += len(toks) - 1
        self.send("drafts", s.rid, s.drafted, s.draft_accepted)

    def emit(self, s, toks, logprobs=None):
        """Tokens of a step: stops at EOS and at max_new, and at the token a forced output follows (force; at EOS that
        token is forced too); the rest goes
        to the server (with their logprobs, when the request asked for them), after forced tokens not sent yet.
        Structured output: the tokens go through the grammar; at the end of the reasoning it starts to apply, and the
        rest of that step (sampled without the masks) stays only as far as the grammar allows it."""
        out, finish, force, began, cut = [], None, None, False, False
        for t in toks:
            if s.gm is not None and not allows(s.gm, t, self.eos):
                cut = True  # (only right after the grammar began: masked steps output what it allows)
                break
            if t in self.eos and not s.ignore_eos:
                if s.force is not None:  # (it ends before the reasoning does: the reasoning is closed for the forced call)
                    force = [s.force[0], *s.force[1]]
                    break
                finish = "stop"
                break
            out.append(t)
            if s.gm is not None:
                s.gm.consume_token(t)
            if len(s.out) + len(out) >= s.max_new:
                finish = "length"
                break
            if s.force is not None and t == s.force[0]:
                force = s.force[1]
                break
            if s.matcher is not None and s.gm is None and t == s.grammar_after[0]:
                s.grammar_after = s.grammar_after[1:]
                if not s.grammar_after:
                    s.gm, began = s.matcher, True
        if out:
            s.out += out
            self.m["q27:generation_tokens_total"] += len(out)
        if out or s.unsent:
            self.send_toks(s, out, logprobs)
        if finish:
            self.finish(s, finish)
        elif force is not None:
            self.force_output(s, force)
        elif cut:
            # The engine holds tokens past the grammar's: s runs its prompt + output again from the prefix cache.
            self.m["q27:grammar_restarts_total"] += 1
            self.restart(s)
            s.est_cached = len(s.prompt) - 1
        elif s.stop_at is not None and len(s.out) >= s.stop_at:
            self.close_reasoning(s)
        elif began and self.use_spec_api:
            self.engine.spec_set_masked(None if s is self.cur else s.area)

    def send_toks(self, s, out, logprobs=None):
        """Sends output tokens, after the forced ones not sent yet (their logprob: 0, no top entries)."""
        forced, s.unsent = s.unsent, []
        if s.logprobs < 0:
            self.send("tok", s.rid, forced + out)
        else:
            self.send("tok", s.rid, forced + out, [(0.0, [])] * len(forced) + list((logprobs or [])[:len(out)]))

    def close_reasoning(self, s):
        """The output is where the thinking budget ends, and the engine stopped there: a reasoning still open is closed,
        and in any case s goes on from its own checkpoint, without that limit."""
        if s.think_end() is None:
            self.restart(s)
            s.est_cached = len(s.eng_ids) - 1
            return
        masked, ids = s.gm is not None, s.closing()
        if masked:
            for t in ids:
                s.gm.consume_token(t)
        elif s.matcher is not None and not s.grammar_after:
            s.gm = s.matcher
        self.m["q27:thinking_budget_closed_total"] += 1
        self.force_output(s, ids)

    def force_output(self, s, ids):
        """The output continues with ids (the forced start of a tool call after the reasoning, tool_choice): s's state
        becomes a prefix cache checkpoint and s runs its prompt + output + ids from the deepest one (its own if the
        tokens committed past the reasoning's end are ids', else the start of the generation prompt: the reasoning
        is computed again)."""
        s.force = None
        ids = list(ids[:s.max_new - len(s.out)])
        s.out += ids
        s.unsent += ids
        self.m["q27:forced_outputs_total"] += 1
        if len(s.out) >= s.max_new:
            self.send_toks(s, [])
            self.finish(s, "length")
            return
        self.restart(s)
        s.est_cached = len(s.eng_ids) - len(ids)  # (prompt + output up to the reasoning's end: its own checkpoint)

    def suspend(self, v):
        """Preemption (KV pool full): v's state becomes a prefix cache checkpoint and its pages go back; it
        waits at the head of the queue (the admission lets it in again) as a prompt of its prompt + output."""
        saved = len(v.eng_ids) if v.phase == DECODE else v.fed
        log(f"{v.rid}: preempted at {saved} tokens (KV pool full)")
        self.send("event", v.rid, "preempt", f"preempted at {saved} tokens (KV pool full)")
        self.restart(v)
        v.est_cached = min(saved, len(v.eng_ids) - 1)  # (the checkpoint it resumes from)
        v.preempted += 1
        self.m["q27:preemptions_total"] += 1
        self.alive.remove(v)
        self.waiting.appendleft(v)
        v.held = False

    def restart(self, v):
        """v's state becomes a prefix cache checkpoint and leaves the engine; v runs again as a prompt of its prompt +
        output (prefix_begin restores the deepest checkpoint of that)."""
        if v is self.cur:
            self.engine.checkpoint()
            self.engine.reset()
            self.cur = None
        elif v.area is not None:
            self.engine.seq_suspend(v.area)
            v.area = None
        v.eng_ids = v.prompt + v.out  # (ids_bytes follows the new length)
        v.started, v.fed, v.phase = False, 0, PREFILL

    def finish(self, s, reason, save=True, notify=True):
        if s.dead:
            return
        s.dead = True
        self.drop_decoding(s)
        s.mm_rows, s.mm_frames = {}, {}
        if s in self.alive:
            self.alive.remove(s)
        self.by_id.pop(s.rid, None)
        # The end of the generation: the next turn resumes here when it re-renders this output as is (a parked
        # request, e.g. one of a batched step, is saved from its parking area).
        end = save and reason in ("stop", "length")
        if s.area is not None:
            (self.engine.seq_suspend if end else self.engine.seq_drop)(s.area)
            s.area = None
        elif s is self.cur:
            if end:
                self.engine.checkpoint()
            if not end or self.alive or self.waiting:
                self.engine.reset()
                self.cur = None
        if s.started or s.out:
            self.history.append(array.array("i", s.prompt + s.out).tobytes())
        now = time.time()
        info = {"prompt_tokens": len(s.prompt), "completion_tokens": len(s.out), "cached_tokens": s.cached or 0,
                "ttft": (s.first_token - s.arrival) if s.first_token else None, "total": now - s.arrival,
                "preempted": s.preempted, "reusable_tokens": s.reusable, "computed_tokens": s.computed,
                "queued": (s.begun - s.arrival) if s.begun else None, "prefill_s": s.prefill_s,
                "decode_s": s.decode_s, "steps": s.steps, "drafted": s.drafted, "draft_accepted": s.draft_accepted}
        self.m[f'q27:requests_finished_total{{reason="{reason}"}}'] += 1
        if notify:
            self.send("done", s.rid, reason, dict(info, metrics=self.metrics()))
        if s.first_token and len(s.out) > 1:
            rate = (len(s.out) - 1) / max(now - s.first_token, 1e-6)
            log(f"{s.rid}: {reason}, {len(s.out)} tokens, ttft {info['ttft']:.2f} s, {rate:.1f} tok/s"
                + (f", preempted {s.preempted}x" if s.preempted else ""))

    def metrics(self):
        self.last_metrics = time.time()
        st = self.engine.cache_stats()
        out = dict(self.m)
        out.update({"q27:num_requests_running": len(self.alive), "q27:num_requests_waiting": len(self.waiting),
                    "q27:target_seqs": self.max_seqs, "q27:engine_seqs": self.engine_seqs,
                    'q27:admission_blocked{reason="kv"}': int(self.blocked == "kv"),
                    'q27:admission_blocked{reason="speed"}': int(self.blocked == "speed"),
                    "q27:kv_free_pages": st["free_pages"], "q27:kv_checkpoint_only_pages": st["checkpoint_only_pages"],
                    "q27:prefix_cache_checkpoints": st["checkpoints"], "q27:prefix_cache_evictions_total": st["evicted"],
                    "q27:kv_ram_pages": st.get("ram_pages", 0),
                    "q27:prefix_cache_to_ram_total": st.get("moved_to_ram", 0),
                    "q27:prefix_cache_from_ram_total": st.get("back_from_ram", 0)})
        return out


    def stats(self):
        """Snapshot for the stats UI: each request (where its context stands), the KV pool, device memory."""
        self.last_stats = now = time.time()
        st = self.engine.cache_stats()
        seqs = []
        for s in self.alive + list(self.waiting):
            if s.dead:
                continue
            state = "waiting" if s not in self.alive else ("running" if s is self.cur else
                                                          "parked" if s.area is not None else "admitted")
            seqs.append({"rid": s.rid, "state": state, "phase": s.phase, "prompt": len(s.prompt),
                         "cached": s.cached if s.cached is not None else s.est_cached,
                         "fed": min(s.fed, len(s.prompt)) if s.started else 0, "out": len(s.out),
                         "max_new": s.max_new, "computed": s.computed, "reusable": s.reusable,
                         "age": now - s.arrival, "queued": (s.begun or now) - s.arrival,
                         "ttft": (s.first_token - s.arrival) if s.first_token else None,
                         "decode_wall": (now - s.first_token) if s.first_token else 0.0,
                         "prefill_s": s.prefill_s, "decode_s": s.decode_s, "steps": s.steps,
                         "preempted": s.preempted, "held": s.held and s in self.waiting,
                         "images": sum(gh * gw for _, gh, gw in s.images[0]) if s.images else 0,
                         "marks": s.marks})
        return {"t": now, "seqs": seqs, "cache": st, "device": self.engine.device_memory(),
                "running": len(self.alive), "waiting": len(self.waiting), "blocked": self.blocked,
                "target_seqs": self.max_seqs, "busy_s": self.m["q27:engine_busy_seconds_total"],
                "generated": self.m["q27:generation_tokens_total"], "prefilled": self.m["q27:prefill_tokens_total"]}


def allows(m, t, eos):
    """Whether llguidance matcher m takes token t next (its validate_tokens does not count an end-of-sequence id)."""
    return m.is_accepting() if t in eos else m.validate_tokens([t]) == 1


def write_mask(engine, m, row):
    """Writes engine mask row `row`: what llguidance matcher m allows next."""
    addr, size = engine.mask_row(row)
    m.unsafe_compute_mask_ptr(addr, size)


def write_masks(engine, m, chain, row0, eos):
    """Grammar masks of a speculative step's verify rows row0 .. row0 + len(chain) - 1 (chain: their tokens, Engine.spec_draft; the
    first, the last output token, has been through matcher m): row i masks by what follows chain[1..i]. Rows past a
    drafted token the grammar does not allow, or an end-of-sequence id (eos), are left open: that token is rejected,
    or ends the step. (A matcher that consumed an end-of-sequence id does not roll back to the state before it.)"""
    k = m.validate_tokens(chain[1:])
    k = next((i for i, t in enumerate(chain[1:1 + k]) if t in eos), k)
    for i in range(len(chain)):
        addr, size = engine.mask_row(row0 + i)
        if i and i <= k:
            m.consume_token(chain[i])
        if i <= k:
            m.unsafe_compute_mask_ptr(addr, size)
        else:
            ctypes.memset(addr, 0xFF, size)
    if k:
        m.rollback(k)


def lcp_bytes(a, b):
    """Common prefix of two int32 byte strings, in tokens."""
    lo, hi = 0, min(len(a), len(b)) // 4
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if a[4 * lo:4 * mid] == b[4 * lo:4 * mid] else (lo, mid - 1)
    return lo


def refusal(error):
    """What to tell about a load that found too little memory (a new try helps only once some is free), or None for
    any other failure. Host RAM: what is short and what to do where the server runs (Windows, WSL2 or Linux)."""
    if "not enough VRAM" in error:
        return error
    import moe_plan

    where, hint = moe_plan.platform(), moe_plan.ram_hint()
    close = "close other programs" + (" in WSL2 (closing Windows programs does not help)" if where == "wsl" else "")
    if m := re.search(r"([^:]*) needs (\d+) MiB of pinned host memory; (\d+) MiB are available and QJET_RAM_RESERVE_GIB keeps (\d+)", error):
        what, (need, available, reserve) = m[1].strip(), (int(m[k]) / 1024 for k in (2, 3, 4))
        setting = re.search(r"\b[A-Z][A-Z0-9]*_[A-Z_]+\b|\bVISION\b", what)  # (what a setting asked for)
        less = f"lower or unset {setting[0]}" if setting else "choose a smaller quantization (GGUF), lower the context"
        return (f"not enough host RAM: {what} takes {need:.1f} GiB and {reserve:g} GiB stay free, {available:.1f} GiB are "
                f"available. What helps: {close}, {less}." + (f" {hint}." if hint else ""))
    if re.search(r"cudaHostAlloc.* failed: (out of memory|OS call failed)", error, re.S):  # (free, and still refused)
        limit = {"linux": "The driver could not lock more of the RAM: free some",
                 "windows": "Windows allows the GPU about half of the PC's RAM (Task Manager: Shared GPU memory)",
                 "wsl": "Windows allows the GPU, WSL2 included, about half of the PC's RAM (Task Manager: Shared GPU memory)"}[where]
        return (f"not enough host RAM for the GPU: pinning it failed. {limit}. What helps: {close}, choose settings that "
                "keep less in host RAM (a smaller quantization, a shorter context, a smaller prefix cache).")
    return None


def run(conn, cfg):
    """Process entry point (multiprocessing, spawn)."""
    sys.path.insert(0, cfg["engine_python"])
    try:
        Scheduler(conn, cfg).run()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 - report and exit; the server starts a new engine
        why = refusal(str(e))
        if not why:
            traceback.print_exc()
        try:
            conn.send(("refused", why) if why else ("fatal", traceback.format_exc(limit=3)))
        except OSError:
            pass
        os._exit(1)
