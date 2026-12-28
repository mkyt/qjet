"""The responses the server keeps for the Responses API (previous_response_id, item_reference, GET and DELETE
/v1/responses/{id}): in memory only, the least recently used ones going beyond LIMIT bytes. A response holds its own
input and output and names the one before it, so the turns of a conversation are kept once."""

import collections
import json
import threading

LIMIT = 256 << 20  # bytes of JSON (images are in it as the client sent them)


class Response:
    def __init__(self, body, items, output, previous):
        self.body = body          # the response object as sent
        self.items = items        # its own input and output items
        self.output = output      # {id: item} of the items a client can refer to
        self.previous = previous  # the id of the response before it, or None
        self.size = len(json.dumps(body)) + len(json.dumps(items))


class Store:
    def __init__(self, limit=LIMIT):
        self.limit, self.size = limit, 0
        self.lock = threading.Lock()
        self.responses = collections.OrderedDict()  # least recently used first

    def _chain(self, rid):
        """The responses from the first one of the conversation to rid; ValueError when one is gone."""
        chain = []
        at = rid
        while at is not None:
            r = self.responses.get(at)
            if r is None:
                raise ValueError(f"previous response with id {rid!r} not found" + (
                    "" if at == rid else " (an earlier one of its conversation is gone)")
                    + ": the server keeps responses in memory, up to a limit and until it stops; send the whole input")
            chain.append((at, r))
            at = r.previous
        for k, _ in chain:  # (an earlier one is used later than those after it: a conversation goes from its end)
            self.responses.move_to_end(k)
        return [r for _, r in reversed(chain)]

    def input(self, given, previous=None):
        """(all the input items, the new ones) of a request: the previous response's conversation, then `given` (a
        string or a list) with its item references resolved. ValueError for an id that is not there."""
        new = [{"type": "message", "role": "user", "content": given}] if isinstance(given, str) else given
        with self.lock:
            before = [it for r in self._chain(previous) for it in r.items] if previous is not None else []
            if isinstance(new, list):
                new = [self._resolve(it, i) if isinstance(it, dict) and it.get("type") == "item_reference" else it
                       for i, it in enumerate(new)]
        return (before + new if isinstance(new, list) else new), new

    def _resolve(self, ref, i):
        for r in reversed(self.responses.values()):
            if (it := r.output.get(ref.get("id"))) is not None:
                return it
        raise ValueError(f"input.{i}: item {ref.get('id')!r} not found (the server keeps the output of stored responses "
                         "in memory, up to a limit and until it stops): send the item itself")

    def add(self, body, new, previous=None):
        """Keeps a finished response whose request had the input items `new`."""
        output = body["output"]
        r = Response(body, list(new) + output, {it["id"]: it for it in output}, previous)
        with self.lock:
            self.responses[body["id"]] = r
            self.size += r.size
            try:
                self._chain(body["id"])
            except ValueError:  # (one before it went while it ran)
                pass
            while self.size > self.limit and self.responses:
                self.size -= self.responses.popitem(last=False)[1].size

    def get(self, rid):
        with self.lock:
            r = self.responses.get(rid)
            return r and r.body

    def delete(self, rid):
        with self.lock:
            r = self.responses.pop(rid, None)
            self.size -= r.size if r else 0
            return r is not None
