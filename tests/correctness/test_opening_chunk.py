"""OPEN-CHUNK on the real vLLM RequestState (CPU): each token's text exactly once, finish always flushed, opening chunk
of 7-8 tokens, stock path afterwards. Runs inside the image (vLLM 0.34) or any environment with vLLM installed."""
import pytest

pytest.importorskip("vllm")
from vllm.sampling_params import RequestOutputKind  # noqa: E402
from vllm.v1.engine import FinishReason  # noqa: E402
from vllm.v1.engine.output_processor import RequestState  # noqa: E402

from hermes.engine import initial_chunk  # noqa: E402


class Detok:
    """Delta text bookkeeping of vLLM's BaseIncrementalDetokenizer (get_next_output_text, delta=True)."""

    def __init__(self):
        self.output_token_ids, self.text, self.offset = [], "", 0

    def num_output_tokens(self):
        return len(self.output_token_ids)

    def add(self, tok):
        self.output_token_ids.append(tok)
        self.text += f"<{tok}>"

    def delta(self):
        out, self.offset = self.text[self.offset:], len(self.text)
        return out


class State:
    def __init__(self, kind=RequestOutputKind.DELTA, interval=1):
        self.output_kind, self.stream_interval, self.streaming_input = kind, interval, False
        self.detokenizer, self.parent_req = Detok(), None


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    def stock(state, token_ids, pooling, reason, stop, kv=None, ec=None, error=None):
        return list(token_ids), state.detokenizer.delta(), reason
    monkeypatch.setattr(RequestState, "make_request_output", stock)
    initial_chunk.install(lambda *a: None)
    yield


def run(steps, finish, state=None):
    """steps: tokens added per engine step (1 or 2 with k = 1 n-gram); returns the emitted outputs."""
    st = state or State()
    outs, tok = [], 0
    for n in steps:
        new = []
        for _ in range(n):
            st.detokenizer.add(tok)
            new.append(tok)
            tok += 1
        r = RequestState.make_request_output(st, new, None, None, None, None, None)
        if r is not None:
            outs.append(r)
    outs.append(RequestState.make_request_output(st, [], None, finish, None, None, None))
    return outs, tok


@pytest.mark.parametrize("steps", [[], [1], [1, 1, 1, 1], [1] * 6, [1] * 7, [1] * 8, [1] * 30, [2] * 10, [1, 2, 2, 2, 1],
                                   [2, 2, 2, 1, 2], [1, 1, 2, 2, 1, 2, 2], [2] * 3])
@pytest.mark.parametrize("finish", [FinishReason.STOP, FinishReason.LENGTH, FinishReason.ABORT])
def test_every_token_once_text_once_finish_flushed(steps, finish):
    outs, total = run(steps, finish)
    ids = [t for o in outs for t in o[0]]
    text = "".join(o[1] for o in outs)
    assert ids == list(range(total))
    assert text == "".join(f"<{t}>" for t in range(total))
    assert outs[-1][2] == finish
    # the opening chunk holds 7-8 tokens, or everything when the answer ended earlier
    first = outs[0][0]
    if total >= 7:
        assert 7 <= len(first) <= 8
    else:
        assert len(outs) == 1 and len(first) == total
    # after the opening chunk the stock path emits every step (no further holding)
    emitted_steps = len(outs) - 1
    held = 0
    acc = 0
    for n in steps:
        acc += n
        if acc < 7:
            held += 1
    assert emitted_steps == len(steps) - held


def test_other_paths_untouched():
    for st in (State(kind=RequestOutputKind.FINAL_ONLY), State(interval=4)):
        st.detokenizer.add(0)
        r = RequestState.make_request_output(st, [0], None, None, None, None, None)
        assert r == ([0], "<0>", None)


def test_error_flushes():
    st = State()
    st.detokenizer.add(0)
    r = RequestState.make_request_output(st, [0], None, None, None, None, None, error=object())
    assert r == ([0], "<0>", None)
