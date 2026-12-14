# forward-context-threadlocal.patch
# SM80 (170HX) prefill-lane port, patch 1/5
#
# Makes the module-global _forward_context thread-aware so the prefill lane
# can run a forward on a side thread while the main path runs another.
#
# Upstream reference: ReVolta (Leonccaa/ReVolta) ships
# use_thread_local_forward_context()/drop_thread_local_forward_context()
# natively. This fork (vllm 0.34.0rc1.dev897+g9c1d45c21) predates that.
#
# Mechanism: _forward_context becomes a ContextVar with a module-global
# fallback. Main-thread semantics are unchanged (same object visible, same
# override_forward_context nesting). A lane thread sets a thread-local token
# via use_thread_local_forward_context(); every reader in that thread then
# sees the lane's context, and the main thread's context is untouched.
#
# The batchsize-tracking globals (forward_start_time etc.) are left alone:
# they only matter when VLLM_LOG_BATCHSIZE_INTERVAL >= 0 (off in production),
# and a racing lane only skews stats, not results.
#
# Apply with: python3 apply_forward_context_patch.py   (idempotent; see below)
# This is a semantic patch applied by string replacement — anchors below are
# exact strings from vllm 0.34.0rc1.dev897+g9c1d45c21 forward_context.py.

ANCHORS = [
    # (old, new) applied in order; each must appear exactly once.
    (
        "from contextlib import contextmanager\nfrom dataclasses import dataclass, field\nfrom typing import Any\n",
        "from contextlib import contextmanager\nfrom contextvars import ContextVar\nfrom dataclasses import dataclass, field\nfrom typing import Any\n",
    ),    (
        "_forward_context: ForwardContext | None = None\n",
        '''# Thread-aware forward context (prefill-lane port). The main path keeps
# module-global semantics (one context per process); a lane thread sets its
# own via the ContextVar.
_forward_context_global: ForwardContext | None = None
_forward_context_var: ContextVar[ForwardContext | None] = ContextVar(
    "vllm_forward_context", default=None
)
_forward_context_in_lane: ContextVar[bool] = ContextVar(
    "vllm_forward_context_lane", default=False
)


def _forward_context_get() -> ForwardContext | None:
    if _forward_context_in_lane.get():
        return _forward_context_var.get()
    return _forward_context_global


def _forward_context_set(value: ForwardContext | None) -> None:
    if _forward_context_in_lane.get():
        _forward_context_var.set(value)
    else:
        global _forward_context_global
        _forward_context_global = value


@contextmanager
def use_thread_local_forward_context():
    """Give the calling thread its own forward context, empty at first.

    The prefill lane enters this before its first forward; readers in the
    thread then see lane contexts only, and the main thread's context is
    never touched. Drop it with drop_thread_local_forward_context().
    """
    token = _forward_context_in_lane.set(True)
    _forward_context_var.set(None)
    try:
        yield
    finally:
        _forward_context_in_lane.reset(token)
        _forward_context_var.set(None)


def drop_thread_local_forward_context() -> None:
    """Exit the thread-local mode (lane teardown; also clears the value)."""
    _forward_context_in_lane.set(False)
    _forward_context_var.set(None)
''',
    ),
    (
        '''    assert _forward_context is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context."
    )
    return _forward_context


def is_forward_context_available() -> bool:
    return _forward_context is not None''',
        '''    assert _forward_context_get() is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context."
    )
    return _forward_context_get()


def is_forward_context_available() -> bool:
    return _forward_context_get() is not None''',
    ),
    (
        '''    global _forward_context
    prev_context = _forward_context
    _forward_context = forward_context
    try:
        yield
    finally:
        _forward_context = prev_context''',
        '''    prev_context = _forward_context_get()
    _forward_context_set(forward_context)
    try:
        yield
    finally:
        _forward_context_set(prev_context)''',
    ),
]
