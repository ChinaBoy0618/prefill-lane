# moe_shared_patch_data.py
# SM80 (170HX) prefill-lane port, patch 9 (phase 4)
# MoE SharedInternalExperts cross-thread slot isolation.
#
# The shared-experts module keeps Python-side pending-output slots
# (self._output, plus the aux-stream event pairs) on the layer instance.
# Layer instances are shared between the main runner and the lane runner
# (load_model adopts the main model), so the lane thread's synchronous
# forward() raced the main thread's MULTI_STREAM_OVERLAPPED path on the
# same slot: `assert self._output[self._output_idx] is None` failed when a
# decode step had just parked its output there (observed as lane job
# "failed at chunk 2 of 12 ... AssertionError" on shared_experts.py:189,
# 8-round concurrency run -> R6 fail-stop).
#
# Fix: keep the pending-output slot per runner scope. Outside a lane the
# code behaves exactly as before (attribute on the instance); inside a lane
# the slot state lives in the RunnerScope's state dict (scoped_get /
# scoped_set), so the two threads park/clear disjoint slots. The aux-stream
# async path (maybe_forward_async / wait / output) is main-decode-only and
# stays on the instance; the lane's forward() never takes it.
#
# Anchors are exact strings from the container's vllm tree
# (0.34.0rc1.dev897+g9c1d45c21 + the fork's patches),
# vllm/model_executor/layers/fused_moe/runner/shared_experts.py.

ANCHORS = [
    # 1) forward(): the synchronous path both threads take. Read and write
    #    the pending slot through the scope helpers.
    (
        '''        assert self._output[self._output_idx] is None

        self._output[self._output_idx] = self._layer(shared_experts_input)

        assert self._output[self._output_idx] is not None''',
        '''        idx = self._output_idx
        # Pending-output slot per runner scope (prefill-lane port, phase 4):
        # the layer instance is shared with the lane runner; the lane's
        # synchronous forward() parks its output in the scope's own slot so
        # it can never race the main thread's instance slot (parked by the
        # async path or the main thread's synchronous forward).
        from vllm.v1.lane.scope import in_lane, scoped_get, scoped_set

        if in_lane():
            lane_output = scoped_get(self, "_lane_output", None)
            if lane_output is None:
                scoped_set(self, "_lane_output", [None, None])
                lane_output = scoped_get(self, "_lane_output")
            assert lane_output[idx] is None
            lane_output[idx] = self._layer(shared_experts_input)
            assert lane_output[idx] is not None
            return None
        assert self._output[idx] is None
        self._output[idx] = self._layer(shared_experts_input)
        assert self._output[idx] is not None''',
    ),
    # 2) output property: the consumer. The main thread consumes outputs it
    #    parked through maybe_forward_async (instance slot, unchanged); the
    #    lane thread consumes its own synchronous forward() result (scoped
    #    slot). The two threads never consume each other's outputs, so
    #    in_lane() picks the right slot pair.
    (
        '''    def output(self) -> torch.Tensor:
        assert self._output[self._output_idx] is not None
        output = self._output[self._output_idx]
        self._output[self._output_idx] = None
        return output''',
        '''    def output(self) -> torch.Tensor:
        # Scoped consume for the lane thread (prefill-lane port, phase 4):
        # see forward(). The main thread keeps the instance slot.
        from vllm.v1.lane.scope import in_lane, scoped_get, scoped_set

        idx = self._output_idx
        if in_lane():
            lane_output = scoped_get(self, "_lane_output", None)
            if lane_output is None:
                scoped_set(self, "_lane_output", [None, None])
                lane_output = scoped_get(self, "_lane_output")
            assert lane_output[idx] is not None
            output = lane_output[idx]
            lane_output[idx] = None
            return output
        assert self._output[idx] is not None
        output = self._output[idx]
        self._output[idx] = None
        return output''',
    ),
]
