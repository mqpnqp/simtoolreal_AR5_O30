"""Verify native calls by observing the next line after each unwrapped Gym call."""
import functools
import inspect
import linecache
import sys

AGGREGATE_FLAGS = dict(force_native_aggregate=True, allow_probe_aggregate_bypass=False,
                       require_begin_end_aggregate=True)

def verify_native_creation(task_class, gym_type):
    original = task_class._create_envs
    source = inspect.getsourcefile(original)
    assert source is not None and original.__name__ == "_create_envs"

    @functools.wraps(original)
    def create(self, *args, **kwargs):
        native = self.gym
        assert type(native) is gym_type and "probe_aggregate" not in sys.modules
        counts = dict(begin_aggregate=0, end_aggregate=0)
        pending = None

        def trace_lines(frame, event, arg):
            nonlocal pending
            if event in ("line", "return") and pending is not None:
                counts[pending] += 1
                pending = None
            if event == "line":
                text = linecache.getline(source, frame.f_lineno)
                for name in counts:
                    if f"self.gym.{name}(" in text:
                        assert self.gym is native and type(self.gym) is gym_type
                        if name == "begin_aggregate":
                            assert text.strip().endswith(", True)")
                            if counts[name] == 0:
                                print("FIRST_NATIVE_BEGIN", frame.f_locals["max_agg_bodies"],
                                      frame.f_locals["max_agg_shapes"], flush=True)
                        pending = name
            if event == "exception":
                pending = None
            return trace_lines

        def trace_entry(frame, event, arg):
            if event == "call" and frame.f_code is original.__code__:
                return trace_lines

        assert sys.gettrace() is None
        sys.settrace(trace_entry)
        try:
            result = original(self, *args, **kwargs)
        finally:
            sys.settrace(None)
        assert counts["begin_aggregate"] == counts["end_aggregate"] == self.num_envs, counts
        assert self.gym is native and "probe_aggregate" not in sys.modules
        self.native_aggregate_readback = dict(begin_calls=counts["begin_aggregate"],
            end_calls=counts["end_aggregate"], self_collision=True, gym_proxy=False)
        print("NATIVE_AGGREGATION_PASS", self.native_aggregate_readback, flush=True)
        return result
    task_class._create_envs = create
