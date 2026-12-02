"""Minimal in-process stand-in for rclpy + message packages (TEST ONLY).

Lets the real node code run end-to-end on a machine without ROS 2:
topics are delivered synchronously, timers run in a background thread,
action servers execute in worker threads (like a MultiThreadedExecutor).
This is not a ROS implementation; it only mirrors the API surface the nodes use.
"""
from __future__ import annotations

import threading
import time
import types

LIST_FIELDS = {"joint_names", "points", "positions", "velocities",
               "accelerations", "markers", "controls", "joint_solution"}
NUM_FIELDS = {"x", "y", "z", "w", "sec", "nanosec", "a", "g", "b", "id", "type", "action", "height", "width",
              "step", "is_bigendian", "error_code", "progress", "speed_scale", "planning_time",
              "execution_time"}
STR_FIELDS = {"frame_id", "ns", "encoding", "child_frame_id", "stage", "message", "error_string",
              "distortion_model", "data_str"}
BOOL_FIELDS = {"success", "use_detection", "use_default_place", "cartesian", "accepted"}


class Msg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in LIST_FIELDS or name in getattr(type(self), "_lists", ()):
            v = []
        elif name in NUM_FIELDS:
            v = 0
        elif name in STR_FIELDS:
            v = ""
        elif name in BOOL_FIELDS:
            v = False
        else:
            v = Msg()
        object.__setattr__(self, name, v)
        return v


def msg_class(name, _lists=(), **consts):
    return type(name, (Msg,), dict(consts, _lists=set(_lists)))


# ------------------------------------------------------------------ bus
class Bus:
    def __init__(self):
        self.subs: dict[str, list] = {}
        self.services: dict[str, object] = {}
        self.actions: dict[str, object] = {}
        self.timers: list = []
        self.lock = threading.RLock()
        self.running = False

    def publish(self, topic, msg):
        for cb in list(self.subs.get(topic, [])):
            cb(msg)

    def start(self):
        self.running = True
        threading.Thread(target=self._timer_loop, daemon=True).start()

    def _timer_loop(self):
        while self.running:
            now = time.monotonic()
            for t in list(self.timers):
                if now >= t["next"]:
                    t["next"] = now + t["period"]
                    try:
                        t["cb"]()
                    except Exception as e:  # pragma: no cover
                        print("timer error:", repr(e))
            time.sleep(0.002)


BUS = Bus()


class Future:
    def __init__(self):
        self._done = threading.Event()
        self._result = None

    def set_result(self, r):
        self._result = r
        self._done.set()

    def done(self):
        return self._done.is_set()

    def result(self):
        return self._result


class _Param:
    def __init__(self, v):
        self.value = v


class _Logger:
    def __init__(self, name):
        self.name = name

    def info(self, m):
        print(f"[{self.name}] {m}")

    warn = warning = info

    def error(self, m):
        print(f"[{self.name}] ERROR {m}")


class _Clock:
    def now(self):
        c = types.SimpleNamespace()
        c.to_msg = lambda: Msg(sec=int(time.time()), nanosec=0)
        return c


class _Pub:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        BUS.publish(self.topic, msg)


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}

    def declare_parameter(self, n, v):
        self._params.setdefault(n, v)

    def get_parameter(self, n):
        return _Param(self._params[n])

    def set_param(self, n, v):
        self._params[n] = v

    def create_publisher(self, _t, topic, _q):
        return _Pub(topic)

    def create_subscription(self, _t, topic, cb, _q, callback_group=None):
        BUS.subs.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb, callback_group=None):
        BUS.timers.append({"period": period, "cb": cb, "next": 0.0})

    def create_service(self, _t, name, cb):
        BUS.services[name] = cb

    def create_client(self, _t, name):
        return types.SimpleNamespace(srv_name=name)

    def get_logger(self):
        return _Logger(self._name)

    def get_clock(self):
        return _Clock()

    def destroy_node(self):
        pass


# ------------------------------------------------------------------ actions
class GoalResponse:
    ACCEPT, REJECT = 1, 2


class CancelResponse:
    ACCEPT, REJECT = 1, 2


class ServerGoalHandle:
    def __init__(self, request, fb_cb):
        self.request = request
        self.is_cancel_requested = False
        self._fb_cb = fb_cb
        self.status = "executing"

    def publish_feedback(self, fb):
        if self._fb_cb:
            self._fb_cb(Msg(feedback=fb))

    def succeed(self):
        self.status = "succeeded"

    def abort(self):
        self.status = "aborted"

    def canceled(self):
        self.status = "canceled"


class ActionServer:
    def __init__(self, node, action_type, name, execute_callback, goal_callback=None, cancel_callback=None,
                 callback_group=None):
        self.execute, self.goal_cb = execute_callback, goal_callback
        BUS.actions[name] = self


class ClientGoalHandle:
    def __init__(self, server, sgh):
        self.accepted = True
        self._server, self._sgh = server, sgh
        self._rf = Future()

    def get_result_async(self):
        return self._rf

    def cancel_goal_async(self):
        self._sgh.is_cancel_requested = True
        return Future()


class ActionClient:
    def __init__(self, node, action_type, name, callback_group=None):
        self.name = name

    def wait_for_server(self, timeout_sec=None):
        t0 = time.monotonic()
        while self.name not in BUS.actions:
            if timeout_sec is not None and time.monotonic() - t0 > timeout_sec:
                return False
            time.sleep(0.01)
        return True

    def send_goal_async(self, goal, feedback_callback=None):
        srv = BUS.actions[self.name]
        f = Future()
        if srv.goal_cb is not None and srv.goal_cb(goal) == GoalResponse.REJECT:
            f.set_result(types.SimpleNamespace(accepted=False))
            return f
        sgh = ServerGoalHandle(goal, feedback_callback)
        cgh = ClientGoalHandle(srv, sgh)

        def run():
            res = srv.execute(sgh)
            cgh._rf.set_result(types.SimpleNamespace(result=res, status=sgh.status))
        threading.Thread(target=run, daemon=True).start()
        f.set_result(cgh)
        return f
