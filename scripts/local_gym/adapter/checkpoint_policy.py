import os
"""Called only after a complete, finite epoch."""


def decision(elapsed, last_saved, requested_stop):
    stop = elapsed >= 4*3600 or requested_stop
    return elapsed-last_saved >= 1800 or stop, stop
