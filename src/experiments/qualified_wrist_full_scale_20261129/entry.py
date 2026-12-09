"""Isolated entry: physical adaptation and logging only; native RL task methods."""
import runpy
import sys

if __name__ == '__main__':
    if '--cfg' not in sys.argv and not any(x.startswith('--cfg=') for x in sys.argv):
        from isaacgym import gymapi  # Must precede PyTorch.
        import distributed_runtime
        import native_runtime
        original = distributed_runtime.install
        def install():
            native_runtime.install(original)
            from config import CANDIDATE
            from ar5_runtime import install as install_wrist
            install_wrist(CANDIDATE)
        distributed_runtime.install = install
    runpy.run_module('isaacgymenvs.train',run_name='__main__')
