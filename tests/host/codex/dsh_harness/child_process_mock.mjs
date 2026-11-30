// Test-only stand-in: keep isolated Python, bind this checkout explicitly, and discard host editable bridges.
// SR_FAKE_HOOK still selects the small failure stand-in (fake_hook.mjs).
// SR_DSH_SLOW_CAPTURE and SR_DSH_SLOW_CAPTURE_DELAY together delay one named capture's next rw open
// after that connection is open. "after-half-budget" advances the hook clock inside the write instead of sleeping.
import { spawn as realSpawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../../../', import.meta.url))
const bootstrap = `import importlib.util, os, runpy, sys, types
from pathlib import Path
root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]
sys.path = [p for p in sys.path if p and any(Path(p).resolve().is_relative_to(Path(base).resolve()) for base in (sys.prefix, sys.base_prefix))]
sys.meta_path = [f for f in sys.meta_path if not getattr(f, '__module__', '').startswith('__editable__')]
pkg = types.ModuleType('scope_recall')
pkg.__path__ = [str(root)]
sys.modules['scope_recall'] = pkg
at = args.index('-m')
module = args[at + 1]
assert Path(importlib.util.find_spec(module).origin).resolve().is_relative_to(root)
sys.argv = [module, *args[at + 2:]]
text = os.environ.get("SR_DSH_SLOW_CAPTURE")
delay = os.environ.get("SR_DSH_SLOW_CAPTURE_DELAY")
if text and delay:
    import time
    from scope_recall.core import MemoryCore
    from scope_recall.core.storage import SQLiteStorage
    record = MemoryCore.record_host_event
    opened = SQLiteStorage._open
    state = {"selected": False, "delayed": False, "offset": 0.0}
    simulate_budget = delay == "after-half-budget"
    if simulate_budget:
        real_monotonic = time.monotonic
        time.monotonic = lambda: real_monotonic() + state["offset"]
    else:
        seconds = float(delay)
    def tagged(self, context, value, **kwargs):
        state["selected"] = value.get("content") == text
        try:
            return record(self, context, value, **kwargs)
        finally:
            state["selected"] = False
    def slow_open(self, mode, remaining_seconds=None, **kwargs):
        connection = opened(self, mode, remaining_seconds, **kwargs)
        if state["selected"] and mode == "rw" and not state["delayed"]:
            state["delayed"] = True
            if simulate_budget:
                assert remaining_seconds is not None and remaining_seconds > 0
                # The inbox write succeeds. A second equally slow write no longer fits.
                state["offset"] += remaining_seconds * 0.625
            else:
                time.sleep(seconds)
        return connection
    MemoryCore.record_host_event = tagged
    SQLiteStorage._open = slow_open
runpy.run_module(module, run_name='__main__')
`

export function spawn(command, args = [], options = {}) {
  if (process.env.SR_FAKE_HOOK) return realSpawn(process.execPath, [process.env.SR_FAKE_HOOK], options)
  return realSpawn(command, ['-I', '-B', '-c', bootstrap, root, ...args], options)
}
