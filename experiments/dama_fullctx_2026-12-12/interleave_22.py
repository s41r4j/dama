"""Serial alternate GPU schedule. G2 sees only its registered full-context inputs."""
from queue_dec22 import ROOT, run, log, command
import sys
sys.path.insert(0,str(ROOT.parent/"dama_fast_2026-12-13"))
import queue_matched_22 as reader

if __name__ == "__main__":
    run(reader.owner,first_only=True)
    try:
        reader.main()
    except Exception as error:
        log("Check reader before any retry",type(error).__name__)
        # Resume G2 only if the reader is known to have stopped.
        state=command("kernels","status",reader.slug)
        if not any("KernelWorkerStatus."+s in state for s in ("COMPLETE","ERROR","CANCELLED")):
            raise
    run(reader.owner)
