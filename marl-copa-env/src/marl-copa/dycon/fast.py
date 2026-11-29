"""Fast math for training (``cfg.fast``, default on; CLI ``--no_fast``).

Applied by ``dycon.train`` to the TRAINING process only:

* TF32 for matmuls / cuDNN (all methods);
* ``torch.compile`` of the DyCon hot paths (kernel fusion; the work is dominated by
  thousands of tiny kernels per update): ``DyConAgent.forward_step`` of the online
  and target agents (acting and the learner's unrolls), the A-QMIX mixers and the
  role posterior. The modules are wrapped, never edited (COPA code untouched).

Measured on the RTX 5090 (batch 256, 8 envs): learner update 100 -> 56 ms, acting
step 3.8 -> 1.9 ms. Compilation costs about one minute at the start of a run.

Validation (:mod:`dycon.val_worker`), ``dycon.evaluate``, the dashboard and the
strategy matrix always run eager without TF32, so every selected / reported number
is reproducible bit for bit whatever this setting is. Training itself is
statistically equivalent but NOT bit-identical to ``fast: false`` (fused kernels
and TF32 round differently). For reported comparisons use the same setting for
B2..B5 and DyCon.

If compilation fails, PyTorch falls back to eager execution
(``torch._dynamo.config.suppress_errors``) and a warning is printed.
"""
import torch

RECOMPILE_LIMIT = 64     # shapes / grad modes seen: batch 8 (acting) and 256 (learner), history 0-2, grad on / off


def enable_fast(cfg, method):
    """Switch fast math on for ``method`` if ``cfg.fast`` and the device is CUDA.

    Returns:
        True when something was enabled.
    """
    if not cfg.get('fast', False) or str(cfg.device) != 'cuda' or not torch.cuda.is_available():
        return False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not getattr(method, 'dycon', False):
        print('[fast] TF32 on (baseline: no compiled modules)', flush=True)
        return True
    from torch import _dynamo
    _dynamo.config.recompile_limit = RECOMPILE_LIMIT
    _dynamo.config.suppress_errors = True
    learner = method.learner
    for agent in (learner.agent, learner.target_agent):
        agent.forward_step = torch.compile(agent.forward_step, dynamic=False)
    for mixer in (learner.mixer, learner.target_mixer):
        mixer.forward = torch.compile(mixer.forward, dynamic=False)
    learner.posterior.forward = torch.compile(learner.posterior.forward, dynamic=False)
    print('[fast] TF32 on; agent step, mixers and role posterior compiled (first iterations compile, ~1 min)',
          flush=True)
    return True
