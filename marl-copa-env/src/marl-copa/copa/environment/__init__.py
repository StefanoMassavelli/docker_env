"""Environment package of the author code (MPE84 variants live in sibling modules)."""
from gym.envs.registration import register

# Legacy Gym registration from the original repository; the module
# environment/huntsale.py it points to is not part of this code base and the
# entry is never used by the training or evaluation code.
register(
    id='HuntSale-v0',
    entry_point='environment.huntsale:HuntSaleEnv',
)
