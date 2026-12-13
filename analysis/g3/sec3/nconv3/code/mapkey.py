"""Print the map-cache key a training would use, without staging: run stage_mixture.py from CODE with the training's
environment, and stop in MapCache.acquire (the first thing run_stage does with the cache, before any staging)."""
import os, sys, runpy
code = sys.argv[1]
sys.path.insert(0, code)
import r2_ladder as R


def _stop(self):
    print('MAPKEY', self.key, flush=True)
    os._exit(0)


R.MapCache.acquire = _stop
sys.argv = [f'{code}/stage_mixture.py']
runpy.run_path(f'{code}/stage_mixture.py', run_name='__main__')
print('no key: the cache was not reached')
