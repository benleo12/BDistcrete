import json, glob
for p in sorted(glob.glob('output/check_*.json')):
    d = json.load(open(p))
    print(f"{d['out']:34s} old {d['old_step']:>7} new {d['new_step']:>7} same {d['same_step']!s:5} bitwise {d.get('bitwise_equal')!s:5} "
          f"repro {d.get('reproduced')!s:5} diff {d.get('reproduction_diff') or 0:+.1e}  stop(new@old) {d['new_stop_at_old_step'] or 0:.4f} (new@new) {d['new_stop_at_new_step'] or 0:.4f}")
