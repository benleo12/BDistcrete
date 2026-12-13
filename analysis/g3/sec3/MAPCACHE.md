# Map cache for r2_ladder trainings (g3sec3)

Status (Dec 12): live in `g3sec3/dctr` (G3CAT, G3LATE, PCAT; trainings since Dec 11, scorings since Dec 12). Code: `g3sec3/dctr/code/r2_ladder.py`
(`MapCache`, `map_cache_key`, and the staging in `run_stage`). Job side: `g3sec3/dctr/jobs/g3dctr_body.sh`.
Tests: `g3sec3/dctr/jobs/test_mapcache.sh` (trainings), `test_mapcache_score.sh` (scorings).

## What it does

The staging of a training (read each run's events from beegfs, remove the beam photons, build the features,
write the float16 memory map) takes 7-9 min for the mixture and 3-4 min for Stage P. On h200preq a job is often
preempted before that ends. The cache keeps the staged training runs on the node's local disk, so a restart, or
another job with the same staging, skips it. The held runs are still staged at each start (about 6% of the work).

A training is bitwise the same with or without the cache. The test (job 635137, Dec 11, on the mixture smoke
set) gave the same width, 3.2008220508065257, in all of these cases:

- without the cache;
- building it, with a second job started 2 s later that waited 8 s on the lock and then reused it;
- reusing it at once;
- after one file was truncated, where the copy was found invalid and rebuilt;
- after a builder was stopped by SIGTERM mid-build, where the next start removed its temporary and rebuilt.

That test ran on cn078's RTX 2080s, which Slurm had allocated to the job. A second job (635155) ran the same
training without the cache on the CPU, once with the code before the cache and once with the cache code. Both
gave 3.200821869468388.

## Layout (one root per node)

```
/local1/$USER/lmx_g3_maps/
  <key>/                 one staging
    f_<rid>.npy          float16 features of training run rid (the memory map)
    m_<rid>.npy          uint8 mask
    aux_<rid>.npz        n, the reference draw idx, its particles (psub_p, psub_m), the observables sh_<obs>, nb, str
    norm_mu.npy          the pooled feature standardization (fit_feature_norm on the float32 heads)
    norm_sd.npy
    FOOTER.json          written last: key, format, every file with its size, total bytes, job, host, time
  <key>.lock             flock target
  <key>.tmp.<job>_<pid>  a build in progress (or one that died)
```

`<key>` is the first 32 hex digits of a sha256 over everything the staging of the training runs depends on:

- the format number and the real path of the data directory;
- the training run ids, in order;
- for each training run, (real path, size, mtime) of `particles_full_NNNN.npz` and `shapes_run_NNNN.csv`;
- flavour, `LADDER_FEATS`, `obs`, `flav_obs`;
- the beam-photon flag and the sha256 of `score_obs.py`;
- the runs the reference is drawn from and the events per run (`LADDER_NREF_TOTAL` or `NREF_PER`);
- the source text of `build_feats`, `strange_frac` and `fit_feature_norm`;
- the numpy version.

Anything else (seed, head, members, steps, learning rate, `LADDER_FIT_FRAC`) does not enter, so all G3CAT and
G3LATE jobs share one mixture map per node, and all PCAT9 jobs share one Pythia map. PCATR9s0 (another reference
size) has its own.

## Locking

`flock` on `<key>.lock`, which is a local disk, so this works:

1. Take `LOCK_SH`. This waits while a builder holds `LOCK_EX`. If the copy is valid, reuse it and keep the
   shared lock for the life of the process.
2. Otherwise take `LOCK_EX`. Converting the lock drops the shared one first, so check again: if another job
   built it meanwhile, go back to `LOCK_SH` and reuse.
3. Holding `LOCK_EX`, this job alone may touch the key. It removes an invalid copy and any `<key>.tmp.*` left by
   builders that died, then checks capacity. It needs `NEED + 20 GB` free, and the root plus `NEED` must stay
   within `CAP`; if not, nothing is cached and the job stages into its per-job map as before.
4. Build into `<key>.tmp.<job>_<pid>` and fsync every file. Write `FOOTER.json.part`, fsync it and rename it to
   `FOOTER.json`. Then rename the directory to `<key>`, fsync the root and convert to `LOCK_SH`.

The kernel drops the lock when the process ends, preemption included, so waiting jobs never hang on a dead
builder. Valid means: the footer parses, its key and format match, and every file it lists exists at its size.
Nothing is ever rebuilt while another job holds the shared lock.

## Settings

| variable | meaning | g3sec3/dctr value |
|---|---|---|
| `LADDER_MAP_CACHE` | the root; unset means no cache | `/local1/$USER/lmx_g3_maps` (`MAP_CACHE_ROOT=` in the job turns it off) |
| `LADDER_MAP_CACHE_NEED_GB` | size of one map | 150 mixture, 60 Stage P (`MAPGB`) |
| `LADDER_MAP_CACHE_CAP_GB` | most the root may hold | 300 |
| `LADDER_MAP_CACHE_DATA` | a scoring: the data directory of its training | `readlink -f $STD` (`data_g3_nb`, `data_p_nb`) |

The cache needs `LADDER_MMAP=1` and `LADDER_LOWMEM=1`.

A scoring (`LADDER_SCORE_LIGHT`) only reads a cached copy. It needs every training-run file of its own data
directory to be, by real path, size and mtime, the file of `LADDER_MAP_CACHE_DATA`. `data_g3_f320_nb` links the
training runs of `data_g3_nb`, so the strict test qualifies too. It reads the reference rows from the copy under a
non-blocking shared lock and stages only the held runs. It never waits for a copy, never builds one, and stages as
before when there is none.

Test (job 636096, smoke set, CPU): four scorings of one model agreed bit for bit, master 3.200821869468388, controls
included. They were without the cache, with it, and both again from a second directory that links the same files.

Measured sizes on cn111: the mixture key (`data_g3_nb`, 1080 training runs) is 137.4 GB in 3242 files, and the
Pythia key for PCAT9 (360 runs, 12000 reference events per run) is 55.2 GB in 1082 files.

## Nodes (measured from inside jobs, Dec 11 12:11)

- **cn111:** `/local1` is 530 GB with 477 GB free, so both maps fit.
- **cn113:** `/local1` is 84 GB with 32 GB free, so no map fits. Jobs there log `map cache: not cached` and stage
  into their per-job map, on `/dev/shm` when `/local1` is short, as before.

## /dev/shm

Only per-job fallback maps named `/dev/shm/bassi_mmap_g3dctr_<name>_<job>[_train|_score]` are ever created there.
The job's exit trap removes them. A job start also removes those whose job is no longer in squeue at all. Nothing
else in `/dev/shm` is touched: the user's other jobs on these nodes use it.

## Adopting it (e.g. the NCV3 trainings)

Copy `MapCache`, `map_cache_key` and the staging changes of `run_stage` from `g3sec3/dctr/code/r2_ladder.py`
(diff against `r2_ladder.py.v2`), then set `LADDER_MAP_CACHE=/local1/$USER/lmx_g3_maps` with the same NEED and CAP.

A run shares the G3CAT map exactly when its key is the same, including the source text of the three functions.
Its log says either `map cache: reusing <root>/<key>` or `building`. Compare the key with the one in
`g3sec3/dctr/logs`. A different key costs one more map against the 300 GB cap.

## Cleanup when the campaign ends

On each node, run a short job that does the following. Removing a key only under its exclusive lock means a
map in use is never deleted.

```
cd /local1/$USER/lmx_g3_maps
for l in *.lock; do
  k=${l%.lock}
  flock -xn "$l" -c "rm -rf '$k' '$k'.tmp.*" && rm -f "$l"
done
rmdir /local1/$USER/lmx_g3_maps
```
