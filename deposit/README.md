# The deposit

- `reference_MIX17.npz.part-aa` to `part-as`: the reference sample of `MIX17`, 865 MB, in 19 parts,
  since GitHub refuses files over 100 MB.
- `reference_MIX26.npz.part-aa` to `part-bd`: the reference sample of `MIX26`, the three-generator
  mixture, 1.4 GB, in 30 parts.
- `targets_thrust_rate_shape.npz`: the current NNLL+NLO thrust moments and paired window rates.
- `targets_thrust_nlo.npz`: the archived conditional-moment target file.
- `build_reference.json` and `build_reference_MIX26.json`: the records of the builds of the two
  reference samples.
- `SHA256SUMS`: the sha256 of the joined samples and of the targets and build records.

From `analysis/release`, join the parts, copy the targets files and check all checksums (four OK lines):

```bash
cat ../../deposit/reference_MIX17.npz.part-* > reference_MIX17.npz
cat ../../deposit/reference_MIX26.npz.part-* > reference_MIX26.npz
cp ../../deposit/targets_thrust_*.npz .
grep -v build_reference ../../deposit/SHA256SUMS | shasum -a 256 -c
```

Join only the sample you need, and check it alone with `grep reference_MIX26.npz ../../deposit/SHA256SUMS | shasum -a 256 -c`.

`analysis/release/REFERENCE.md` describes the samples, how they were built and how they were checked.
