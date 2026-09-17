# Calibration data

Raw measurements behind the packaged profiles.  `moeving-calibrate rebuild`
regenerates `src/moeving/evaluator/profiles/cards/*.json` from this directory
and the unit tests check that the packaged files equal the rebuild.

```
ffn/
  results/          six cards x {main, ratio, k64, tk6, tk6ratio, tk6k64, dense, floor} JSONL
                    (time = timed cells, cfg = selector bands, kern = profiler splits),
                    <tag>fused018_pool.json = curated pool rules of that campaign
  receipts/         rental / run receipts of every campaign (addresses, hostnames, rental, offer and key ids scrubbed)
  wave_fit_pinned.json   the wave fits the paper used (six cards; see note below)
  scope.json        reviewed k_max decisions per card (K <= 64 or K <= 32 with the reason)
  shapes.json       the seven expert geometries measured
  cards.json        card id -> data tag (a re-measured venue keeps its own tag) and dense-sweep tag
pcie_rtx3090/
  phase_cases_w4_20260729.json   the 16 all-to-all phases (four RTX 3090, host-staged) the
                                 shipped host-staging rate was fitted on
```

Data tags: `rtx3090` is calibrated from tag `rtx3090b` (stock 350 W venue; the
earlier 250 W-capped venue is archived elsewhere), `rtxpro6000` from
`rtxpro6000b` (same-session main + K64 pair); the RTX 3090 dense sweep ran on
a 420 W card (`rtx3090c`) because the 350 W venue was offline.

`wave_fit_pinned.json` was assembled per card at different pool states (the
top-k 6 supplements were fitted in sandboxes and merged); a fresh fit of the
current pool reproduces it exactly except for a documented set of shapes on
four cards (`tests/unit/test_calib_compute.py::REFIT_HISTORY`), where the
later supplement rows change a few bands.  The packaged profiles use the
pinned fits so the paper's numbers stay reproducible; `moeving-calibrate
compute` on a new card always fits the full pool.
