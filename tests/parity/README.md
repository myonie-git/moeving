# Parity checks

`exam_parity.py` re-scores a frozen hardware-exam bundle (routed step + one map
per arm + the original `PREDICTIONS.csv`) with the current package and reports
the largest absolute difference.  The bundles live outside this repository;
pass their directory explicitly:

    PYTHONPATH=src python tests/parity/exam_parity.py \
        --bundle <derived>/a100_exam_bundle_v1 --platform a100_sxm_8x --workers 16

`reports/` keeps the JSON summaries of the runs recorded so far.
