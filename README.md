# Regulated ML release gate

Code and results for the paper draft "An anchored release gate for machine-learning
updates in regulated medical software" (in preparation for IEEE Journal of
Biomedical and Health Informatics).

The gate tests each candidate update of a cleared machine-learning model against
the cleared version (the anchor) on the same test cases, and records every
decision in a hash-chained release record that a verifier can replay.

Everything here uses public data only: the UCI thyroid disease records
("sick", OpenML 38) and the mammography microcalcification data (Woods et
al. 1993, OpenML 310) and the UCI "Diabetes 130-US hospitals" readmission
records (Strack et al. 2014, OpenML 4541, CC BY 4.0). It describes no company's systems, data or products.

## Checks

| Check | What it tests |
| --- | --- |
| `thr_point`, `thr_ci` | Fixed bars on AUC, sensitivity and specificity (point estimates, lower bounds): the baselines |
| `ni_auc`, `ni_sens`, `ni_spec` | Paired non-inferiority against the anchor (DeLong; McNemar-type variance) |
| `harm_main` | Harm mode: refuse only on evidence of a loss beyond the margin |
| `sub_harm` | Exact McNemar and paired DeLong harm tests in each stratum, Holm-adjusted |
| `calib` | Observed/expected events and paired Brier score |
| `flip` | Negative flips among positives against a bound from update rehearsals (advisory) |
| `pipe_diff` | Same raw inputs give the same model inputs through both preprocessing paths |
| `lineage` | No test record, by record hash, in the candidate's training data |
| `repro` | Building the manifest twice gives identical outputs |

## Layout

```
data/fetch_data.py   downloads all three datasets from OpenML and checks MD5 sums
src/data.py          loaders and strata
src/build.py         manifests, version ids (SHA-256 of the manifest), builds
src/gate.py          the checks and suites
src/audit.py         hash-chained release record
src/bench.py         planted-regression benchmark (benign retrain + 12 faults)
src/bench_size.py    gate at 70, 200 and 400 test positives on the readmission data
src/summarize.py     tables from the stored benchmark runs
src/biocreep.py      successive updates under each comparison policy
src/theory_check.py  Monte Carlo check of the power approximations
src/audit_demo.py    release record: build, verify, tamper
src/make_figure.py   Fig. 1 of the paper (successive updates) from results/biocreep.json
results/             outputs used in the paper
```

## Running

```
pip install -r requirements.txt
python data/fetch_data.py
cd src
export OMP_NUM_THREADS=1
python bench.py 40 4        # writes results/bench_raw.json (about 64 MB, not kept in git)
python summarize.py
python biocreep.py 30 4
python theory_check.py
python audit_demo.py
python bench_size.py 40 4   # writes results/bench_size_rows.json, about 4 minutes
python make_figure.py       # writes results/fig_biocreep.pdf and .png
```

The benchmark takes about 15 minutes on 4 cores.

## Licence

Code: MIT (see LICENSE). The datasets are not redistributed here; they are
downloaded from OpenML under their own terms.
