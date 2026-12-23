# ML demos: supervised, unsupervised and reinforcement learning with MLflow

Small, readable demos of the three kinds of machine learning, each with evals. Everything is tracked in MLflow and served by one FastAPI app with a demo page. It runs in Docker and on Kubernetes (kind), and GitHub Actions promotes a new model only when it beats the current one. CPU only. No paid service, no API key.

| Demo | Kind | Data | Models compared | Champion (test set) |
|---|---|---|---|---|
| House price | Supervised · regression | California Housing, 20,640 rows | mean baseline, **linear regression**, gradient boosting | gradient boosting: R² 0.843, RMSE 0.454 ($45k). Linear regression: R² 0.576 |
| Tumour | Supervised · classification | Breast Cancer Wisconsin, 569 rows | majority baseline, **logistic regression**, random forest | logistic regression: recall 0.952, F1 0.964, ROC-AUC 0.995 |
| Wine groups | Unsupervised · clustering | Wine, 178 rows (labels hidden) | K-means, k = 2..6 | k = 3: silhouette 0.285, stability ARI 0.979, ARI vs hidden labels 0.897 |
| Grid agent | Reinforcement learning | 5×5 slippery grid | Q-learning vs random policy | success 92% (random: 4%), average reward +0.8 (random: −32.8) |

## Run it

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m pytest                        # 30 tests, about 40 s
.\.venv\Scripts\python.exe -m mldemo.train_all              # train, eval, promote if better (~40 s)
.\.venv\Scripts\python.exe -m uvicorn mldemo.api:app --port 8000
# demo page: http://localhost:8000     API docs: http://localhost:8000/docs

.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# runs, metrics, plots, registry: http://localhost:5000

.\.venv\Scripts\python.exe -m mldemo.drift --send 600 --shift income_up   # send traffic to the running API
.\.venv\Scripts\python.exe -m mldemo.drift                               # Evidently report from logged requests
# report page: http://localhost:8000/drift   (no traffic yet? use --simulate income_up)
.\.venv\Scripts\python.exe -m mldemo.heavy                  # heavy-data timing, all four kinds (~3 min)
.\.venv\Scripts\python.exe -m mldemo.text_intent            # text intents + semantic tests
.\.venv\Scripts\python.exe -m mldemo.agents                 # agent coordination patterns
```

Docker and Kubernetes:

```powershell
docker build -t ml-demos:local .
docker run --rm -p 8000:8000 ml-demos:local

bash scripts/deploy-kind.sh          # build, load into kind, rolling update, smoke test (one command)
kubectl --context kind-ml-demos port-forward service/ml-demos 8080:80   # http://localhost:8080
kubectl --context kind-ml-demos rollout undo deployment/ml-demos        # roll back one release
kind delete cluster --name ml-demos                                     # when done
```

On Linux or macOS, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## How it works

```
data -> clean -> split 80/20 -> cross-validate candidates -> refit best -> test once
     -> evals (floors) -> better than champion? -> models/ + MLflow registry alias "champion"
     -> FastAPI + demo page -> Docker -> Kubernetes
```

| File | Job |
|---|---|
| `mldemo/datasets.py` | Loads the data and runs basic cleaning with a report: wrong types, duplicates, out-of-range rows, missing values |
| `mldemo/evaluation.py` | Metrics for each kind of learning, and why each one is used |
| `mldemo/supervised.py` | Regression and classification: baseline, cross-validation, test once, log, promote |
| `mldemo/unsupervised.py` | K-means: choose k by silhouette, check stability on resamples |
| `mldemo/reinforcement.py` | Grid world and Q-learning, compared against a random policy |
| `mldemo/tracking.py` | MLflow, eval floors, promote-only-if-better, model registry |
| `mldemo/train_all.py` | Runs all four. Exits 1 if any eval fails |
| `mldemo/api.py`, `static/index.html` | API and the one demo page |
| `mldemo/drift.py` | Drift monitoring with Evidently: logged API requests vs training data, column by column, an HTML report, alert vs retrain |
| `scripts/deploy-kind.sh` | One-command deploy to kind with a rolling update and a smoke test |
| `mldemo/heavy.py` | Heavy-data timing for all four kinds of learning (local only) |
| `k8s/` | Deployment (2 replicas, probes, limits, rolling update) and Service |
| `.github/workflows/ci.yml` | The pipeline |

### Which metric, and why

- **Regression:** RMSE is the typical error in dollars and punishes big misses. MAE is easier to explain. R² compares against predicting the mean. RMSE decides promotion.
- **Is the winner really better?** The classification demo runs McNemar's test and a paired bootstrap against the runner-up on the same test rows. Logistic regression vs random forest: McNemar p = 1.0, 95% interval for the F1 difference [−0.05, +0.05]. The gap is noise, so the simpler, explainable model wins.
- **Classification:** missing a cancer is the costly mistake, so **recall** has a floor. Precision measures false alarms. F1 balances the two and decides promotion. ROC-AUC measures ranking. Accuracy alone misleads when classes are unbalanced.
- **Clustering:** there are no labels, so silhouette (cohesion vs separation), Davies-Bouldin (lower is better) and stability (ARI between refits on 80% samples). ARI against the hidden variety is a check a real project rarely has.
- **Reinforcement learning:** average reward, success rate and steps, always next to a random policy.

### Evals and promotion

Each demo has floors in `mldemo/config.py`, for example recall ≥ 0.92 and ROC-AUC ≥ 0.97. A failed floor fails the run. A model that passes must also beat the champion's score in `models/champions.json` by a minimum useful gain (for example RMSE 0.005, about $500). Otherwise the old model stays, and the log says "kept current champion". A promoted model is written to `models/` and registered in the MLflow model registry with the alias `champion`.

**Why the champion lives in git:** GitHub's runners start empty on every run. The job needs the current scores somewhere it can read without a server or secrets, and the repository is that place. The pipeline job has read-only access. A separate small `promote` job, which runs no project code, commits `models/` back to `main` only when it changed. Pull requests that touch `models/` fail, because those files are pickles and only the pipeline may write them.

### The pipeline (GitHub Actions)

1. Pull-request guard on `models/`.
2. **Static analysis:** `ruff` (lint, likely bugs, import order) and `bandit` (security patterns in the code).
3. **Dependency vulnerabilities:** `pip-audit` checks every pinned library against the PyPI and OSV advisory databases.
4. `pytest`: data validation, cleaning, evals and promotion logic, RL, API, Kubernetes files.
5. **Model evaluation:** `train_all` trains all four demos, logs them to MLflow, enforces the eval floors and promotes only a better model. The results go into the run summary.
6. Docker build, then a **Trivy** scan of the image (OS and Python packages, secrets) and of the Dockerfile and Kubernetes files (misconfigurations). The run fails on HIGH or CRITICAL issues that have a fix.
7. Container smoke test.
8. **Drift report** with Evidently on a simulated shifted batch, uploaded with the run.
9. **Deploy to a temporary kind cluster** inside the job, done twice so the second release is a real rolling update. kind is downloaded from its official release and checked by SHA-256. The cluster disappears with the job. GitHub never reaches the laptop: that would need a self-hosted runner, which outsiders' pull requests could misuse on a public repo.
10. `promote` job: commits new champions (on `main` only).

The MLflow database and runs are uploaded as a build artifact. Every tool is free, open source and needs no account or secret. SonarQube is not included, because SonarCloud needs an account.

**What the checks found when they were added, and what was done:**

| Check | Found | Action |
|---|---|---|
| ruff | Loop variables captured in lambdas in `heavy.py` (B023), plus style points | Fixed: values are passed explicitly |
| bandit | 3 low-severity notes on the fixed `git rev-parse` call | Reviewed and marked safe: fixed arguments, no shell, no user input |
| pip-audit | pillow 13.0.0: GHSA-rr9w-vmjp-9cg9 (crash via ImageMath on a crafted TIFF), no fixed release yet | Accepted, with the reason in the workflow: the project never opens images, and pillow is not in the serving image. Remove the ignore once a fix ships |
| Trivy image | 5 HIGH: msgpack, setuptools and urllib3 copies bundled inside pip and setuptools | Fixed: pip, setuptools and the bundled install wheels are removed from the final image. Now clean |
| Trivy config | Kubernetes container could write its root filesystem | Fixed: read-only root filesystem, no privilege escalation, all Linux capabilities dropped, a writable `/tmp` only. Re-tested on kind |

## Production basics shown

- Data checks before training, with a cleaning report. The run fails if cleaning drops more than 10% of rows.
- No leakage: domain rules are applied before the split, while imputation and scaling are fitted on training rows only, inside the pipeline.
- The test set is used once. Models are chosen by cross-validation.
- Reproducible: fixed seeds, pinned versions, and the git commit and cleaning report logged with each run.
- The API validates input: out-of-range or unknown fields get a 422 error, not a wrong answer. Each request is logged with its latency, and `/health` drives the Docker and Kubernetes probes.
- The image is small and has no MLflow inside. It runs as a non-root user. Kubernetes uses 2 replicas, resource limits and rolling updates. A deleted pod was replaced in about 12 seconds on kind.
- Rollback: the previous champion is a registry version and a git commit, so rolling back a model is a `git revert` of the promotion commit. Rolling back a release is `kubectl rollout undo`.
- Drift monitoring: the API appends every house-price request to `logs/requests.jsonl` (kept out of git, and in `/tmp` inside containers). The log rotates at 20 MB and keeps one old file. The drift check reads at most the newest 50,000 requests, and in Kubernetes the writable space is capped at 100 MB. Evidently compares those requests with the training rows column by column, with a normalised Wasserstein distance (drift if ≥ 0.1), and writes a report served at `/drift`.
  - One drifted column means a person investigates. Two or more mean retrain, and the retrained model must still pass the evals and beat the champion.
  - No verdict is given below 500 requests: on 50–200 requests, random noise alone flagged 3–6 columns in our tests.
  - Checked end to end: 600 shifted requests sent to the API flagged only `median_income`, with the action "investigate".

## Heavy data: how training scales, for every kind of learning

`mldemo/heavy.py` reruns each kind of learning on much bigger data and measures fit time, peak extra memory and scores. Run it with `python -m mldemo.heavy`, which takes about 3 minutes.

- **Data:** **Covertype** (UCI, CC BY 4.0): 581,012 forest cells with 54 features, about 1,000× the demo data. One dataset serves three tasks:
  - regression: predict elevation from the other 53 features
  - classification: predict the 7 tree-cover types
  - clustering: group cells by the 10 terrain measurements
- **Reinforcement learning:** "bigger" means a bigger world, with grids growing from 25 to 225 states.
- **Method:** models are trained on 5k, 50k and all rows, and scored on one fixed test set.
- **Machine:** 24-thread CPU, 24 GB RAM. The GPU (RTX 5050 Laptop, 8 GB) is not needed for these models.

#### Regression

| Data | Model | Rows / episodes | Fit time (s) | Peak extra MB | r2 | rmse |
|---|---|---|---|---|---|---|
| housing (demo) | linear_regression | 16,512 | 0.13 | 2.1 | 0.5758 | 0.7456 |
| housing (demo) | gradient_boosting | 16,512 | 0.43 | 4.2 | 0.8487 | 0.4453 |
| covertype elevation (m) | linear_regression | 5,000 | 0.01 | 0.0 | 0.7777 | 131.768 |
| covertype elevation (m) | gradient_boosting | 5,000 | 0.45 | 0.0 | 0.8245 | 117.0661 |
| covertype elevation (m) | linear_regression | 50,000 | 0.15 | 44.3 | 0.781 | 130.7924 |
| covertype elevation (m) | gradient_boosting | 50,000 | 1.19 | 12.8 | 0.8743 | 99.0723 |
| covertype elevation (m) | linear_regression | 464,809 | 1.3 | 369.8 | 0.7811 | 130.7487 |
| covertype elevation (m) | gradient_boosting | 464,809 | 5.06 | 142.5 | 0.8759 | 98.4589 |

#### Classification

| Data | Model | Rows / episodes | Fit time (s) | Peak extra MB | accuracy | macro_f1 |
|---|---|---|---|---|---|---|
| tumours (demo) | logistic_regression | 455 | 0.02 | 0.1 | 0.9649 | 0.9619 |
| tumours (demo) | gradient_boosting | 455 | 0.23 | 2.8 | 0.9649 | 0.9615 |
| covertype | logistic_regression | 5,000 | 0.25 | 8.5 | 0.7179 | 0.5195 |
| covertype | gradient_boosting | 5,000 | 5.0 | 11.2 | 0.7811 | 0.6538 |
| covertype | logistic_regression | 50,000 | 2.47 | 38.2 | 0.7223 | 0.5266 |
| covertype | gradient_boosting | 50,000 | 9.33 | 19.1 | 0.8496 | 0.8059 |
| covertype | logistic_regression | 464,809 | 27.03 | 367.2 | 0.7234 | 0.5306 |
| covertype | gradient_boosting | 464,809 | 37.03 | 134.6 | 0.8658 | 0.8572 |

#### Clustering

| Data | Model | Rows / episodes | Fit time (s) | Peak extra MB | silhouette | ari_vs_cover_type |
|---|---|---|---|---|---|---|
| covertype terrain | kmeans | 5,000 | 0.15 | 1.5 | 0.1606 | 0.0237 |
| covertype terrain | minibatch_kmeans | 5,000 | 0.06 | 2.0 | 0.1623 | 0.0229 |
| covertype terrain | kmeans | 50,000 | 0.14 | 12.5 | 0.172 | 0.0235 |
| covertype terrain | minibatch_kmeans | 50,000 | 0.2 | 4.7 | 0.1594 | 0.0253 |
| covertype terrain | kmeans | 581,012 | 1.1 | 108.5 | 0.1579 | 0.0275 |
| covertype terrain | minibatch_kmeans | 581,012 | 2.55 | 21.3 | 0.1464 | 0.0191 |

#### Reinforcement learning

| Data | Model | Rows / episodes | Fit time (s) | Peak extra MB | success_rate | avg_reward | random_success_rate |
|---|---|---|---|---|---|---|---|
| grid 5x5 (25 states) | q_learning | 3,000 | 0.17 | 0.1 | 0.91 | 0.6 | 0.075 |
| grid 10x10 (100 states) | q_learning | 6,000 | 0.8 | 0.0 | 0.99 | 19.58 | 0.08 |
| grid 15x15 (225 states) | q_learning | 12,000 | 1.74 | 0.0 | 1.0 | 59.065 | 0.0 |

What it shows:

- **More data only helps a model that can use it.** Linear and logistic regression stop improving after about 5k rows: linear regression stays at R² 0.78, and logistic regression at 72% accuracy. A straight-line boundary is their limit (high bias). Gradient boosting keeps improving with more data: regression R² rises from 0.82 to 0.88, and classification from 78% to 87%, with macro F1 from 0.65 to 0.86 as the rare classes get enough rows.
- **Cost grows roughly linearly, and the algorithm matters more than the row count.** Logistic regression takes about 100× longer for 100× the rows (27 s at full size). Histogram boosting bins features, so it grows slower than the data and uses less memory (135–143 MB vs about 370 MB). Mini-batch K-means uses 5× less memory than full K-means (21 vs 108 MB). Here it was slower, because full K-means uses all 24 threads.
- **On small, easy data, the simple model ties.** On the tumours, logistic regression matches boosting and trains about 10× faster, so it is the better choice there.
- **Unsupervised groups need not match the labels you care about.** The terrain clusters are weak (silhouette about 0.16) and barely relate to cover type (ARI 0.02). More data doesn't change that, because the features don't separate those classes. That's why clusters are checked by people before anyone acts on them.
- **RL lesson 1, the state space:** a bigger world needs more episodes. Training time grows with states × episode length, from 0.2 s to 1.7 s here.
- **RL lesson 2, a misspecified reward:** on the 15×15 grid the agent first reached the goal 0% of the time. The ~28 step penalties on the way to the goal cost more than falling into a pit (−10), so it learned to jump into the nearest pit. Scaling the goal and pit rewards with grid size fixed it (100% success). Learning worked fine all along; the reward was wrong.
- **Boosting lesson:** with the default learning rate, boosting on the 5k slice scored 0.56, and its *training* accuracy fell from 0.89 to 0.64 as rounds went from 50 to 200. Falling training accuracy means the fit is diverging, not overfitting. A class with only 34 rows caused it. A lower learning rate plus L2 regularisation fixed it.
- **Beyond this size:** sample for experiments, use Parquet with only the needed columns, and move to Spark, or GPU libraries for boosting and deep learning.

## Extra mini-demos (no MLflow, no API)

| File | Shows | Result |
|---|---|---|
| `mldemo/text_intent.py` + `data/intents.csv` | Intent classification from text. TF-IDF on words, word pairs and character n-grams (handles typos), logistic regression with class weights, macro F1. Paraphrase and negation tests | CV macro F1 0.78 on 48 hand-written messages. 6 of 7 semantic tests pass. "please don't cancel my account" is still read as *cancel*: bag-of-words misses plain negation. That failing test is why such tests exist, and why an encoder model is the next step |
| `mldemo/agents.py` | Agent coordination without an LLM: a supervisor runs two agents in parallel. Each agent writes its own field, and a reducer merges by task ID. Retries are limited, a step limit applies, writes use an optimistic version check, and every action has an idempotency key | Re-running the same task applies nothing twice, a stale write is rejected, and repeated timeouts end in `needs_review` |

## Notes

- Data licences: the California Housing census data is public domain. Breast Cancer Wisconsin, Wine and Covertype are from UCI under CC BY 4.0. Covertype is downloaded at run time and not stored in the repo. `data/intents.csv` was written by hand for this demo.
- scikit-learn is pinned to 1.9.0, not 1.10.0, because Windows Smart App Control on the development PC blocks a compiled file in 1.10.0.
- pandas is pinned to 2.3.3, not 3.x, because Evidently 0.7.23 still calls a pandas function that pandas 3.0 removed.
- MLflow 3 saves scikit-learn models with skops, which blocks unknown types. Two types we created ourselves are trusted explicitly in `supervised.py`.
- `models/*.joblib` are pickles. The API loads only the files this pipeline wrote. Never load one that a user uploads.
