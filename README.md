# External evaluation data of the thesis "Pre-Release Performance Risk Prediction in Backend Applications"

This repository contains the data and the script that reproduce the results of the thesis on eight
open-source backend applications:

| Application | Language | Database | Test |
|---|---|---|---|
| ThingsBoard 4.3.1.8 | Java | PostgreSQL | prospective |
| Traccar 6.17.0 | Java | PostgreSQL | prospective |
| Camunda 7.23.0 | Java | PostgreSQL | prospective |
| Eclipse hawkBit 0.8.0 | Java | PostgreSQL | prospective |
| Umbraco 13.16.5 | C# | SQL Server | prospective |
| Apache Fineract 1.16.1 | Java | PostgreSQL | retrospective |
| SimplCommerce (3472ba0) | C# | SQL Server | retrospective |
| nopCommerce 4.60.6 | C# | SQL Server | retrospective |

In the five prospective applications the model scores were recorded before any request was timed.

## Contents

For each application, `data/<application>/` holds three files:

- `request_p95.csv`: the p95 response time (ms) of each measured request at the seven data scales
  (`p95_period1` to `p95_period7`) and the component (controller or resource class) that serves it.
- `features.csv`: the 14 input features of each component, computed from the source code and from the
  SQL recorded at the database server at the smallest data scale, before any mapping.
- `scores.csv`: the model score of each component, recorded before the timing, and the cyclomatic
  complexity of its source file.

`evaluation/evaluate.py` computes the risk labels from the response times and reproduces:

- Table 5.14: the model in the eight applications (hits in the first 30% of the ranking, AUC-PR and the
  endpoint-profile permutation reference);
- Table 5.15: the rankings by single features compared with the model;
- the comparison of Section 5.7.4 between the model and the ranking by the measured p95 at the first
  data scale.

The model itself was trained on the data of an industrial application. Neither the model file nor any
data of that application is part of this repository; the scores are given as they were recorded.

## Usage

```
pip install -r requirements.txt
python evaluation/evaluate.py
```

The permutation reference and the bootstrap use 2,000 repetitions by default (`--reps`); a run takes
about two minutes.
