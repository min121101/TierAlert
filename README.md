# TierAlert

**Firm-Specific Disruption Alerts and Review Decisions in Multi-Tier Supply Networks**

TierAlert identifies the operator affected by a reported disruption, checks its upstream paths to each buyer, and returns a decision with supporting suppliers and paths.

![TierAlert architecture showing supplier entity alignment, LEV event detection, conditional NLI verification, and buyer-specific exposure assessment](assets/tieralert-architecture.png)

*Figure 1. TierAlert traces disruptions from the affected operator to each buyer and determines when to review the alert.*

| Decision | Meaning |
| --- | --- |
| review | Review the affected supplier now. |
| watch | Track a scheduled interruption. |
| skip | No immediate review. |

## Quick start

The offline example uses two fictional reports, a small supplier network and fixed intermediate predictions. Run these commands from the project root with Python 3.12.

~~~sh
python inference.py --mode replay --graph examples/graph.json --reports examples/replay.json --output predictions.json
python evaluate.py predictions.json examples/reference.json
python -m unittest discover -s tests
~~~

## Neural inference

[Setup and weights](weights/README.md) · [Model configuration](configs/default.json)

Run `python restore_weights.py` from the repository root to assemble the verified local checkpoints. The weight bundle contains the LEV-2.6B adapter, its trained pointer head and the NLI adapter. Install the public base models as described in the setup guide. For the benchmark graph, pass the cleaned supplier CSV in place of the example JSON.

~~~sh
python inference.py --mode neural --graph examples/graph.json --reports examples/reports.json --output predictions-neural.json
~~~

Input reports contain an id, English text and a list of buyers. Initial candidates are generated from the supplier directory unless supplied explicitly. The pipeline aligns supplier names, runs four LEV steps, verifies evidence with NLI and checks upstream paths of up to four edges.

## Evaluation

The evaluator reports precision, recall, specificity, accuracy, F1 and MCC for immediate review. Entity recall counts reports once. Supplier attribution and path consistency use true positives with a reference supplier.

Model fitting used separate training and validation documents. The [public benchmark](https://github.com/sara-almahri/supply-chain-disruption-monitoring) and four real-report batches informed rule development and version selection. Their reported scores are final-configuration replays. A separate 20-report sample evaluated temporal routing.
