# Model setup

Use Python 3.12. Download the entire repository, including all 18 files under weights/parts. In the project root, run:

~~~sh
python restore_weights.py
python check_weights.py
~~~

The manifest checks the two task adapters, their configurations and the LEV pointer head before loading. The public bases are ByteDance/Ouro-2.6B, MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33 and BAAI/bge-small-en-v1.5. The loader merges the NLI adapter in FP32 before conversion to the inference dtype.

## Linux installation

The LEV/NLI runner and SEA worker use separate environments to match their respective Transformers versions. Run from the project root. The base download uses Hugging Face Hub and requires network access.

~~~sh
python3.12 -m venv .main
python3.12 -m venv .sea
.main/bin/python -m pip install -r requirements.txt
.sea/bin/python -m pip install -r requirements-sea.txt
source .main/bin/activate
export TIERALERT_SEA_PYTHON="$PWD/.sea/bin/python"
python check_weights.py --fetch-bases
python check_weights.py --check-bases
python inference.py --mode neural --graph examples/graph.json --reports examples/reports.json --output neural.json
~~~

The default device is CUDA. Add --device cpu for CPU inference. Keep the same HF_HOME for setup and inference. The base downloader selects the pinned Ouro revision and checks the BGE and DeBERTa model file hashes. LEV is installed from [OpenLAIR/lev](https://github.com/OpenLAIR/lev). The example inputs and output schema are under examples/. Choose a new output filename on each run.

## Input and scoring

- Graph input can be supplychainKG_clean.csv from the [benchmark repository](https://github.com/sara-almahri/supply-chain-disruption-monitoring) or JSON with company profiles and ordered buyer–supplier pairs. The standalone runner traverses the graph in memory. The paper's latency measurements use the original service deployment.
- Only review counts as an immediate alert. The response includes candidate names, explicit suppliers, matched paths and endpoints. The reference file is read by evaluate.py separately.
- Undefined ratios are reported as null. For a paired attribution analysis, restrict both prediction files and the references to the same common true positives.
- The replay example tests decision logic with fixed inputs. Use neural mode to run the models. The evaluation scope is described in the project README.
