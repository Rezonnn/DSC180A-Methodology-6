.PHONY: all data features train test comparison transform report clean model check-model

# This small dataset does not benefit from nested BLAS/OpenMP parallelism.
# Use the same thread configuration for the final and comparison runs.
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

# --- The pipeline ----------------------------------------------------------
all: data features train

data:
	python -m src.ingest

features:
	python -m src.features

train:
	python -m src.train

test:
	python -m pytest tests/ -q

comparison:
	python -m scripts.baseline_metrics

transform:
	python -m scripts.target_transform_experiment

report:
	python -m scripts.finish_report

clean:
	rm -f data/processed/*.parquet reports/metrics.json reports/*.png

# --- The agent model (open weights, local) ----------------------------------
# Builds `bikeshare-coder`: the base model plus a 64k context window, which
# Claude Code needs and Ollama does not give you by default. Pick a larger
# BASE if your machine has the memory (see README.md).
BASE ?= qwen3.5:9b

model:
	ollama pull $(BASE)
	tmp=$$(mktemp); sed "s|^FROM .*|FROM $(BASE)|" model/Modelfile > "$$tmp"; ollama create bikeshare-coder -f "$$tmp"; status=$$?; rm -f "$$tmp"; exit $$status

check-model:
	bash model/check.sh
