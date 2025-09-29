export PYTHONPATH := src

.PHONY: all data nlp features train backtest report clean

all: data nlp features train backtest report

data:
	@if [ ! -f data/raw/fred_monthly.parquet ]; then \
		echo "Fetching FRED data..."; \
		uv run python -m macrotones.data.fetch_fred; \
	else \
		echo "FRED data already exists, skipping..."; \
	fi
	uv run python -m macrotones.data.fetch_ff
	uv run python -m macrotones.data.fetch_fomc

nlp:
	uv run python -m macrotones.nlp.finbert_scoring

features:
	uv run python -m macrotones.features.dataset

train:
	uv run python -m macrotones.models.train

backtest:
	uv run python -m macrotones.backtest.engine

report:
	uv run python -m macrotones.backtest.reports

clean:
	rm -rf data/interim/* data/processed/*
