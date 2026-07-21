# Pipeline layers use stamp files so that `make train` only rebuilds what
# changed. Raw data is immutable, so each stamp depends on config and the
# layer's source files. `make reset` clears the stamps and starts over.

STAMPS := data/.stamps

.PHONY: bronze silver gold train-sklearn train-pytorch train test lint reset-db reset-ml reset

bronze: $(STAMPS)/bronze
silver: $(STAMPS)/silver
gold: $(STAMPS)/gold

$(STAMPS)/bronze: config.yaml src/config.py src/db.py $(wildcard src/bronze/*.py)
	python -m src.bronze.load_bronze
	@mkdir -p $(STAMPS) && touch $@

$(STAMPS)/silver: $(STAMPS)/bronze $(wildcard src/silver/*.py)
	python -m src.silver.build_silver
	@touch $@

$(STAMPS)/gold: $(STAMPS)/silver $(wildcard src/gold/*.py)
	python -m src.gold.build_gold
	@touch $@

train-sklearn: $(STAMPS)/gold
	python -m src.models.train_sklearn --model all --split all

train-pytorch: $(STAMPS)/gold
	python -m src.models.train_pytorch --model all --split all

train: train-sklearn train-pytorch

test:
	pytest --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/
	basedpyright src/ tests/

reset-db:
	python -m src.db
	rm -rf $(STAMPS)

reset-ml:
	rm -rf mlruns/* models/*

reset: reset-db reset-ml
