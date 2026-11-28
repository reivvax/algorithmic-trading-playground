# Triple-barrier runs. All targets share one OUT folder, so labels and the XGBoost model are computed once
# and reused; each transformer config gets its own checkpoint folder and predictions file.
# Training targets train, then score every model in OUT. Re-run the same target after a kill to resume.
# Override anything: make big OUT=runs/x PATIENCE=3 ARGS="--lr 1e-4" THRESHOLDS="0 0.3"

OUT        ?= runs/tb_5min
RULE       ?= 5min
PATIENCE   ?= 5
THRESHOLDS ?= 0 0.05 0.1 0.2
ARGS       ?=
TRAIN       = uv run python train_triple_barrier.py --out $(OUT) --rule $(RULE) --patience $(PATIENCE) $(ARGS)
EVAL        = uv run python evaluate_triple_barrier.py --out $(OUT) --threshold $(THRESHOLDS)

# transformer configs
CFG_base     =
CFG_big      = --d-model 128 --layers 3 --heads 8 --dropout 0.2
CFG_long     = --window 24h
CFG_big-long = --d-model 128 --layers 3 --heads 8 --dropout 0.2 --window 24h
CFG_reg      = --dropout 0.2 --weight-decay 0.05
CONFIGS      = base big long big-long reg

.PHONY: help check quick evaluate sweep-evaluate sweep base-1min clean-quick $(CONFIGS)

help:            ## list targets
	@grep -E '^[a-z0-9 -]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

check:           ## is the GPU visible to torch?
	uv run python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

quick:           ## CPU smoke test on 2 assets: train + evaluate
	uv run python train_triple_barrier.py --out runs/quick --quick
	uv run python evaluate_triple_barrier.py --out runs/quick --threshold $(THRESHOLDS)

base big long big-long reg:  ## train one transformer config (see CFG_* above), then evaluate everything in OUT
	$(TRAIN) $(CFG_$@)
	$(EVAL)

evaluate sweep-evaluate:  ## score every trained model in OUT at THRESHOLDS (seconds, no training)
	$(EVAL)

sweep:           ## train all configs one after another, then evaluate
	$(foreach c,$(CONFIGS),$(TRAIN) $(CFG_$(c)) &&) true
	$(EVAL)

base-1min:       ## default config on 1-minute bars (separate OUT, slower)
	$(MAKE) base OUT=runs/tb_1min RULE=1min

clean-quick:     ## remove the smoke-test outputs
	rm -rf runs/quick
