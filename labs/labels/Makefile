# Triple-barrier runs. All targets share one OUT folder, so labels and the XGBoost model are computed once
# and reused; each transformer config gets its own checkpoint folder and results files.
# Re-run the same target after a kill to resume. Override anything: make big OUT=runs/x PATIENCE=3 ARGS="--lr 1e-4"

OUT      ?= runs/tb_5min
RULE     ?= 5min
PATIENCE ?= 5
ARGS     ?=
RUN       = uv run python run_triple_barrier.py --out $(OUT) --rule $(RULE) --patience $(PATIENCE) $(ARGS)

.PHONY: help check quick base big long big-long reg thresholds sweep base-1min clean-quick

help:          ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

check:         ## is the GPU visible to torch?
	uv run python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

quick:         ## CPU smoke test on 2 assets (a few minutes)
	uv run python run_triple_barrier.py --out runs/quick --quick

base:          ## default transformer: d_model 64, 2 layers, 5h window
	$(RUN)

big:           ## wider and deeper: d_model 128, 3 layers, 8 heads, more dropout
	$(RUN) --d-model 128 --layers 3 --heads 8 --dropout 0.2

long:          ## default size, 24h window (288 bars)
	$(RUN) --window 24h

big-long:      ## big + 24h window
	$(RUN) --d-model 128 --layers 3 --heads 8 --dropout 0.2 --window 24h

reg:           ## default size, stronger regularization
	$(RUN) --dropout 0.2 --weight-decay 0.05

thresholds:    ## re-evaluate the base config trading only when confident (models cached: ~1 min each)
	for t in 0.05 0.1 0.2; do $(RUN) --threshold $$t; done

sweep: base big long big-long reg thresholds  ## everything above, one after another

base-1min:     ## default config on 1-minute bars (separate OUT, slower)
	uv run python run_triple_barrier.py --out runs/tb_1min --rule 1min --patience $(PATIENCE) $(ARGS)

clean-quick:   ## remove the smoke-test outputs
	rm -rf runs/quick
