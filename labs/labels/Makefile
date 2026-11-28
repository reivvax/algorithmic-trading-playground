# Triple-barrier runs. Settings live in config.json ("defaults" + named "runs"); a target trains that run,
# then scores every model in its "out" folder. Re-run the same target after a kill to resume.
# Other runs in config.json (base, big, big-long, reg: the transformer sweep) can be trained with
# `make train RUN=<name>`, or added to CONFIGS.
# Override evaluation: make evaluate RUN=long THRESHOLDS="0 0.3" COSTS="0 10"

CONFIG     ?= config.json
RUN        ?= long
THRESHOLDS ?= 0 0.05 0.1 0.2
COSTS      ?= 0 2 5
TRAIN       = uv run python train_triple_barrier.py --config $(CONFIG)
EVAL        = uv run python evaluate_triple_barrier.py --config $(CONFIG)
EVAL_OPTS   = --threshold $(THRESHOLDS) --cost $(COSTS)   # after the run name: list options would swallow it

CONFIGS     = long long-1min

.PHONY: help check quick train evaluate sweep clean-quick $(CONFIGS)

help:            ## list targets
	@grep -E '^[$$()a-zA-Z0-9 -]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

check:           ## is the GPU visible to torch?
	uv run python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

$(CONFIGS) quick:  ## train that run from config.json (quick = CPU smoke test), then evaluate its folder
	$(TRAIN) $@
	$(EVAL) $@ $(EVAL_OPTS)

train:           ## train any run from config.json: make train RUN=big
	$(TRAIN) $(RUN)

evaluate:        ## score every trained model in RUN's folder at THRESHOLDS x COSTS (seconds, no training)
	$(EVAL) $(RUN) $(EVAL_OPTS)

sweep:           ## train every run in CONFIGS, evaluating each folder
	$(foreach c,$(CONFIGS),$(TRAIN) $(c) && $(EVAL) $(c) $(EVAL_OPTS) &&) true

clean-quick:     ## remove the smoke-test outputs
	rm -rf runs/quick
