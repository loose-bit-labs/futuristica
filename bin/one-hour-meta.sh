#!/bin/bash	

_one_hour_meta_main() {
	local times=${1-1}
	export OUTER_STEPS=50105
	let OUTER_STEPS=${OUTER_STEPS}*times

	export LOSS_FNS=huber 
	export COLORSPACES=ycbcr 
	export MAPPINGS=polar 
	export MODEL_COUNTS=6 
	./bin/run-meta-train-grid | tee logs/tmp-run-meta-train-grid-$(ts.sh)
}

_one_hour_meta_main ${*}
