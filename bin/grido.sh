#!/bin/bash	

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${BASE}/../lib/based.sh"
source_conf "${BASE}/../local.conf" RUN_DIR

_grido_main() {
	local last=${RUN_DIR}/last
	awk '
	{
		sub(/.train.log$/,"",FILENAME); 
		sub(/.*\//, "", FILENAME); 
		FILES[FILENAME] = 1;
	}

	/trainer - .* Loss:.* vs / {
		gsub(/[\(),]/, "");
		LOSS[FILENAME] = $13;
	}
		
	/Eval PSNR:/ {
		LAST[FILENAME] = $NF;
	}

	END {
		for (name in FILES) {
			hi = LAST[name];
			ho = LOSS[name];

			printf("%5.2f %8.6f %s\n", hi, ho, name);
		}

	} ' ${last}/*/train.log \
	| sort -rn

}

_grido_main ${*}
