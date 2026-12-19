"""Quote exact public output-head compaction using generated vocabulary fixtures."""

import json

from pllm.metrics.shared_vocabulary_compaction_probe import run_vocabulary_compaction_quote


if __name__ == "__main__":
    print(json.dumps(run_vocabulary_compaction_quote(), indent=2))
