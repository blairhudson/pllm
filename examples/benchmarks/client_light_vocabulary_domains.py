"""Quote exact public comparison domains on the full wide vocabulary fixture."""

import json

from pllm.metrics.shared_vocabulary_domains_probe import run_vocabulary_domain_quote

if __name__ == "__main__":
    print(json.dumps(run_vocabulary_domain_quote(), indent=2))
