#!/usr/bin/env python3
"""
Adaptive Speculative Decoding with dynamic draft token selection
for Strata 2x B580 (asymmetric x8/x4 PCIe) to maximize token generation throughput.
"""
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

class AdaptiveSpecDecode:
    def __init__(self, target_tok_s: float = 50.0, max_draft_tokens: int = 16):
        self.target_tok_s = target_tok_s
        self.max_draft_tokens = max_draft_tokens
        self.current_draft_n_max = 8
        self.current_min_p = 0.3
        self._token_history = []
        self._throughput_history = []

    def adaptive_draft_n_max(self, acceptance_rate: float, current_tok_s: float) -> int:
        """
        Adaptively adjust draft N-max based on acceptance rate and throughput.
        Higher acceptance -> more draft tokens; lower -> reduce.
        """
        # Increase draft tokens if acceptance rate is high and throughput is low
        if acceptance_rate > 0.8 and current_tok_s < self.target_tok_s * 0.5:
            self.current_draft_n_max = min(self.max_draft_tokens, self.current_draft_n_max * 2)
        elif acceptance_rate < 0.6 or current_tok_s >= self.target_tok_s * 0.8:
            self.current_draft_n_max = max(1, self.current_draft_n_max // 2)
        return self.current_draft_n_max

    def adaptive_min_p(self, acceptance_rate: float) -> float:
        """Adaptively adjust min-p threshold for draft sampling."""
        if acceptance_rate > 0.85:
            return 0.2  # More aggressive
        elif acceptance_rate < 0.7:
            return 0.4  # Less aggressive
        return self.current_min_p

    def select_draft_tokens(self, prompt_tokens: List[int], acceptance_rate: float) -> Tuple[int, float]:
        """Select draft token count and min-p for current step."""
        n_max = self.adaptive_draft_n_max(acceptance_rate, 0.0)  # throughput passed externally
        min_p = self.adaptive_min_p(acceptance_rate)
        return n_max, min_p

def main():
    asm = AdaptiveSpecDecode(target_tok_s=50.0, max_draft_tokens=16)
    print(json.dumps({
        "target_tok_s": asm.target_tok_s,
        "max_draft_tokens": asm.max_draft_tokens,
        "current_draft_n_max": asm.current_draft_n_max,
        "current_min_p": asm.current_min_p,
        "method": "adaptive acceptance-rate-driven draft selection"
    }, indent=2))

if __name__ == "__main__":
    main()
