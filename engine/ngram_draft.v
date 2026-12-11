module engine

import math

@[params]
pub struct NgramDraftOptions {
pub mut:
	size_n int = 12
	size_m int = 48
}

// ngram_draft follows the most recent matching suffix in the token history.
// History includes the last token that entered the target sequence.
pub fn ngram_draft(history []int, options NgramDraftOptions) ![]int {
	n, m := options.size_n, options.size_m
	if n < 1 || n > 1024 || m < 1 || m > 1024 {
		return error('n-gram and m-gram sizes must be between 1 and 1024')
	}
	previous := history.len - 1
	if previous <= n + m + 1 {
		return []
	}
	pattern := history[history.len - n..]
	for start := previous - n - 1; start > 0; start-- {
		end := start + n
		if history[start..end] == pattern {
			follow := math.min(m, previous - end)
			return if follow >= n { history[end..end + follow].clone() } else { []int{} }
		}
	}
	return []
}
