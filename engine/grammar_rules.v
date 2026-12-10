module engine

import math

fn merge_grammar_ranges(ranges []GrammarRange) []GrammarRange {
	mut sorted := ranges.clone()
	sorted.sort(a.first < b.first)
	mut merged := []GrammarRange{}
	for bounds in sorted {
		if merged.len > 0 && u64(bounds.first) <= u64(merged.last().last) + 1 {
			previous := merged.last()
			merged[merged.len - 1] = GrammarRange{
				first: previous.first
				last:  math.max(previous.last, bounds.last)
			}
		} else {
			merged << bounds
		}
	}
	return merged
}

fn grammar_ranges_contain(ranges []GrammarRange, value u32) bool {
	for bounds in ranges {
		if value < bounds.first {
			return false
		}
		if value <= bounds.last {
			return true
		}
	}
	return false
}

fn (symbol GrammarSymbol) matches(value u32) bool {
	return grammar_ranges_contain(symbol.ranges, value) != symbol.inverted
}

fn (symbol GrammarSymbol) matches_interval(low u32, high u32) bool {
	if low > high {
		return false
	}
	mut first := low
	for bounds in symbol.ranges {
		if bounds.last < first {
			continue
		}
		if bounds.first > high {
			break
		}
		if !symbol.inverted || bounds.first > first {
			return true
		}
		if bounds.last >= high {
			return false
		}
		first = bounds.last + 1
	}
	return symbol.inverted
}

// Find cycles among the rule references reachable before consuming a terminal.
fn check_grammar_recursion(rules []GrammarRule) ! {
	mut nullable := []bool{len: rules.len}
	for {
		mut changed := false
		for id, rule in rules {
			if nullable[id] {
				continue
			}
			for alternative in rule.alternatives {
				mut empty := true
				for symbol in alternative {
					if symbol.kind != .rule || !nullable[symbol.rule] {
						empty = false
						break
					}
				}
				if empty {
					nullable[id] = true
					changed = true
					break
				}
			}
		}
		if !changed {
			break
		}
	}

	mut starts := [][]int{len: rules.len}
	mut incoming := []int{len: rules.len}
	for id, rule in rules {
		for alternative in rule.alternatives {
			for symbol in alternative {
				if symbol.kind != .rule {
					break
				}
				starts[id] << symbol.rule
				incoming[symbol.rule]++
				if !nullable[symbol.rule] {
					break
				}
			}
		}
	}
	mut ready := []int{}
	for id, count in incoming {
		if count == 0 {
			ready << id
		}
	}
	for i := 0; i < ready.len; i++ {
		for target in starts[ready[i]] {
			incoming[target]--
			if incoming[target] == 0 {
				ready << target
			}
		}
	}
	if ready.len != rules.len {
		return error('GBNF contains left recursion')
	}
}
