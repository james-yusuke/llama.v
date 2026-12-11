module engine

import math

// The pinned upstream CPU samplers use the 32-bit MT19937 engine.
// V's rand.mt19937 exposes MT19937-64, which has a different sequence.
struct SamplerRng {
mut:
	state [624]u32
	next  int = 624
}

@[ignore_overflow]
fn (mut rng SamplerRng) seed(value u32) {
	rng.state[0] = value
	for i in 1 .. rng.state.len {
		previous := rng.state[i - 1]
		rng.state[i] = u32(1812433253) * (previous ^ (previous >> 30)) + u32(i)
	}
	rng.next = rng.state.len
}

fn (mut rng SamplerRng) word() u32 {
	if rng.next == rng.state.len {
		for i in 0 .. rng.state.len {
			bits := (rng.state[i] & u32(0x80000000)) |
				(rng.state[(i + 1) % rng.state.len] & u32(0x7fffffff))
			twist := if bits & 1 == 0 { u32(0) } else { u32(0x9908b0df) }
			rng.state[i] = rng.state[(i + 397) % rng.state.len] ^ (bits >> 1) ^ twist
		}
		rng.next = 0
	}
	mut bits := rng.state[rng.next]
	rng.next++
	bits ^= bits >> 11
	bits ^= (bits << 7) & u32(0x9d2c5680)
	bits ^= (bits << 15) & u32(0xefc60000)
	return bits ^ (bits >> 18)
}

fn (mut rng SamplerRng) uniform_f64() f64 {
	low := u64(rng.word())
	high := u64(rng.word())
	value := f64((high << 32) | low) * (1.0 / 18446744073709551616.0)
	return math.min(value, 0.9999999999999999)
}

fn (mut rng SamplerRng) uniform_f32() f32 {
	return math.min(f32(rng.word()) * f32(1.0 / 4294967296.0), f32(0.9999999403953552))
}
