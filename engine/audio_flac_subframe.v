module engine

const flac_fixed_coefficients = [
	[i64(0), 0, 0, 0]!,
	[i64(1), 0, 0, 0]!,
	[i64(2), -1, 0, 0]!,
	[i64(3), -3, 1, 0]!,
	[i64(4), -6, 4, -1]!,
]!

fn flac_fits_sample(sample i64, depth int) bool {
	bound := i64(1) << (depth - 1)
	return sample >= -bound && sample < bound
}

fn read_flac_subframe(mut input FlacBits, depth int, mut values []i64) ! {
	header := input.read(8)!
	if header & 0x80 != 0 {
		return error('invalid FLAC subframe header')
	}
	kind := int(header >> 1)
	wasted := if header & 1 != 0 { int(input.unary(u64(depth - 2))!) + 1 } else { 0 }
	width := depth - wasted
	match kind {
		0 {
			value := input.signed(width)!
			for mut sample in values {
				sample = value
			}
		}
		1 {
			for mut sample in values {
				sample = input.signed(width)!
			}
		}
		8...12, 32...63 {
			read_flac_predicted(mut input, kind, width, mut values)!
		}
		else {
			return error('unsupported FLAC subframe type')
		}
	}
	if wasted != 0 {
		scale := i64(1) << wasted
		for mut sample in values {
			sample *= scale
		}
	}
}

fn read_flac_predicted(mut input FlacBits, kind int, width int, mut values []i64) ! {
	fixed := kind < 32
	order := if fixed { kind - 8 } else { kind - 31 }
	if order >= values.len {
		return error('FLAC predictor order exceeds its subframe')
	}
	for i in 0 .. order {
		values[i] = input.signed(width)!
	}
	mut shift := 0
	mut coefficients := [32]i64{}
	if fixed {
		for i in 0 .. order {
			coefficients[i] = flac_fixed_coefficients[order][i]
		}
	} else {
		precision := int(input.read(4)!) + 1
		shift = int(input.signed(5)!)
		if precision == 16 || shift < 0 {
			return error('invalid FLAC LPC precision or shift')
		}
		for i in 0 .. order {
			coefficients[i] = input.signed(precision)!
		}
	}
	read_flac_residual(mut input, order, mut values)!
	for i in order .. values.len {
		// At most 32 terms with 33-bit samples and 15-bit coefficients fit in I64.
		mut prediction := i64(0)
		for j in 0 .. order {
			prediction += coefficients[j] * values[i - j - 1]
		}
		values[i] += prediction >> shift
		if !flac_fits_sample(values[i], width) {
			return error('FLAC prediction exceeded the sample depth')
		}
	}
}

fn read_flac_residual(mut input FlacBits, warmups int, mut residual []i64) ! {
	method := int(input.read(2)!)
	if method > 1 {
		return error('reserved FLAC residual coding method')
	}
	partitions := 1 << int(input.read(4)!)
	stride := residual.len / partitions
	if residual.len % partitions != 0 || stride <= warmups {
		return error('invalid FLAC Rice partition size')
	}
	parameter_bits := 4 + method
	escape := (1 << parameter_bits) - 1
	mut start := warmups
	for partition in 0 .. partitions {
		parameter := int(input.read(parameter_bits)!)
		end := (partition + 1) * stride
		if parameter == escape {
			width := int(input.read(5)!)
			for i in start .. end {
				residual[i] = input.signed(width)!
			}
		} else {
			for i in start .. end {
				// RFC 9639 limits signed residuals to -2147483647 through 2147483647.
				quotient := input.unary(u64(0xffffffff) >> parameter)!
				folded := (quotient << parameter) | input.read(parameter)!
				if folded == 0xffffffff {
					return error('FLAC Rice residual is outside the signed range')
				}
				residual[i] = i64(folded >> 1) ^ -i64(folded & 1)
			}
		}
		start = end
	}
}
