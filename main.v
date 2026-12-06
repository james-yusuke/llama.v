module main

import math
import os
import rand
import strconv

const usage = 'Usage: llama-v -m MODEL.gguf [options]

  -m, --model PATH       Little-endian GGUF v3 model
  -p, --prompt TEXT      Text to continue (default: empty)
  -n, --n-predict N      Maximum new tokens (default: 32)
  -c, --ctx-size N       Context size in tokens (default: model maximum)
      --temp T          Sampling temperature (default: 0, greedy)
      --seed N          Sampling seed (default: random)
      --gpu             Use VTL Vulkan for matrix-vector products
  -h, --help            Show usage'

struct Options {
mut:
	model       string
	prompt      string
	predict     int = 32
	context     int
	temperature f64
	seed        ?u32
	gpu         bool
	help        bool
}

fn parse_options(args []string) !Options {
	mut opts := Options{}
	for i := 0; i < args.len; i++ {
		arg := args[i]
		match arg {
			'-h', '--help' {
				opts.help = true
				return opts
			}
			'--gpu' { opts.gpu = true }
			'-m', '--model', '-p', '--prompt', '-n', '--n-predict', '-c', '--ctx-size', '--temp',
			'--seed' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				value := args[i]
				match arg {
					'-m', '--model' { opts.model = value }
					'-p', '--prompt' { opts.prompt = value }
					'-n', '--n-predict' { opts.predict = int(strconv.parse_uint(value, 10, 31)!) }
					'-c', '--ctx-size' {
						opts.context = int(strconv.parse_uint(value, 10, 31)!)
						if opts.context == 0 {
							return error('${arg} must be positive')
						}
					}
					'--temp' {
						opts.temperature = strconv.atof64(value)!
						if opts.temperature < 0 || math.is_nan(opts.temperature)
							|| math.is_inf(opts.temperature, 0) {
							return error('--temp must be a finite, non-negative number')
						}
					}
					'--seed' { opts.seed = u32(strconv.parse_uint(value, 10, 32)!) }
					else {}
				}
			}
			else { return error('unknown argument ${arg}') }
		}
	}
	if opts.model == '' {
		return error('specify a model with --model')
	}
	return opts
}

fn sample(mut logits []f32, temperature f64) !int {
	mut best := 0
	for i, logit in logits {
		if math.is_nan(logit) || math.is_inf(logit, 0) {
			return error('inference produced non-finite logits')
		}
		if logit > logits[best] {
			best = i
		}
	}
	if temperature == 0 {
		return best
	}
	maximum := logits[best]
	mut total := f64(0)
	for i, logit in logits {
		logits[i] = f32(math.exp((f64(logit) - maximum) / temperature))
		total += logits[i]
	}
	mut target := rand.f64() * total
	for i, weight in logits {
		target -= weight
		if target < 0 {
			return i
		}
	}
	return best
}

fn run(opts Options) ! {
	if !os.is_file(opts.model) {
		return error('model file not found: ${opts.model}')
	}
	mut mapping := os.mmap_open(opts.model, .read_only)!
	defer {
		mapping.close()
	}
	g := read_gguf(unsafe { mapping.bytes() })!
	model := load_model(&g, opts.gpu)!
	context := if opts.context == 0 { model.config.context } else { opts.context }
	if context > model.config.context {
		return error('--ctx-size exceeds the model context (${model.config.context})')
	}
	prompt := model.tokenizer.encode(opts.prompt, context)!
	if prompt.len == 0 {
		return error('provide a prompt that produces at least one token')
	}
	steps := math.min(opts.predict, context - prompt.len)
	if steps == 0 {
		println(opts.prompt)
		return
	}
	cache_positions := prompt.len + steps - 1
	mut cache := new_cache(model.config, cache_positions)!
	mut backend := if opts.gpu { new_gpu_projector()! } else { Projector(CpuProjector{}) }
	defer {
		backend.close()
	}
	if seed := opts.seed {
		rand.seed([seed, u32(0)])
	}
	mut logits := []f32{}
	for position, id in prompt {
		logits = model.forward(id, position, cache_positions, position == prompt.len - 1,
			mut cache, mut backend)!
	}
	print(opts.prompt)
	flush_stdout()
	for i in 0 .. steps {
		id := sample(mut logits, opts.temperature)!
		if model.tokenizer.is_end(id) {
			break
		}
		print(model.tokenizer.piece(id))
		flush_stdout()
		if i + 1 < steps {
			logits = model.forward(id, prompt.len + i, cache_positions, true, mut cache,
				mut backend)!
		}
	}
	println('')
}

fn main() {
	opts := parse_options(os.args[1..]) or {
		eprintln('llama-v: ${err}\n${usage}')
		exit(2)
	}
	if opts.help {
		println(usage)
		return
	}
	run(opts) or {
		eprintln('llama-v: ${err}')
		exit(1)
	}
}
