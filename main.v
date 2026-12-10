module main

import math
import os
import rand
import strconv

const usage = 'Usage: llama-v -m MODEL.gguf [options]

  -m, --model PATH       Little-endian GGUF v3 model
  -p, --prompt TEXT      Text to continue (default: empty)
  -n, --n-predict N|auto Maximum new tokens (default: 32), or generate to EOS
  -c, --ctx-size N       Context size in tokens (default: model maximum)
      --auto            Same as -n auto, bounded by context and cache size
      --thinking        Start a Qwen3-family thinking turn from a question
      --until-answer    Bound Qwen3-family thinking and continue the answer (default: auto)
      --temp T          Sampling temperature (default: 0, greedy)
      --seed N          Sampling seed (default: random)
      --backend NAME    Use cpu (default), vulkan, or cuda for matrix-vector products
      --gpu             Use the built-in GPU backend (Vulkan takes priority)
  -h, --help            Show usage'

const automatic_tokens = -1

struct Options {
mut:
	model        string
	prompt       string
	predict      ?int
	context      int
	temperature  f64
	seed         ?u32
	backend      Backend
	help         bool
	thinking     bool
	until_answer bool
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
			'--gpu' { opts.backend = .gpu }
			'--auto' { opts.predict = automatic_tokens }
			'--thinking' { opts.thinking = true }
			'--until-answer' { opts.until_answer = true }
			'-m', '--model', '-p', '--prompt', '-n', '--n-predict', '-c', '--ctx-size', '--temp',
			'--seed', '--backend' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				value := args[i]
				match arg {
					'-m', '--model' { opts.model = value }
					'-p', '--prompt' { opts.prompt = value }
					'-n', '--n-predict' {
						opts.predict = if value == 'auto' {
							automatic_tokens
						} else {
							int(strconv.parse_uint(value, 10, 31)!)
						}
					}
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
					'--backend' { opts.backend = parse_backend(value)! }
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
	mut mapping := map_model(opts.model)!
	defer {
		mapping.close()
	}
	g := read_gguf_region(mapping.data, mapping.size)!
	architecture := g.value[string]('general.architecture')!
	prompt_text := prepare_prompt(opts.prompt, architecture, opts.thinking || opts.until_answer)!
	model := load_model(&g, opts.backend != .cpu)!
	mut context := if opts.context == 0 { model.config.context } else { opts.context }
	if context > model.config.context {
		return error('--ctx-size exceeds the model context (${model.config.context})')
	}
	predict := opts.predict or { if opts.until_answer { automatic_tokens } else { 32 } }
	automatic := predict == automatic_tokens
	if automatic {
		// The last generated token is printed without writing it to the cache.
		context = int(math.min(i64(context), model.config.max_cache_positions() + 1))
		if context < 2 {
			return error('inference cache has no room for a prompt and generated tokens')
		}
	}
	prompt := model.tokenizer.encode(prompt_text, context)!
	if prompt.len == 0 {
		return error('provide a prompt that produces at least one token')
	}
	steps := if automatic { context - prompt.len } else { math.min(predict, context - prompt.len) }
	closing := if opts.until_answer { thinking_closure(&model.tokenizer, steps)! } else { []int{} }
	if steps == 0 {
		println(prompt_text)
		if automatic {
			eprintln('llama-v: generation reached the context limit (${context} tokens)')
		}
		return
	}
	cache_positions := prompt.len + steps - 1
	mut cache := new_cache(model.config, cache_positions)!
	mut backend := new_projector(opts.backend)!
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
	print(prompt_text)
	flush_stdout()
	// Leave room for the closing marker and a share of the budget for the answer.
	thinking_steps := math.min(thinking_token_limit, (steps - closing.len) * 3 / 4)
	mut thinking := opts.until_answer
	mut closing_index := -1
	mut answered := false
	mut ended := false
	mut answer_output := AnswerOutput{}
	for i in 0 .. steps {
		if thinking && closing_index == -1 && i >= thinking_steps {
			closing_index = 0
		}
		mut id := if closing_index >= 0 {
			closing[closing_index]
		} else {
			sample(mut logits, opts.temperature)!
		}
		if closing_index == -1 && model.tokenizer.is_end(id) {
			if !thinking {
				ended = true
				break
			}
			closing_index = 0
			id = closing[0]
		}
		piece := model.tokenizer.piece(id)
		mut visible := piece
		mut repeated := false
		if closing_index >= 0 {
			closing_index++
			if closing_index == closing.len {
				closing_index = -1
				thinking = false
			}
		} else if opts.until_answer && model.tokenizer.tokens[id] == thinking_end {
			// Some models repeat the closing marker after generating their answer.
			if answered {
				ended = true
				break
			}
			thinking = false
		} else if opts.until_answer && !thinking {
			answered = answered || piece.trim_space() != ''
			visible, repeated = answer_output.push(id, piece)
		}
		if visible != '' {
			print(visible)
			flush_stdout()
		}
		if repeated {
			ended = true
			eprintln('llama-v: stopped at a repeated answer')
			break
		}
		if i + 1 < steps {
			logits = model.forward(id, prompt.len + i, cache_positions, true, mut cache,
				mut backend)!
		}
	}
	println(answer_output.tail())
	if opts.until_answer && !answered {
		return error('the model stopped before generating an answer after </think>')
	}
	if !ended && (automatic || opts.until_answer) {
		if steps == context - prompt.len {
			eprintln('llama-v: generation reached the context limit (${context} tokens)')
		} else {
			eprintln('llama-v: generation reached the output limit (${steps} tokens)')
		}
	}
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
