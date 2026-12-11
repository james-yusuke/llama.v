module engine

import math
import vtl

fn test_moe_normalizes_weights_over_the_selected_experts() ! {
	routes := route_experts([f32(-100), 1, 2, 0], 2)!
	assert routes[0].id == 2
	assert routes[1].id == 1
	assert math.abs(routes[0].weight - 0.7310586) < 0.000001
	assert math.abs(routes[0].weight + routes[1].weight - 1) < 0.000001
	tied := route_experts([f32(2), 2, 2], 2)!
	assert tied[0].id == 0
	assert tied[1].id == 1
	assert tied[0].weight == 0.5 && tied[1].weight == 0.5
}

fn test_moe_projects_only_the_selected_expert() ! {
	router_weights := vtl.from_array([f32(-1), 6, -4], [3, 1])!
	router := &WeightMatrix{ rows: 3, cols: 1, dense: router_weights }
	unit := &WeightMatrix{ rows: 1, cols: 1, dense: vtl.from_array([f32(1)], [1, 1])! }
	selected := DenseFfn{ gate: unit, up: unit, down: unit }
	// A projection through either unselected expert would reject this input width.
	wrong_width := &WeightMatrix{ rows: 1, cols: 2 }
	unused := DenseFfn{ gate: wrong_width, up: wrong_width, down: wrong_width }
	ffn := MoeFfn{ router: router, experts: [unused, selected, unused] }
	mut backend := Projector(CpuProjector{})
	result := ffn.project([f32(1)], Config{ experts_used: 1, expert_scale: 2 }, mut backend)!
	assert math.abs(result[0] - 1.4621172) < 0.000001
}

fn test_gemma4_moe_scales_router_inputs_and_combines_normalized_experts() ! {
	router := &WeightMatrix{
		rows:  3
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1, 0, 0.75], [3, 2])!
	}
	gate := &WeightMatrix{ rows: 1, cols: 2, dense: vtl.from_array([f32(1), 0], [1, 2])! }
	up := &WeightMatrix{ rows: 1, cols: 2, dense: vtl.from_array([f32(0), 1], [1, 2])! }
	fused := &WeightMatrix{
		rows:  2
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1], [
			2,
			2,
		])!
	}
	dense_down := &WeightMatrix{
		rows:  2
		cols:  1
		dense: vtl.from_array([f32(1), 2], [
			2,
			1,
		])!
	}
	down_first := &WeightMatrix{
		rows:   2
		cols:   1
		dense:  vtl.from_array([f32(1), 0], [2, 1])!
		scales: [f32(2)]
	}
	down_second := &WeightMatrix{
		rows:   2
		cols:   1
		dense:  vtl.from_array([f32(0), 1], [2, 1])!
		scales: [f32(0.5)]
	}
	// Expert zero would reject the input width if the unscaled router selected it.
	wrong := &WeightMatrix{ rows: 1, cols: 3 }
	ffn := Gemma4Moe{
		shared:       DenseFfn{ gate: gate, up: up, down: dense_down, use_gelu: true }
		routed:       MoeFfn{
			router:  router
			experts: [DenseFfn{ gate: wrong, up: wrong, down: wrong },
				DenseFfn{ gate: gate, up: up, down: down_first, use_gelu: true },
				DenseFfn{ up: fused, down: down_second, use_gelu: true }]
		}
		router_scale: [f32(0.25), 2]
		routed_norm:  [f32(2), 0.5]
		shared_post:  [f32(1), 0.5]
		routed_post:  [f32(0.5), 1.5]
	}
	epsilon := f32(0.000001)
	embedding_scale := math.sqrtf(2)
	c := Config{ dim: 2, experts_used: 2, expert_scale: 1, epsilon: epsilon, gemma: GemmaConfig{ embedding_scale: embedding_scale } }
	mut backend := ProjectorHandle{ projector: CpuProjector{} }
	actual := ffn.project([f32(1), 1], [f32(2), 1], c, mut backend)!
	rms := 1 / math.sqrtf(2.5 + epsilon)
	first_weight := f32(1) / (1 + f32(math.exp(-0.5 * rms / embedding_scale)))
	activation := gelu_with_half_rounding(4 * rms) * 0.5 * rms
	a := 2 * activation * first_weight
	b := 0.5 * activation * (1 - first_weight)
	routed_scale := 1 / math.sqrtf((a * a + b * b) / 2 + epsilon)
	s := gelu_with_half_rounding(1)
	shared := s / math.sqrtf(2.5 * s * s + epsilon)
	assert math.abs(actual[0] - (shared + a * routed_scale * 0.5)) < 0.00001
	assert math.abs(actual[1] - (shared + b * routed_scale * 1.5)) < 0.00001
}
