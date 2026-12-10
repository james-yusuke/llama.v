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
