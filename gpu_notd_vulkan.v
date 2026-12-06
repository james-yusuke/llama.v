module main

fn new_gpu_projector() !Projector {
	return error('--gpu requires a build with -d vulkan')
}
