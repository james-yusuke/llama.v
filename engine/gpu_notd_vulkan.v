module engine

fn new_vulkan_projector() !Projector {
	return error('the Vulkan backend requires a build with -d vulkan')
}
