#ifndef LLAMA_V_METAL_ABI_H
#define LLAMA_V_METAL_ABI_H

// The system header uses Objective-C syntax. V calls through the C runtime.
extern void *MTLCreateSystemDefaultDevice(void);

#endif
