#version 450

layout(local_size_x = 64) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 1) buffer BoundsMinBits { uint _relativity_reduce_bits_bounds_min[3]; };
layout(std430, binding = 2) buffer BoundsMaxBits { uint _relativity_reduce_bits_bounds_max[3]; };

layout(binding = 3) uniform UBO {
    int n;
} ubo;

uint _relativity_float_flip(float f) {
    uint bits = floatBitsToUint(f);
    uint mask = -int(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}
float _relativity_float_unflip(uint bits) {
    uint mask = ((bits >> 31) - 1u) | 0x80000000u;
    return uintBitsToFloat(bits ^ mask);
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(ubo.n)) return;
    vec3 _relativity_reduce_value_bounds_min = (positions[i].xyz - positions[i].w);
    if (!isnan(_relativity_reduce_value_bounds_min.x)) {
        atomicMin(_relativity_reduce_bits_bounds_min[0], _relativity_float_flip(_relativity_reduce_value_bounds_min.x));
    }
    if (!isnan(_relativity_reduce_value_bounds_min.y)) {
        atomicMin(_relativity_reduce_bits_bounds_min[1], _relativity_float_flip(_relativity_reduce_value_bounds_min.y));
    }
    if (!isnan(_relativity_reduce_value_bounds_min.z)) {
        atomicMin(_relativity_reduce_bits_bounds_min[2], _relativity_float_flip(_relativity_reduce_value_bounds_min.z));
    }
    vec3 _relativity_reduce_value_bounds_max = (positions[i].xyz + positions[i].w);
    if (!isnan(_relativity_reduce_value_bounds_max.x)) {
        atomicMax(_relativity_reduce_bits_bounds_max[0], _relativity_float_flip(_relativity_reduce_value_bounds_max.x));
    }
    if (!isnan(_relativity_reduce_value_bounds_max.y)) {
        atomicMax(_relativity_reduce_bits_bounds_max[1], _relativity_float_flip(_relativity_reduce_value_bounds_max.y));
    }
    if (!isnan(_relativity_reduce_value_bounds_max.z)) {
        atomicMax(_relativity_reduce_bits_bounds_max[2], _relativity_float_flip(_relativity_reduce_value_bounds_max.z));
    }
}