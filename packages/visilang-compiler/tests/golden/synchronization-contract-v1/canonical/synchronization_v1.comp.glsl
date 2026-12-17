#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer Hist { uint hist[]; };
layout(std430, binding = 1) readonly buffer Morton { uint morton[]; };
layout(std140, binding = 2) uniform Parameters { uint n; uint shift; } parameters;

shared uint bins[256];

void main() {
    uint lane = gl_LocalInvocationIndex;
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint bin = lane + stripe * 64u;
        bins[bin] = 0u;
    }
    memoryBarrierShared();
    barrier();
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint item = lane + stripe * 64u;
        if (item < parameters.n) {
            uint key = (morton[item] >> parameters.shift) & 255u;
            atomicAdd(bins[key], 1u);
        }
    }
    memoryBarrierShared();
    barrier();
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint bin = lane + stripe * 64u;
        hist[bin] = bins[bin];
    }
}
