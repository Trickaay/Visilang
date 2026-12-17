#version 450

layout(local_size_x = 64) in;

layout(std430, binding = 0) readonly buffer Candidate_cell_ids { uint candidate_cell_ids[]; };
layout(std430, binding = 1) readonly buffer Occupancy { uint occupancy[]; };
layout(std430, binding = 2) buffer Active_cell_ids { uint active_cell_ids[]; };
layout(std430, binding = 3) buffer Active_count { uint active_count[]; };

layout(binding = 4) uniform UBO {
    uint count;
} ubo;

void main() {
    if (gl_GlobalInvocationID.x != 0u) return;
    uint emitted = 0u;
    for (uint i = 0u; i < ubo.count; ++i) {
        uint selector = occupancy[i];
        if (selector != 0u) {
            active_cell_ids[emitted] = candidate_cell_ids[i];
            ++emitted;
        }
    }
    active_count[0] = emitted;
}