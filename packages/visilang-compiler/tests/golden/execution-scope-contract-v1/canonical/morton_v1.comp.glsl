#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 1) writeonly buffer Morton { uint morton[]; };
layout(std430, binding = 2) writeonly buffer PrimIndex { uint prim_index[]; };

layout(std140, binding = 3) uniform UBO {
    uint n;
    vec3 scene_min;
    float scene_scale;
} ubo;

uint expand_bits_shadow(uint v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.n) return;
    vec3 p = (positions[i].xyz - ubo.scene_min) * ubo.scene_scale;
    uint x = uint(clamp(p.x, 0.0, 1023.0));
    uint y = uint(clamp(p.y, 0.0, 1023.0));
    uint z = uint(clamp(p.z, 0.0, 1023.0));
    morton[i] = (expand_bits_shadow(x) << 2u) | (expand_bits_shadow(y) << 1u) | expand_bits_shadow(z);
    prim_index[i] = i;
}
