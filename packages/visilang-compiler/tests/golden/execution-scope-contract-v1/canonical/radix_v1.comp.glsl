#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer Hist { uint hist[]; };
layout(std430, binding = 1) buffer Morton { uint morton[]; };
layout(std430, binding = 2) buffer Prefix { uint prefix[]; };
layout(std430, binding = 3) buffer MortonTmp { uint morton_tmp[]; };
layout(std430, binding = 4) buffer PrimIndexTmp { uint prim_index_tmp[]; };
layout(std430, binding = 5) buffer PrimIndex { uint prim_index[]; };

layout(std140, binding = 6) uniform UBO {
    uint one;
    uint n;
    uint shift;
} ubo;

void main() {
    uint invocation = gl_GlobalInvocationID.x;
    if (invocation >= ubo.one) return;
    // pass shift 0
    for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin) {
        hist[clear_bin] = 0u;
    }
    for (uint item = 0u; item < ubo.n; ++item) {
        uint key_0 = (morton[item] >> 0u) & 0xFFu;
        hist[key_0] = hist[key_0] + 1u;
    }
    uint sum_0 = 0u;
    for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin) {
        prefix[prefix_bin] = sum_0;
        sum_0 = sum_0 + hist[prefix_bin];
    }
    for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item) {
        uint digit_0 = (morton[scatter_item] >> 0u) & 0xFFu;
        uint rank_0 = prefix[digit_0];
        prefix[digit_0] = rank_0 + 1u;
        morton_tmp[rank_0] = morton[scatter_item];
        prim_index_tmp[rank_0] = prim_index[scatter_item];
    }
    // pass shift 8
    for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin) {
        hist[clear_bin] = 0u;
    }
    for (uint item = 0u; item < ubo.n; ++item) {
        uint key_1 = (morton_tmp[item] >> 8u) & 0xFFu;
        hist[key_1] = hist[key_1] + 1u;
    }
    uint sum_1 = 0u;
    for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin) {
        prefix[prefix_bin] = sum_1;
        sum_1 = sum_1 + hist[prefix_bin];
    }
    for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item) {
        uint digit_1 = (morton_tmp[scatter_item] >> 8u) & 0xFFu;
        uint rank_1 = prefix[digit_1];
        prefix[digit_1] = rank_1 + 1u;
        morton[rank_1] = morton_tmp[scatter_item];
        prim_index[rank_1] = prim_index_tmp[scatter_item];
    }
    // pass shift 16
    for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin) {
        hist[clear_bin] = 0u;
    }
    for (uint item = 0u; item < ubo.n; ++item) {
        uint key_2 = (morton[item] >> 16u) & 0xFFu;
        hist[key_2] = hist[key_2] + 1u;
    }
    uint sum_2 = 0u;
    for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin) {
        prefix[prefix_bin] = sum_2;
        sum_2 = sum_2 + hist[prefix_bin];
    }
    for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item) {
        uint digit_2 = (morton[scatter_item] >> 16u) & 0xFFu;
        uint rank_2 = prefix[digit_2];
        prefix[digit_2] = rank_2 + 1u;
        morton_tmp[rank_2] = morton[scatter_item];
        prim_index_tmp[rank_2] = prim_index[scatter_item];
    }
    // pass shift 24
    for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin) {
        hist[clear_bin] = 0u;
    }
    for (uint item = 0u; item < ubo.n; ++item) {
        uint key_3 = (morton_tmp[item] >> 24u) & 0xFFu;
        hist[key_3] = hist[key_3] + 1u;
    }
    uint sum_3 = 0u;
    for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin) {
        prefix[prefix_bin] = sum_3;
        sum_3 = sum_3 + hist[prefix_bin];
    }
    for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item) {
        uint digit_3 = (morton_tmp[scatter_item] >> 24u) & 0xFFu;
        uint rank_3 = prefix[digit_3];
        prefix[digit_3] = rank_3 + 1u;
        morton[rank_3] = morton_tmp[scatter_item];
        prim_index[rank_3] = prim_index_tmp[scatter_item];
    }
}
