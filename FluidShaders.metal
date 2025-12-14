//
//  FluidShaders.metal
//  Navier-Stokes Fluid Simulation
//
//  Metal compute shaders for GPU-accelerated fluid dynamics
//

#include <metal_stdlib>
using namespace metal;

#pragma mark - Shared Structures

struct FluidParams {
    uint width;
    uint height;
    float dx;              // Grid spacing
    float dt;              // Time step
    float viscosity;       // Kinematic viscosity
    float diffusion;       // Dye diffusion rate
    float dissipation;     // Velocity dissipation
    float dyeDissipation;  // Dye dissipation
    uint jacobiIterations; // Pressure solver iterations
    float vorticityStrength;
};

struct FluidImpulse {
    float2 position;   // Normalized [0,1]
    float2 velocity;
    float3 color;
    float radius;
    float density;
};

#pragma mark - Utility Functions

// Bilinear interpolation for float2 textures
inline float2 sampleBilinear(texture2d<float, access::sample> tex,
                              sampler s,
                              float2 uv) {
    return tex.sample(s, uv).xy;
}

// Bilinear interpolation for float4 textures
inline float4 sampleBilinear4(texture2d<float, access::sample> tex,
                               sampler s,
                               float2 uv) {
    return tex.sample(s, uv);
}

// Clamp coordinates to grid
inline uint2 clampCoord(int2 coord, uint width, uint height) {
    return uint2(clamp(coord.x, 0, int(width) - 1),
                 clamp(coord.y, 0, int(height) - 1));
}

// Convert grid coordinates to normalized UV
inline float2 gridToUV(uint2 gid, uint width, uint height) {
    return (float2(gid) + 0.5f) / float2(width, height);
}

// Convert normalized UV to grid coordinates
inline float2 uvToGrid(float2 uv, uint width, uint height) {
    return uv * float2(width, height) - 0.5f;
}

#pragma mark - Advection Kernel
// Semi-Lagrangian advection: trace particle backwards and sample

kernel void advectKernel(texture2d<float, access::sample> velocity [[texture(0)]],
                          texture2d<float, access::sample> quantity [[texture(1)]],
                          texture2d<float, access::write> output [[texture(2)]],
                          constant FluidParams &params [[buffer(0)]],
                          constant float &dissipation [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    constexpr sampler linearSampler(coord::normalized,
                                    address::clamp_to_edge,
                                    filter::linear);

    // Current position in UV space
    float2 uv = gridToUV(gid, params.width, params.height);

    // Sample velocity at current position
    float2 vel = velocity.sample(linearSampler, uv).xy;

    // Trace backwards in time (semi-Lagrangian)
    // Scale velocity by grid size and time step
    float2 prevUV = uv - vel * params.dt * params.dx;

    // Sample quantity at previous position
    float4 sampledQuantity = quantity.sample(linearSampler, prevUV);

    // Apply dissipation
    output.write(sampledQuantity * dissipation, gid);
}

#pragma mark - Divergence Kernel
// Compute divergence of velocity field: div(u) = du/dx + dv/dy

kernel void divergenceKernel(texture2d<float, access::read> velocity [[texture(0)]],
                              texture2d<float, access::write> divergence [[texture(1)]],
                              constant FluidParams &params [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Sample neighboring velocities
    uint2 left = clampCoord(int2(gid) + int2(-1, 0), params.width, params.height);
    uint2 right = clampCoord(int2(gid) + int2(1, 0), params.width, params.height);
    uint2 bottom = clampCoord(int2(gid) + int2(0, -1), params.width, params.height);
    uint2 top = clampCoord(int2(gid) + int2(0, 1), params.width, params.height);

    float uLeft = velocity.read(left).x;
    float uRight = velocity.read(right).x;
    float vBottom = velocity.read(bottom).y;
    float vTop = velocity.read(top).y;

    // Central difference for divergence
    float div = 0.5f * ((uRight - uLeft) + (vTop - vBottom));

    divergence.write(float4(div, 0.0f, 0.0f, 0.0f), gid);
}

#pragma mark - Jacobi Iteration Kernel
// Solve Poisson equation for pressure: ∇²p = div(u)
// Using Jacobi iteration: p_new = (p_left + p_right + p_bottom + p_top - dx² * div) / 4

kernel void jacobiKernel(texture2d<float, access::read> pressure [[texture(0)]],
                          texture2d<float, access::read> divergence [[texture(1)]],
                          texture2d<float, access::write> pressureOut [[texture(2)]],
                          constant FluidParams &params [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Sample neighboring pressures
    uint2 left = clampCoord(int2(gid) + int2(-1, 0), params.width, params.height);
    uint2 right = clampCoord(int2(gid) + int2(1, 0), params.width, params.height);
    uint2 bottom = clampCoord(int2(gid) + int2(0, -1), params.width, params.height);
    uint2 top = clampCoord(int2(gid) + int2(0, 1), params.width, params.height);

    float pLeft = pressure.read(left).x;
    float pRight = pressure.read(right).x;
    float pBottom = pressure.read(bottom).x;
    float pTop = pressure.read(top).x;

    float div = divergence.read(gid).x;

    // Jacobi iteration
    float alpha = -1.0f;  // -dx²
    float beta = 0.25f;   // 1/4

    float pNew = (pLeft + pRight + pBottom + pTop + alpha * div) * beta;

    pressureOut.write(float4(pNew, 0.0f, 0.0f, 0.0f), gid);
}

#pragma mark - Gradient Subtraction Kernel
// Make velocity divergence-free: u_new = u - ∇p

kernel void gradientSubtractKernel(texture2d<float, access::read> velocity [[texture(0)]],
                                    texture2d<float, access::read> pressure [[texture(1)]],
                                    texture2d<float, access::write> velocityOut [[texture(2)]],
                                    constant FluidParams &params [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Sample neighboring pressures
    uint2 left = clampCoord(int2(gid) + int2(-1, 0), params.width, params.height);
    uint2 right = clampCoord(int2(gid) + int2(1, 0), params.width, params.height);
    uint2 bottom = clampCoord(int2(gid) + int2(0, -1), params.width, params.height);
    uint2 top = clampCoord(int2(gid) + int2(0, 1), params.width, params.height);

    float pLeft = pressure.read(left).x;
    float pRight = pressure.read(right).x;
    float pBottom = pressure.read(bottom).x;
    float pTop = pressure.read(top).x;

    // Compute pressure gradient
    float2 gradient = 0.5f * float2(pRight - pLeft, pTop - pBottom);

    // Subtract gradient from velocity
    float2 vel = velocity.read(gid).xy;
    float2 newVel = vel - gradient;

    velocityOut.write(float4(newVel, 0.0f, 0.0f), gid);
}

#pragma mark - Vorticity Kernel
// Compute vorticity (curl of velocity in 2D): ω = dv/dx - du/dy

kernel void vorticityKernel(texture2d<float, access::read> velocity [[texture(0)]],
                             texture2d<float, access::write> vorticity [[texture(1)]],
                             constant FluidParams &params [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Sample neighboring velocities
    uint2 left = clampCoord(int2(gid) + int2(-1, 0), params.width, params.height);
    uint2 right = clampCoord(int2(gid) + int2(1, 0), params.width, params.height);
    uint2 bottom = clampCoord(int2(gid) + int2(0, -1), params.width, params.height);
    uint2 top = clampCoord(int2(gid) + int2(0, 1), params.width, params.height);

    float uBottom = velocity.read(bottom).x;
    float uTop = velocity.read(top).x;
    float vLeft = velocity.read(left).y;
    float vRight = velocity.read(right).y;

    // Curl in 2D (scalar)
    float curl = 0.5f * ((vRight - vLeft) - (uTop - uBottom));

    vorticity.write(float4(curl, 0.0f, 0.0f, 0.0f), gid);
}

#pragma mark - Vorticity Confinement Kernel
// Apply vorticity confinement force to enhance small-scale vortices

kernel void vorticityForceKernel(texture2d<float, access::read> velocity [[texture(0)]],
                                  texture2d<float, access::read> vorticity [[texture(1)]],
                                  texture2d<float, access::write> velocityOut [[texture(2)]],
                                  constant FluidParams &params [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Sample neighboring vorticity magnitudes
    uint2 left = clampCoord(int2(gid) + int2(-1, 0), params.width, params.height);
    uint2 right = clampCoord(int2(gid) + int2(1, 0), params.width, params.height);
    uint2 bottom = clampCoord(int2(gid) + int2(0, -1), params.width, params.height);
    uint2 top = clampCoord(int2(gid) + int2(0, 1), params.width, params.height);

    float vLeft = abs(vorticity.read(left).x);
    float vRight = abs(vorticity.read(right).x);
    float vBottom = abs(vorticity.read(bottom).x);
    float vTop = abs(vorticity.read(top).x);
    float vCenter = vorticity.read(gid).x;

    // Compute gradient of vorticity magnitude
    float2 eta = float2(vRight - vLeft, vTop - vBottom);
    float etaLen = length(eta);

    if (etaLen > 0.0001f) {
        eta = normalize(eta);

        // Vorticity confinement force
        // Force is perpendicular to vorticity gradient
        float2 force = float2(eta.y, -eta.x) * vCenter * params.vorticityStrength * params.dt;

        float2 vel = velocity.read(gid).xy;
        vel += force;

        velocityOut.write(float4(vel, 0.0f, 0.0f), gid);
    } else {
        velocityOut.write(velocity.read(gid), gid);
    }
}

#pragma mark - Add Impulse Kernel
// Add velocity impulse at a position

kernel void addImpulseKernel(texture2d<float, access::read> velocity [[texture(0)]],
                              texture2d<float, access::write> velocityOut [[texture(1)]],
                              constant FluidParams &params [[buffer(0)]],
                              constant FluidImpulse &impulse [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    float2 uv = gridToUV(gid, params.width, params.height);
    float2 vel = velocity.read(gid).xy;

    // Distance from impulse center
    float2 diff = uv - impulse.position;
    diff.x *= float(params.width) / float(params.height);  // Aspect ratio correction

    float dist = length(diff);
    float influence = exp(-dist * dist / (impulse.radius * impulse.radius));

    vel += impulse.velocity * influence;

    velocityOut.write(float4(vel, 0.0f, 0.0f), gid);
}

#pragma mark - Add Dye Kernel
// Add dye (color) at a position

kernel void addDyeKernel(texture2d<float, access::read> dye [[texture(0)]],
                          texture2d<float, access::write> dyeOut [[texture(1)]],
                          constant FluidParams &params [[buffer(0)]],
                          constant FluidImpulse &impulse [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    float2 uv = gridToUV(gid, params.width, params.height);
    float4 currentDye = dye.read(gid);

    // Distance from impulse center
    float2 diff = uv - impulse.position;
    diff.x *= float(params.width) / float(params.height);

    float dist = length(diff);
    float influence = exp(-dist * dist / (impulse.radius * impulse.radius));

    // Add dye with density
    float3 addedDye = impulse.color * impulse.density * influence;
    currentDye.rgb += addedDye;
    currentDye.a = max(currentDye.a, influence * impulse.density);

    dyeOut.write(currentDye, gid);
}

#pragma mark - Boundary Kernel
// Apply boundary conditions (walls)

kernel void boundaryKernel(texture2d<float, access::read> input [[texture(0)]],
                            texture2d<float, access::write> output [[texture(1)]],
                            constant FluidParams &params [[buffer(0)]],
                            constant float &scale [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Check if we're at a boundary
    bool isBoundary = (gid.x == 0 || gid.x == params.width - 1 ||
                       gid.y == 0 || gid.y == params.height - 1);

    if (isBoundary) {
        // Sample from interior cell
        int2 interiorOffset = int2(0);
        if (gid.x == 0) interiorOffset.x = 1;
        else if (gid.x == params.width - 1) interiorOffset.x = -1;
        if (gid.y == 0) interiorOffset.y = 1;
        else if (gid.y == params.height - 1) interiorOffset.y = -1;

        uint2 interiorCoord = uint2(int2(gid) + interiorOffset);
        float4 interiorValue = input.read(interiorCoord);

        output.write(interiorValue * scale, gid);
    } else {
        output.write(input.read(gid), gid);
    }
}

#pragma mark - Clear Kernel

kernel void clearKernel(texture2d<float, access::write> tex [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    tex.write(float4(0.0f), gid);
}

#pragma mark - Copy Kernel

kernel void copyKernel(texture2d<float, access::read> input [[texture(0)]],
                        texture2d<float, access::write> output [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    output.write(input.read(gid), gid);
}

#pragma mark - Visualization Shaders

// Vertex shader for fullscreen quad
struct VisualizationVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

vertex VisualizationVertexOut fluidVisualizationVertex(uint vertexID [[vertex_id]]) {
    VisualizationVertexOut out;

    // Fullscreen triangle
    float2 positions[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f)
    };

    float2 texCoords[3] = {
        float2(0.0f, 1.0f),
        float2(2.0f, 1.0f),
        float2(0.0f, -1.0f)
    };

    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.texCoord = texCoords[vertexID];

    return out;
}

// Fragment shader - render dye field
fragment float4 fluidDyeFragment(VisualizationVertexOut in [[stage_in]],
                                  texture2d<float, access::sample> dyeTexture [[texture(0)]],
                                  sampler textureSampler [[sampler(0)]]) {
    float4 dye = dyeTexture.sample(textureSampler, in.texCoord);

    // Tonemap and gamma correct
    float3 color = dye.rgb;
    color = color / (color + 1.0f);  // Reinhard tonemap
    color = pow(color, 1.0f / 2.2f);  // Gamma correction

    return float4(color, 1.0f);
}

// Fragment shader - render velocity as color
fragment float4 fluidVelocityFragment(VisualizationVertexOut in [[stage_in]],
                                       texture2d<float, access::sample> velocityTexture [[texture(0)]],
                                       sampler textureSampler [[sampler(0)]]) {
    float2 vel = velocityTexture.sample(textureSampler, in.texCoord).xy;

    // Map velocity to color
    float speed = length(vel);
    float2 dir = speed > 0.001f ? normalize(vel) : float2(0.0f);

    // Color based on direction and speed
    float3 color;
    color.r = 0.5f + 0.5f * dir.x;
    color.g = 0.5f + 0.5f * dir.y;
    color.b = saturate(speed * 10.0f);

    return float4(color, 1.0f);
}

// Fragment shader - render pressure as color
fragment float4 fluidPressureFragment(VisualizationVertexOut in [[stage_in]],
                                       texture2d<float, access::sample> pressureTexture [[texture(0)]],
                                       sampler textureSampler [[sampler(0)]]) {
    float pressure = pressureTexture.sample(textureSampler, in.texCoord).x;

    // Map pressure to color (blue = negative, red = positive)
    float3 color;
    if (pressure > 0.0f) {
        color = float3(saturate(pressure * 5.0f), 0.0f, 0.0f);
    } else {
        color = float3(0.0f, 0.0f, saturate(-pressure * 5.0f));
    }

    return float4(color, 1.0f);
}

// Fragment shader - render vorticity
fragment float4 fluidVorticityFragment(VisualizationVertexOut in [[stage_in]],
                                        texture2d<float, access::sample> vorticityTexture [[texture(0)]],
                                        sampler textureSampler [[sampler(0)]]) {
    float vorticity = vorticityTexture.sample(textureSampler, in.texCoord).x;

    // Map vorticity to color (cyan = CCW, magenta = CW)
    float3 color;
    if (vorticity > 0.0f) {
        color = float3(0.0f, saturate(vorticity * 20.0f), saturate(vorticity * 20.0f));
    } else {
        color = float3(saturate(-vorticity * 20.0f), 0.0f, saturate(-vorticity * 20.0f));
    }

    return float4(color, 1.0f);
}

// Fragment shader - composite with bloom
fragment float4 fluidBloomFragment(VisualizationVertexOut in [[stage_in]],
                                    texture2d<float, access::sample> dyeTexture [[texture(0)]],
                                    sampler textureSampler [[sampler(0)]]) {
    float4 dye = dyeTexture.sample(textureSampler, in.texCoord);

    // Simple bloom effect with box blur
    float3 bloom = float3(0.0f);
    const int blurRadius = 2;
    const float blurStep = 0.002f;

    for (int y = -blurRadius; y <= blurRadius; y++) {
        for (int x = -blurRadius; x <= blurRadius; x++) {
            float2 offset = float2(x, y) * blurStep;
            float4 sample = dyeTexture.sample(textureSampler, in.texCoord + offset);
            bloom += max(sample.rgb - 0.5f, 0.0f);
        }
    }

    int sampleCount = (2 * blurRadius + 1) * (2 * blurRadius + 1);
    bloom /= float(sampleCount);

    // Combine original + bloom
    float3 color = dye.rgb + bloom * 0.5f;

    // Tonemap
    color = color / (color + 1.0f);
    color = pow(color, 1.0f / 2.2f);

    return float4(color, 1.0f);
}
