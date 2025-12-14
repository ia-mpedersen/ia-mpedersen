//
//  Shaders.metal
//  Metal Initialization
//
//  Basic Metal shaders for rendering
//

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

#pragma mark - Shared Structures

// Vertex input structure (matches MetalVertex in Objective-C)
struct VertexIn {
    float3 position [[attribute(0)]];
    float4 color    [[attribute(1)]];
    float2 texCoord [[attribute(2)]];
};

// Vertex output / Fragment input structure
struct VertexOut {
    float4 position [[position]];
    float4 color;
    float2 texCoord;
    float3 worldPosition;
};

// Uniform buffer structure (matches MetalUniforms in Objective-C)
struct Uniforms {
    float4x4 modelMatrix;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
};

#pragma mark - Utility Functions

// Convert linear color to sRGB
inline float3 linearToSRGB(float3 linearColor) {
    return select(
        linearColor * 12.92,
        pow(linearColor, 1.0/2.4) * 1.055 - 0.055,
        linearColor > 0.0031308
    );
}

// Convert sRGB to linear color
inline float3 sRGBToLinear(float3 srgbColor) {
    return select(
        srgbColor / 12.92,
        pow((srgbColor + 0.055) / 1.055, 2.4),
        srgbColor > 0.04045
    );
}

#pragma mark - Basic Vertex Shader

vertex VertexOut vertexShader(VertexIn in [[stage_in]],
                               constant Uniforms &uniforms [[buffer(1)]]) {
    VertexOut out;

    // Transform vertex position
    float4 worldPosition = uniforms.modelMatrix * float4(in.position, 1.0);
    float4 viewPosition = uniforms.viewMatrix * worldPosition;
    float4 clipPosition = uniforms.projectionMatrix * viewPosition;

    out.position = clipPosition;
    out.worldPosition = worldPosition.xyz;
    out.color = in.color;
    out.texCoord = in.texCoord;

    return out;
}

#pragma mark - Basic Fragment Shader

fragment float4 fragmentShader(VertexOut in [[stage_in]],
                                texture2d<float> colorTexture [[texture(0), function_constant(hasTexture)]],
                                sampler textureSampler [[sampler(0)]]) {
    // Sample texture if available
    float4 textureColor = float4(1.0);

    // Note: In actual usage, you would use function constants to conditionally sample
    // For this basic shader, we'll use the vertex color directly
    float4 finalColor = in.color;

    return finalColor;
}

#pragma mark - Textured Fragment Shader

fragment float4 texturedFragmentShader(VertexOut in [[stage_in]],
                                        texture2d<float> colorTexture [[texture(0)]],
                                        sampler textureSampler [[sampler(0)]]) {
    // Sample texture
    float4 textureColor = colorTexture.sample(textureSampler, in.texCoord);

    // Multiply with vertex color for tinting
    float4 finalColor = textureColor * in.color;

    return finalColor;
}

#pragma mark - Simple Passthrough Shaders (No Transforms)

// Simple vertex shader without matrix transforms
vertex VertexOut simpleVertexShader(VertexIn in [[stage_in]]) {
    VertexOut out;

    out.position = float4(in.position, 1.0);
    out.worldPosition = in.position;
    out.color = in.color;
    out.texCoord = in.texCoord;

    return out;
}

// Simple fragment shader - just output vertex color
fragment float4 simpleFragmentShader(VertexOut in [[stage_in]]) {
    return in.color;
}

#pragma mark - Fullscreen Quad Shaders

struct FullscreenVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

// Fullscreen triangle vertex shader (3 vertices cover the screen)
vertex FullscreenVertexOut fullscreenVertexShader(uint vertexID [[vertex_id]]) {
    FullscreenVertexOut out;

    // Generate fullscreen triangle coordinates
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };

    float2 texCoords[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };

    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.texCoord = texCoords[vertexID];

    return out;
}

// Fullscreen blit fragment shader
fragment float4 fullscreenBlitFragmentShader(FullscreenVertexOut in [[stage_in]],
                                              texture2d<float> sourceTexture [[texture(0)]],
                                              sampler textureSampler [[sampler(0)]]) {
    return sourceTexture.sample(textureSampler, in.texCoord);
}

#pragma mark - Compute Shader Example

// Simple compute shader that clears a texture to a color
kernel void clearTextureKernel(texture2d<float, access::write> outputTexture [[texture(0)]],
                                constant float4 &clearColor [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
    // Check bounds
    if (gid.x >= outputTexture.get_width() || gid.y >= outputTexture.get_height()) {
        return;
    }

    outputTexture.write(clearColor, gid);
}

// Image processing compute shader - grayscale conversion
kernel void grayscaleKernel(texture2d<float, access::read> inputTexture [[texture(0)]],
                            texture2d<float, access::write> outputTexture [[texture(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    // Check bounds
    if (gid.x >= inputTexture.get_width() || gid.y >= inputTexture.get_height()) {
        return;
    }

    float4 color = inputTexture.read(gid);

    // Convert to grayscale using luminance weights
    float luminance = dot(color.rgb, float3(0.299, 0.587, 0.114));
    float4 grayscale = float4(luminance, luminance, luminance, color.a);

    outputTexture.write(grayscale, gid);
}

#pragma mark - Lighting Shaders

struct LightData {
    float3 position;
    float3 color;
    float intensity;
    float radius;
};

// Lit fragment shader with basic Phong lighting
fragment float4 litFragmentShader(VertexOut in [[stage_in]],
                                   constant LightData &light [[buffer(0)]],
                                   constant float3 &cameraPosition [[buffer(1)]]) {
    // Calculate lighting vectors
    float3 lightDir = normalize(light.position - in.worldPosition);
    float3 viewDir = normalize(cameraPosition - in.worldPosition);

    // For this example, we'll use the face normal (in a real scenario, you'd pass normals)
    float3 normal = normalize(cross(dfdx(in.worldPosition), dfdy(in.worldPosition)));

    // Diffuse lighting
    float diff = max(dot(normal, lightDir), 0.0);

    // Specular lighting (Blinn-Phong)
    float3 halfDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), 32.0);

    // Distance attenuation
    float distance = length(light.position - in.worldPosition);
    float attenuation = 1.0 / (1.0 + (distance / light.radius) * (distance / light.radius));

    // Combine lighting
    float3 ambient = 0.1 * in.color.rgb;
    float3 diffuse = diff * light.color * light.intensity * attenuation;
    float3 specular = spec * light.color * light.intensity * attenuation * 0.5;

    float3 finalColor = (ambient + diffuse + specular) * in.color.rgb;

    return float4(finalColor, in.color.a);
}
