# Metal Initialization Code (Objective-C++)

A comprehensive Metal initialization framework for macOS/iOS applications written in Objective-C++.

## Files

| File | Description |
|------|-------------|
| `MetalRenderer.h` | Header file with renderer interface and data structures |
| `MetalRenderer.mm` | Core Metal initialization and rendering implementation |
| `Shaders.metal` | Metal shading language shaders (vertex, fragment, compute) |
| `ExampleRenderer.h` | Example subclass header |
| `ExampleRenderer.mm` | Example renderer with triangle/cube geometry |
| `main.mm` | macOS application entry point with window setup |

## Features

- **Device & Queue Setup**: Automatic Metal device detection and command queue creation
- **Pipeline Management**: Render and compute pipeline creation with configurable states
- **Triple Buffering**: Frame synchronization with semaphores for optimal GPU utilization
- **Resource Creation**: Helpers for buffers, textures, and texture loading
- **Depth Testing**: Configurable depth/stencil state
- **MSAA Support**: Multi-sample anti-aliasing configuration
- **MTKView Integration**: Full `MTKViewDelegate` implementation

## Building

### Using Xcode

1. Create a new macOS App project
2. Add all `.h`, `.mm`, and `.metal` files to the project
3. Link frameworks: `Metal.framework`, `MetalKit.framework`, `QuartzCore.framework`
4. Build and run

### Using Command Line

```bash
# Compile Metal shaders
xcrun -sdk macosx metal -c Shaders.metal -o Shaders.air
xcrun -sdk macosx metallib Shaders.air -o default.metallib

# Compile Objective-C++ sources
clang++ -fobjc-arc -framework Cocoa -framework Metal -framework MetalKit \
    -std=c++17 \
    MetalRenderer.mm ExampleRenderer.mm main.mm \
    -o MetalExample

# Run (metallib must be in same directory or app bundle)
./MetalExample
```

## Usage

### Basic Initialization

```objc
#import "MetalRenderer.h"

// Create with default device
MetalRenderer *renderer = [[MetalRenderer alloc] init];

// Or with specific device
id<MTLDevice> device = MTLCreateSystemDefaultDevice();
MetalRenderer *renderer = [[MetalRenderer alloc] initWithDevice:device];

// Setup with view
MTKView *view = [[MTKView alloc] initWithFrame:frame device:device];
NSError *error = nil;
[renderer setupWithView:view error:&error];
```

### Custom Configuration

```objc
MetalRendererConfig *config = [MetalRendererConfig defaultConfig];
config.colorPixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
config.sampleCount = 4;  // 4x MSAA
config.maxBuffersInFlight = 3;

MetalRenderer *renderer = [[MetalRenderer alloc] initWithDevice:device
                                                         config:config];
```

### Creating Resources

```objc
// Create vertex buffer
MetalVertex vertices[] = { ... };
id<MTLBuffer> buffer = [renderer createBufferWithBytes:vertices
                                                length:sizeof(vertices)
                                               options:MTLResourceStorageModeShared];

// Load texture
id<MTLTexture> texture = [renderer loadTextureFromFile:@"/path/to/image.png"
                                                 error:&error];
```

### Subclassing for Custom Rendering

```objc
@interface MyRenderer : MetalRenderer
@end

@implementation MyRenderer

- (void)drawInMTKView:(MTKView *)view {
    id<MTLCommandBuffer> commandBuffer = [self beginFrame];

    MTLRenderPassDescriptor *passDesc = view.currentRenderPassDescriptor;
    id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:passDesc];

    // Your draw calls here
    [encoder setRenderPipelineState:self.renderPipelineState];
    [encoder setVertexBuffer:myBuffer offset:0 atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [encoder endEncoding];
    [self endFrame:commandBuffer drawable:view.currentDrawable];
}

@end
```

## Shader Functions

### Vertex Shaders
- `vertexShader` - Standard vertex transformation with MVP matrices
- `simpleVertexShader` - Passthrough without transforms
- `fullscreenVertexShader` - Fullscreen triangle generation

### Fragment Shaders
- `fragmentShader` - Basic color output
- `texturedFragmentShader` - Textured rendering with tinting
- `simpleFragmentShader` - Direct vertex color output
- `litFragmentShader` - Phong lighting with attenuation
- `fullscreenBlitFragmentShader` - Texture sampling for post-processing

### Compute Shaders
- `clearTextureKernel` - Clear texture to solid color
- `grayscaleKernel` - Grayscale image conversion

## Data Structures

```objc
// Vertex format
typedef struct {
    simd_float3 position;
    simd_float4 color;
    simd_float2 texCoord;
} MetalVertex;

// Uniform buffer
typedef struct {
    simd_float4x4 modelMatrix;
    simd_float4x4 viewMatrix;
    simd_float4x4 projectionMatrix;
} MetalUniforms;
```

## Requirements

- macOS 10.13+ / iOS 11.0+ / tvOS 11.0+
- Xcode 12+ (for Metal shader compilation)
- GPU with Metal support

## License

MIT License - Use freely in your projects.
