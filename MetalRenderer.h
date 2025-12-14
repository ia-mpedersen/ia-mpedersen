//
//  MetalRenderer.h
//  Metal Initialization
//
//  Objective-C++ Metal renderer with complete initialization setup
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <simd/simd.h>

NS_ASSUME_NONNULL_BEGIN

#pragma mark - Vertex Data Structures

typedef struct {
    simd_float3 position;
    simd_float4 color;
    simd_float2 texCoord;
} MetalVertex;

typedef struct {
    simd_float4x4 modelMatrix;
    simd_float4x4 viewMatrix;
    simd_float4x4 projectionMatrix;
} MetalUniforms;

#pragma mark - Metal Renderer Configuration

@interface MetalRendererConfig : NSObject

@property (nonatomic, assign) MTLPixelFormat colorPixelFormat;
@property (nonatomic, assign) MTLPixelFormat depthPixelFormat;
@property (nonatomic, assign) MTLPixelFormat stencilPixelFormat;
@property (nonatomic, assign) NSUInteger sampleCount;
@property (nonatomic, assign) NSUInteger maxBuffersInFlight;
@property (nonatomic, assign) BOOL enableVSync;

+ (instancetype)defaultConfig;

@end

#pragma mark - Metal Renderer

@interface MetalRenderer : NSObject <MTKViewDelegate>

// Core Metal objects
@property (nonatomic, strong, readonly) id<MTLDevice> device;
@property (nonatomic, strong, readonly) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong, readonly) id<MTLLibrary> defaultLibrary;

// Pipeline states
@property (nonatomic, strong, readonly, nullable) id<MTLRenderPipelineState> renderPipelineState;
@property (nonatomic, strong, readonly, nullable) id<MTLDepthStencilState> depthStencilState;

// Configuration
@property (nonatomic, strong, readonly) MetalRendererConfig *config;

// State
@property (nonatomic, assign, readonly) BOOL isInitialized;
@property (nonatomic, assign, readonly) CGSize viewportSize;

#pragma mark - Initialization

/// Initialize with the default Metal device
- (nullable instancetype)init;

/// Initialize with a specific Metal device
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device;

/// Initialize with a specific device and configuration
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                 config:(MetalRendererConfig *)config NS_DESIGNATED_INITIALIZER;

#pragma mark - Setup Methods

/// Setup the renderer for use with an MTKView
- (BOOL)setupWithView:(MTKView *)view error:(NSError **)error;

/// Create a render pipeline with custom vertex and fragment functions
- (nullable id<MTLRenderPipelineState>)createPipelineWithVertexFunction:(NSString *)vertexName
                                                       fragmentFunction:(NSString *)fragmentName
                                                                  error:(NSError **)error;

/// Create a compute pipeline
- (nullable id<MTLComputePipelineState>)createComputePipelineWithFunction:(NSString *)functionName
                                                                    error:(NSError **)error;

#pragma mark - Resource Creation

/// Create a buffer with data
- (nullable id<MTLBuffer>)createBufferWithBytes:(const void *)bytes
                                         length:(NSUInteger)length
                                        options:(MTLResourceOptions)options;

/// Create an empty buffer
- (nullable id<MTLBuffer>)createBufferWithLength:(NSUInteger)length
                                         options:(MTLResourceOptions)options;

/// Create a texture with descriptor
- (nullable id<MTLTexture>)createTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;

/// Load a texture from a file
- (nullable id<MTLTexture>)loadTextureFromFile:(NSString *)path
                                         error:(NSError **)error;

#pragma mark - Rendering

/// Begin a new frame, returns a command buffer
- (nullable id<MTLCommandBuffer>)beginFrame;

/// End the current frame and present
- (void)endFrame:(id<MTLCommandBuffer>)commandBuffer
        drawable:(id<CAMetalDrawable>)drawable;

/// Create a render pass descriptor for the current drawable
- (nullable MTLRenderPassDescriptor *)renderPassDescriptorForDrawable:(id<CAMetalDrawable>)drawable
                                                         depthTexture:(nullable id<MTLTexture>)depthTexture;

@end

NS_ASSUME_NONNULL_END
