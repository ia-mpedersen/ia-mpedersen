//
//  MetalRenderer.mm
//  Metal Initialization
//
//  Objective-C++ Metal renderer implementation
//

#import "MetalRenderer.h"
#import <dispatch/dispatch.h>

#pragma mark - Error Domain

NSErrorDomain const MetalRendererErrorDomain = @"com.metal.renderer.error";

typedef NS_ENUM(NSInteger, MetalRendererErrorCode) {
    MetalRendererErrorCodeDeviceNotFound = 1000,
    MetalRendererErrorCodeLibraryNotFound = 1001,
    MetalRendererErrorCodePipelineCreationFailed = 1002,
    MetalRendererErrorCodeShaderFunctionNotFound = 1003,
    MetalRendererErrorCodeTextureLoadFailed = 1004,
};

#pragma mark - MetalRendererConfig Implementation

@implementation MetalRendererConfig

+ (instancetype)defaultConfig {
    MetalRendererConfig *config = [[MetalRendererConfig alloc] init];
    config.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    config.depthPixelFormat = MTLPixelFormatDepth32Float;
    config.stencilPixelFormat = MTLPixelFormatInvalid;
    config.sampleCount = 1;
    config.maxBuffersInFlight = 3;
    config.enableVSync = YES;
    return config;
}

@end

#pragma mark - MetalRenderer Private Interface

@interface MetalRenderer ()

@property (nonatomic, strong, readwrite) id<MTLDevice> device;
@property (nonatomic, strong, readwrite) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong, readwrite) id<MTLLibrary> defaultLibrary;
@property (nonatomic, strong, readwrite) id<MTLRenderPipelineState> renderPipelineState;
@property (nonatomic, strong, readwrite) id<MTLDepthStencilState> depthStencilState;
@property (nonatomic, strong, readwrite) MetalRendererConfig *config;
@property (nonatomic, assign, readwrite) BOOL isInitialized;
@property (nonatomic, assign, readwrite) CGSize viewportSize;

// Synchronization
@property (nonatomic, strong) dispatch_semaphore_t frameSemaphore;
@property (nonatomic, assign) NSUInteger currentBufferIndex;

// Texture loader
@property (nonatomic, strong) MTKTextureLoader *textureLoader;

@end

#pragma mark - MetalRenderer Implementation

@implementation MetalRenderer

#pragma mark - Initialization

- (instancetype)init {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"[MetalRenderer] Error: Metal is not supported on this device");
        return nil;
    }
    return [self initWithDevice:device config:[MetalRendererConfig defaultConfig]];
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    return [self initWithDevice:device config:[MetalRendererConfig defaultConfig]];
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                        config:(MetalRendererConfig *)config {
    self = [super init];
    if (self) {
        _device = device;
        _config = config;
        _isInitialized = NO;
        _viewportSize = CGSizeZero;
        _currentBufferIndex = 0;

        // Initialize frame semaphore for triple buffering
        _frameSemaphore = dispatch_semaphore_create(config.maxBuffersInFlight);

        // Create command queue
        _commandQueue = [_device newCommandQueue];
        if (!_commandQueue) {
            NSLog(@"[MetalRenderer] Error: Failed to create command queue");
            return nil;
        }
        _commandQueue.label = @"com.metal.renderer.commandQueue";

        // Load default shader library
        _defaultLibrary = [_device newDefaultLibrary];
        if (!_defaultLibrary) {
            NSLog(@"[MetalRenderer] Warning: No default Metal library found. "
                  "Shaders must be loaded manually.");
        }

        // Create texture loader
        _textureLoader = [[MTKTextureLoader alloc] initWithDevice:_device];

        NSLog(@"[MetalRenderer] Initialized with device: %@", _device.name);
        NSLog(@"[MetalRenderer] Max threads per threadgroup: %lu x %lu x %lu",
              (unsigned long)_device.maxThreadsPerThreadgroup.width,
              (unsigned long)_device.maxThreadsPerThreadgroup.height,
              (unsigned long)_device.maxThreadsPerThreadgroup.depth);
    }
    return self;
}

#pragma mark - Setup Methods

- (BOOL)setupWithView:(MTKView *)view error:(NSError **)error {
    // Configure the view
    view.device = self.device;
    view.delegate = self;
    view.colorPixelFormat = self.config.colorPixelFormat;
    view.depthStencilPixelFormat = self.config.depthPixelFormat;
    view.sampleCount = self.config.sampleCount;
    view.clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
    view.preferredFramesPerSecond = self.config.enableVSync ? 60 : 120;

    // Store viewport size
    self.viewportSize = view.drawableSize;

    // Create depth stencil state
    if (![self createDepthStencilState:error]) {
        return NO;
    }

    // Create default render pipeline if we have a library
    if (self.defaultLibrary) {
        self.renderPipelineState = [self createPipelineWithVertexFunction:@"vertexShader"
                                                         fragmentFunction:@"fragmentShader"
                                                                    error:error];
        // Pipeline creation failure is not fatal - shaders might not exist yet
        if (!self.renderPipelineState) {
            NSLog(@"[MetalRenderer] Warning: Default pipeline not created. "
                  "Call createPipelineWithVertexFunction:fragmentFunction:error: manually.");
        }
    }

    self.isInitialized = YES;
    NSLog(@"[MetalRenderer] Setup complete. Viewport size: %.0f x %.0f",
          self.viewportSize.width, self.viewportSize.height);

    return YES;
}

- (BOOL)createDepthStencilState:(NSError **)error {
    MTLDepthStencilDescriptor *depthDescriptor = [[MTLDepthStencilDescriptor alloc] init];
    depthDescriptor.depthCompareFunction = MTLCompareFunctionLess;
    depthDescriptor.depthWriteEnabled = YES;
    depthDescriptor.label = @"com.metal.renderer.depthStencil";

    self.depthStencilState = [self.device newDepthStencilStateWithDescriptor:depthDescriptor];

    if (!self.depthStencilState) {
        if (error) {
            *error = [NSError errorWithDomain:MetalRendererErrorDomain
                                         code:MetalRendererErrorCodePipelineCreationFailed
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to create depth stencil state"}];
        }
        return NO;
    }

    return YES;
}

- (id<MTLRenderPipelineState>)createPipelineWithVertexFunction:(NSString *)vertexName
                                              fragmentFunction:(NSString *)fragmentName
                                                         error:(NSError **)error {
    // Get shader functions
    id<MTLFunction> vertexFunction = [self.defaultLibrary newFunctionWithName:vertexName];
    if (!vertexFunction) {
        if (error) {
            *error = [NSError errorWithDomain:MetalRendererErrorDomain
                                         code:MetalRendererErrorCodeShaderFunctionNotFound
                                     userInfo:@{NSLocalizedDescriptionKey:
                                                    [NSString stringWithFormat:@"Vertex function '%@' not found", vertexName]}];
        }
        return nil;
    }

    id<MTLFunction> fragmentFunction = [self.defaultLibrary newFunctionWithName:fragmentName];
    if (!fragmentFunction) {
        if (error) {
            *error = [NSError errorWithDomain:MetalRendererErrorDomain
                                         code:MetalRendererErrorCodeShaderFunctionNotFound
                                     userInfo:@{NSLocalizedDescriptionKey:
                                                    [NSString stringWithFormat:@"Fragment function '%@' not found", fragmentName]}];
        }
        return nil;
    }

    // Create pipeline descriptor
    MTLRenderPipelineDescriptor *pipelineDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
    pipelineDescriptor.label = [NSString stringWithFormat:@"Pipeline_%@_%@", vertexName, fragmentName];
    pipelineDescriptor.vertexFunction = vertexFunction;
    pipelineDescriptor.fragmentFunction = fragmentFunction;
    pipelineDescriptor.colorAttachments[0].pixelFormat = self.config.colorPixelFormat;
    pipelineDescriptor.depthAttachmentPixelFormat = self.config.depthPixelFormat;
    pipelineDescriptor.stencilAttachmentPixelFormat = self.config.stencilPixelFormat;
    pipelineDescriptor.sampleCount = self.config.sampleCount;

    // Configure blending
    pipelineDescriptor.colorAttachments[0].blendingEnabled = YES;
    pipelineDescriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pipelineDescriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pipelineDescriptor.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    pipelineDescriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pipelineDescriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pipelineDescriptor.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;

    // Configure vertex descriptor
    MTLVertexDescriptor *vertexDescriptor = [[MTLVertexDescriptor alloc] init];

    // Position attribute
    vertexDescriptor.attributes[0].format = MTLVertexFormatFloat3;
    vertexDescriptor.attributes[0].offset = offsetof(MetalVertex, position);
    vertexDescriptor.attributes[0].bufferIndex = 0;

    // Color attribute
    vertexDescriptor.attributes[1].format = MTLVertexFormatFloat4;
    vertexDescriptor.attributes[1].offset = offsetof(MetalVertex, color);
    vertexDescriptor.attributes[1].bufferIndex = 0;

    // Texture coordinate attribute
    vertexDescriptor.attributes[2].format = MTLVertexFormatFloat2;
    vertexDescriptor.attributes[2].offset = offsetof(MetalVertex, texCoord);
    vertexDescriptor.attributes[2].bufferIndex = 0;

    // Buffer layout
    vertexDescriptor.layouts[0].stride = sizeof(MetalVertex);
    vertexDescriptor.layouts[0].stepRate = 1;
    vertexDescriptor.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

    pipelineDescriptor.vertexDescriptor = vertexDescriptor;

    // Create pipeline state
    NSError *pipelineError = nil;
    id<MTLRenderPipelineState> pipelineState = [self.device newRenderPipelineStateWithDescriptor:pipelineDescriptor
                                                                                           error:&pipelineError];

    if (!pipelineState) {
        NSLog(@"[MetalRenderer] Failed to create pipeline state: %@", pipelineError.localizedDescription);
        if (error) {
            *error = pipelineError;
        }
        return nil;
    }

    NSLog(@"[MetalRenderer] Created render pipeline: %@", pipelineDescriptor.label);
    return pipelineState;
}

- (id<MTLComputePipelineState>)createComputePipelineWithFunction:(NSString *)functionName
                                                           error:(NSError **)error {
    id<MTLFunction> computeFunction = [self.defaultLibrary newFunctionWithName:functionName];
    if (!computeFunction) {
        if (error) {
            *error = [NSError errorWithDomain:MetalRendererErrorDomain
                                         code:MetalRendererErrorCodeShaderFunctionNotFound
                                     userInfo:@{NSLocalizedDescriptionKey:
                                                    [NSString stringWithFormat:@"Compute function '%@' not found", functionName]}];
        }
        return nil;
    }

    NSError *pipelineError = nil;
    id<MTLComputePipelineState> pipelineState = [self.device newComputePipelineStateWithFunction:computeFunction
                                                                                           error:&pipelineError];

    if (!pipelineState) {
        if (error) {
            *error = pipelineError;
        }
        return nil;
    }

    NSLog(@"[MetalRenderer] Created compute pipeline: %@", functionName);
    return pipelineState;
}

#pragma mark - Resource Creation

- (id<MTLBuffer>)createBufferWithBytes:(const void *)bytes
                                length:(NSUInteger)length
                               options:(MTLResourceOptions)options {
    id<MTLBuffer> buffer = [self.device newBufferWithBytes:bytes
                                                    length:length
                                                   options:options];
    return buffer;
}

- (id<MTLBuffer>)createBufferWithLength:(NSUInteger)length
                                options:(MTLResourceOptions)options {
    id<MTLBuffer> buffer = [self.device newBufferWithLength:length
                                                    options:options];
    return buffer;
}

- (id<MTLTexture>)createTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    return [self.device newTextureWithDescriptor:descriptor];
}

- (id<MTLTexture>)loadTextureFromFile:(NSString *)path error:(NSError **)error {
    NSURL *url = [NSURL fileURLWithPath:path];

    NSDictionary *options = @{
        MTKTextureLoaderOptionTextureUsage: @(MTLTextureUsageShaderRead),
        MTKTextureLoaderOptionTextureStorageMode: @(MTLStorageModePrivate),
        MTKTextureLoaderOptionSRGB: @(NO)
    };

    NSError *loadError = nil;
    id<MTLTexture> texture = [self.textureLoader newTextureWithContentsOfURL:url
                                                                     options:options
                                                                       error:&loadError];

    if (!texture) {
        NSLog(@"[MetalRenderer] Failed to load texture from %@: %@", path, loadError.localizedDescription);
        if (error) {
            *error = loadError;
        }
        return nil;
    }

    NSLog(@"[MetalRenderer] Loaded texture: %@ (%lux%lu)",
          path, (unsigned long)texture.width, (unsigned long)texture.height);
    return texture;
}

#pragma mark - Rendering

- (id<MTLCommandBuffer>)beginFrame {
    // Wait for a free buffer slot
    dispatch_semaphore_wait(self.frameSemaphore, DISPATCH_TIME_FOREVER);

    // Create command buffer
    id<MTLCommandBuffer> commandBuffer = [self.commandQueue commandBuffer];
    commandBuffer.label = [NSString stringWithFormat:@"Frame_%lu", (unsigned long)self.currentBufferIndex];

    // Add completion handler to signal semaphore
    __block dispatch_semaphore_t semaphore = self.frameSemaphore;
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull buffer) {
        dispatch_semaphore_signal(semaphore);
    }];

    return commandBuffer;
}

- (void)endFrame:(id<MTLCommandBuffer>)commandBuffer
        drawable:(id<CAMetalDrawable>)drawable {
    if (drawable) {
        [commandBuffer presentDrawable:drawable];
    }

    [commandBuffer commit];

    // Advance buffer index
    self.currentBufferIndex = (self.currentBufferIndex + 1) % self.config.maxBuffersInFlight;
}

- (MTLRenderPassDescriptor *)renderPassDescriptorForDrawable:(id<CAMetalDrawable>)drawable
                                                depthTexture:(id<MTLTexture>)depthTexture {
    if (!drawable) {
        return nil;
    }

    MTLRenderPassDescriptor *descriptor = [[MTLRenderPassDescriptor alloc] init];

    // Color attachment
    descriptor.colorAttachments[0].texture = drawable.texture;
    descriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
    descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    descriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

    // Depth attachment
    if (depthTexture) {
        descriptor.depthAttachment.texture = depthTexture;
        descriptor.depthAttachment.loadAction = MTLLoadActionClear;
        descriptor.depthAttachment.storeAction = MTLStoreActionDontCare;
        descriptor.depthAttachment.clearDepth = 1.0;
    }

    return descriptor;
}

#pragma mark - MTKViewDelegate

- (void)mtkView:(MTKView *)view drawableSizeWillChange:(CGSize)size {
    self.viewportSize = size;
    NSLog(@"[MetalRenderer] Viewport resized: %.0f x %.0f", size.width, size.height);
}

- (void)drawInMTKView:(MTKView *)view {
    // This is a base implementation - subclass or override for custom rendering

    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        return;
    }

    id<MTLCommandBuffer> commandBuffer = [self beginFrame];

    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    if (renderPassDescriptor) {
        id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        encoder.label = @"Main Render Pass";

        // Set viewport
        MTLViewport viewport = {
            .originX = 0.0,
            .originY = 0.0,
            .width = self.viewportSize.width,
            .height = self.viewportSize.height,
            .znear = 0.0,
            .zfar = 1.0
        };
        [encoder setViewport:viewport];

        // Set depth stencil state
        if (self.depthStencilState) {
            [encoder setDepthStencilState:self.depthStencilState];
        }

        // Set render pipeline
        if (self.renderPipelineState) {
            [encoder setRenderPipelineState:self.renderPipelineState];
        }

        // Subclasses should add draw calls here

        [encoder endEncoding];
    }

    [self endFrame:commandBuffer drawable:drawable];
}

@end
