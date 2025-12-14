//
//  FluidRenderer.mm
//  Navier-Stokes Fluid Simulation
//
//  Metal renderer for fluid visualization implementation
//

#import "FluidRenderer.h"

#pragma mark - FluidRenderer Private Interface

@interface FluidRenderer ()

// Fluid simulation
@property (nonatomic, strong, readwrite) FluidSimulation *simulation;

// Visualization pipelines
@property (nonatomic, strong) id<MTLRenderPipelineState> dyeVisualizationPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> velocityVisualizationPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> pressureVisualizationPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> vorticityVisualizationPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> bloomVisualizationPipeline;

// Sampler state
@property (nonatomic, strong) id<MTLSamplerState> linearSampler;

// Frame timing
@property (nonatomic, assign) CFAbsoluteTime lastFrameTime;
@property (nonatomic, assign) NSUInteger frameCount;

@end

#pragma mark - FluidRenderer Implementation

@implementation FluidRenderer

#pragma mark - Initialization

- (instancetype)initWithDevice:(id<MTLDevice>)device
                        config:(MetalRendererConfig *)config
              simulationConfig:(FluidSimulationConfig *)simConfig
                         error:(NSError **)error {
    self = [super initWithDevice:device config:config];
    if (self) {
        // Initialize defaults
        _visualizationMode = FluidVisualizationModeDye;
        _dyeBrushRadius = 0.02f;
        _velocityMultiplier = 10.0f;
        _isInteracting = NO;
        _currentMousePosition = simd_make_float2(0.5f, 0.5f);
        _previousMousePosition = simd_make_float2(0.5f, 0.5f);
        _currentColor = simd_make_float3(1.0f, 0.5f, 0.2f);
        _autoColorCycle = YES;
        _colorHue = 0.0f;
        _lastFrameTime = CFAbsoluteTimeGetCurrent();
        _frameCount = 0;

        // Create fluid simulation
        _simulation = [[FluidSimulation alloc] initWithDevice:device
                                                 commandQueue:self.commandQueue
                                                       config:simConfig
                                                        error:error];
        if (!_simulation) {
            return nil;
        }

        // Create visualization pipelines
        if (![self createVisualizationPipelinesWithError:error]) {
            NSLog(@"[FluidRenderer] Warning: Could not create all visualization pipelines");
        }

        // Create sampler
        [self createSampler];

        NSLog(@"[FluidRenderer] Initialized with %dx%d simulation",
              simConfig.gridWidth, simConfig.gridHeight);
    }
    return self;
}

- (BOOL)createVisualizationPipelinesWithError:(NSError **)error {
    id<MTLLibrary> library = self.defaultLibrary;
    if (!library) {
        return NO;
    }

    // Vertex function (shared)
    id<MTLFunction> vertexFunction = [library newFunctionWithName:@"fluidVisualizationVertex"];
    if (!vertexFunction) {
        NSLog(@"[FluidRenderer] Vertex function not found");
        return NO;
    }

    // Create pipeline descriptors for each visualization mode
    NSDictionary *fragmentShaders = @{
        @(FluidVisualizationModeDye): @"fluidDyeFragment",
        @(FluidVisualizationModeVelocity): @"fluidVelocityFragment",
        @(FluidVisualizationModePressure): @"fluidPressureFragment",
        @(FluidVisualizationModeVorticity): @"fluidVorticityFragment",
        @(FluidVisualizationModeBloom): @"fluidBloomFragment",
    };

    for (NSNumber *mode in fragmentShaders) {
        NSString *fragmentName = fragmentShaders[mode];
        id<MTLFunction> fragmentFunction = [library newFunctionWithName:fragmentName];

        if (!fragmentFunction) {
            NSLog(@"[FluidRenderer] Fragment function '%@' not found", fragmentName);
            continue;
        }

        MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = [NSString stringWithFormat:@"Fluid Visualization %@", fragmentName];
        desc.vertexFunction = vertexFunction;
        desc.fragmentFunction = fragmentFunction;
        desc.colorAttachments[0].pixelFormat = self.config.colorPixelFormat;
        desc.depthAttachmentPixelFormat = self.config.depthPixelFormat;
        desc.sampleCount = self.config.sampleCount;

        NSError *pipelineError = nil;
        id<MTLRenderPipelineState> pipeline = [self.device newRenderPipelineStateWithDescriptor:desc
                                                                                          error:&pipelineError];

        if (!pipeline) {
            NSLog(@"[FluidRenderer] Failed to create pipeline for %@: %@",
                  fragmentName, pipelineError.localizedDescription);
            continue;
        }

        switch ([mode integerValue]) {
            case FluidVisualizationModeDye:
                self.dyeVisualizationPipeline = pipeline;
                break;
            case FluidVisualizationModeVelocity:
                self.velocityVisualizationPipeline = pipeline;
                break;
            case FluidVisualizationModePressure:
                self.pressureVisualizationPipeline = pipeline;
                break;
            case FluidVisualizationModeVorticity:
                self.vorticityVisualizationPipeline = pipeline;
                break;
            case FluidVisualizationModeBloom:
                self.bloomVisualizationPipeline = pipeline;
                break;
        }
    }

    return (self.dyeVisualizationPipeline != nil);
}

- (void)createSampler {
    MTLSamplerDescriptor *desc = [[MTLSamplerDescriptor alloc] init];
    desc.minFilter = MTLSamplerMinMagFilterLinear;
    desc.magFilter = MTLSamplerMinMagFilterLinear;
    desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    desc.label = @"Linear Sampler";

    self.linearSampler = [self.device newSamplerStateWithDescriptor:desc];
}

#pragma mark - Color Cycling

- (simd_float3)hsvToRgb:(simd_float3)hsv {
    float h = hsv.x;
    float s = hsv.y;
    float v = hsv.z;

    float c = v * s;
    float x = c * (1.0f - fabsf(fmodf(h * 6.0f, 2.0f) - 1.0f));
    float m = v - c;

    float3 rgb;
    if (h < 1.0f/6.0f) {
        rgb = simd_make_float3(c, x, 0);
    } else if (h < 2.0f/6.0f) {
        rgb = simd_make_float3(x, c, 0);
    } else if (h < 3.0f/6.0f) {
        rgb = simd_make_float3(0, c, x);
    } else if (h < 4.0f/6.0f) {
        rgb = simd_make_float3(0, x, c);
    } else if (h < 5.0f/6.0f) {
        rgb = simd_make_float3(x, 0, c);
    } else {
        rgb = simd_make_float3(c, 0, x);
    }

    return rgb + simd_make_float3(m, m, m);
}

- (void)updateColor {
    if (self.autoColorCycle) {
        self.colorHue = fmodf(self.colorHue + 0.002f, 1.0f);
        self.currentColor = [self hsvToRgb:simd_make_float3(self.colorHue, 0.9f, 1.0f)];
    }
}

#pragma mark - MTKViewDelegate Override

- (void)drawInMTKView:(MTKView *)view {
    // Calculate delta time
    CFAbsoluteTime currentTime = CFAbsoluteTimeGetCurrent();
    float deltaTime = (float)(currentTime - self.lastFrameTime);
    self.lastFrameTime = currentTime;

    // Update color
    [self updateColor];

    // Get drawable
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        return;
    }

    // Begin frame
    id<MTLCommandBuffer> commandBuffer = [self beginFrame];
    commandBuffer.label = [NSString stringWithFormat:@"Frame %lu", (unsigned long)self.frameCount];

    // Handle mouse interaction
    if (self.isInteracting) {
        simd_float2 velocity = (self.currentMousePosition - self.previousMousePosition) * self.velocityMultiplier;

        if (simd_length(velocity) > 0.0001f) {
            [self.simulation addImpulse:(FluidImpulse){
                .position = self.currentMousePosition,
                .velocity = velocity,
                .color = self.currentColor,
                .radius = self.dyeBrushRadius,
                .density = 1.0f
            } commandBuffer:commandBuffer];
        }

        self.previousMousePosition = self.currentMousePosition;
    }

    // Step simulation
    [self.simulation stepWithCommandBuffer:commandBuffer];

    // Render visualization
    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    if (renderPassDescriptor) {
        renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

        id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        encoder.label = @"Fluid Visualization";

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

        // Select pipeline and texture based on visualization mode
        id<MTLRenderPipelineState> pipeline = nil;
        id<MTLTexture> texture = nil;

        switch (self.visualizationMode) {
            case FluidVisualizationModeDye:
                pipeline = self.dyeVisualizationPipeline;
                texture = self.simulation.dyeTexture;
                break;
            case FluidVisualizationModeVelocity:
                pipeline = self.velocityVisualizationPipeline;
                texture = self.simulation.velocityTexture;
                break;
            case FluidVisualizationModePressure:
                pipeline = self.pressureVisualizationPipeline;
                texture = self.simulation.pressureTexture;
                break;
            case FluidVisualizationModeVorticity:
                pipeline = self.vorticityVisualizationPipeline;
                texture = self.simulation.vorticityTexture;
                break;
            case FluidVisualizationModeBloom:
                pipeline = self.bloomVisualizationPipeline;
                texture = self.simulation.dyeTexture;
                break;
        }

        // Fall back to dye if pipeline not available
        if (!pipeline) {
            pipeline = self.dyeVisualizationPipeline;
            texture = self.simulation.dyeTexture;
        }

        if (pipeline && texture) {
            [encoder setRenderPipelineState:pipeline];
            [encoder setFragmentTexture:texture atIndex:0];
            [encoder setFragmentSamplerState:self.linearSampler atIndex:0];

            // Draw fullscreen triangle
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }

        [encoder endEncoding];
    }

    // End frame
    [self endFrame:commandBuffer drawable:drawable];

    self.frameCount++;
}

#pragma mark - Interaction

- (void)mouseDownAtPosition:(simd_float2)position {
    self.isInteracting = YES;
    self.currentMousePosition = position;
    self.previousMousePosition = position;
}

- (void)mouseDraggedToPosition:(simd_float2)position {
    if (self.isInteracting) {
        self.currentMousePosition = position;
    }
}

- (void)mouseUp {
    self.isInteracting = NO;
}

- (void)addSplatAtPosition:(simd_float2)position
                  velocity:(simd_float2)velocity
                     color:(simd_float3)color
                    radius:(float)radius {
    id<MTLCommandBuffer> commandBuffer = [self.commandQueue commandBuffer];

    [self.simulation addImpulse:(FluidImpulse){
        .position = position,
        .velocity = velocity,
        .color = color,
        .radius = radius,
        .density = 1.0f
    } commandBuffer:commandBuffer];

    [commandBuffer commit];
}

#pragma mark - Control

- (void)resetSimulation {
    [self.simulation reset];
    NSLog(@"[FluidRenderer] Simulation reset");
}

- (void)togglePause {
    self.simulation.paused = !self.simulation.paused;
    NSLog(@"[FluidRenderer] Simulation %@", self.simulation.paused ? @"paused" : @"resumed");
}

- (void)cycleVisualizationMode {
    self.visualizationMode = (FluidVisualizationMode)((self.visualizationMode + 1) % 5);

    NSArray *modeNames = @[@"Dye", @"Velocity", @"Pressure", @"Vorticity", @"Bloom"];
    NSLog(@"[FluidRenderer] Visualization mode: %@", modeNames[self.visualizationMode]);
}

- (void)stepFrame {
    if (self.simulation.paused) {
        id<MTLCommandBuffer> commandBuffer = [self.commandQueue commandBuffer];
        self.simulation.paused = NO;
        [self.simulation stepWithCommandBuffer:commandBuffer];
        self.simulation.paused = YES;
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
    }
}

@end
