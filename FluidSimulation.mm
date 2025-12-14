//
//  FluidSimulation.mm
//  Navier-Stokes Fluid Simulation
//
//  GPU-accelerated 2D fluid simulation implementation
//

#import "FluidSimulation.h"

#pragma mark - Error Domain

NSErrorDomain const FluidSimulationErrorDomain = @"com.fluid.simulation.error";

typedef NS_ENUM(NSInteger, FluidSimulationErrorCode) {
    FluidSimulationErrorCodeShaderNotFound = 2000,
    FluidSimulationErrorCodePipelineCreationFailed = 2001,
    FluidSimulationErrorCodeTextureCreationFailed = 2002,
};

#pragma mark - FluidSimulationConfig Implementation

@implementation FluidSimulationConfig

+ (instancetype)defaultConfig {
    FluidSimulationConfig *config = [[FluidSimulationConfig alloc] init];
    config.gridWidth = 512;
    config.gridHeight = 512;
    config.viscosity = 0.0001f;
    config.diffusion = 0.0001f;
    config.dissipation = 0.99f;
    config.dyeDissipation = 0.98f;
    config.jacobiIterations = 40;
    config.vorticityStrength = 30.0f;
    config.timeStep = 1.0f / 60.0f;
    return config;
}

+ (instancetype)highQualityConfig {
    FluidSimulationConfig *config = [[FluidSimulationConfig alloc] init];
    config.gridWidth = 1024;
    config.gridHeight = 1024;
    config.viscosity = 0.00005f;
    config.diffusion = 0.00005f;
    config.dissipation = 0.995f;
    config.dyeDissipation = 0.99f;
    config.jacobiIterations = 80;
    config.vorticityStrength = 35.0f;
    config.timeStep = 1.0f / 60.0f;
    return config;
}

@end

#pragma mark - FluidSimulation Private Interface

@interface FluidSimulation ()

// Metal resources
@property (nonatomic, strong, readwrite) id<MTLDevice> device;
@property (nonatomic, strong, readwrite) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong) id<MTLLibrary> library;

// Compute pipelines
@property (nonatomic, strong) id<MTLComputePipelineState> advectionPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> divergencePipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> pressurePipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> gradientSubtractPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> vorticityPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> vorticityForcePipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> addImpulsePipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> addDyePipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> boundaryPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> clearPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> copyPipeline;

// Double-buffered textures
@property (nonatomic, strong, readwrite) id<MTLTexture> velocityTexture;
@property (nonatomic, strong) id<MTLTexture> velocityTempTexture;
@property (nonatomic, strong, readwrite) id<MTLTexture> dyeTexture;
@property (nonatomic, strong) id<MTLTexture> dyeTempTexture;
@property (nonatomic, strong, readwrite) id<MTLTexture> pressureTexture;
@property (nonatomic, strong) id<MTLTexture> pressureTempTexture;
@property (nonatomic, strong, readwrite) id<MTLTexture> divergenceTexture;
@property (nonatomic, strong, readwrite) id<MTLTexture> vorticityTexture;

// Uniform buffers
@property (nonatomic, strong) id<MTLBuffer> paramsBuffer;
@property (nonatomic, strong) id<MTLBuffer> impulseBuffer;

// Configuration
@property (nonatomic, strong, readwrite) FluidSimulationConfig *config;
@property (nonatomic, assign, readwrite) BOOL isInitialized;

// Thread group sizes
@property (nonatomic, assign) MTLSize threadGroupSize;
@property (nonatomic, assign) MTLSize threadGroupCount;

@end

#pragma mark - FluidSimulation Implementation

@implementation FluidSimulation

#pragma mark - Initialization

- (instancetype)initWithDevice:(id<MTLDevice>)device
                  commandQueue:(id<MTLCommandQueue>)commandQueue
                        config:(FluidSimulationConfig *)config
                         error:(NSError **)error {
    self = [super init];
    if (self) {
        _device = device;
        _commandQueue = commandQueue;
        _config = config;
        _paused = NO;
        _simulationTime = 0.0f;
        _isInitialized = NO;

        // Load shader library
        _library = [device newDefaultLibrary];
        if (!_library) {
            // Try loading from file
            NSString *libraryPath = [[NSBundle mainBundle] pathForResource:@"FluidShaders" ofType:@"metallib"];
            if (libraryPath) {
                NSError *loadError = nil;
                _library = [device newLibraryWithFile:libraryPath error:&loadError];
                if (!_library) {
                    if (error) {
                        *error = [NSError errorWithDomain:FluidSimulationErrorDomain
                                                    code:FluidSimulationErrorCodeShaderNotFound
                                                userInfo:@{NSLocalizedDescriptionKey: @"Failed to load shader library"}];
                    }
                    return nil;
                }
            }
        }

        // Calculate thread group sizes
        _threadGroupSize = MTLSizeMake(16, 16, 1);
        _threadGroupCount = MTLSizeMake(
            (config.gridWidth + _threadGroupSize.width - 1) / _threadGroupSize.width,
            (config.gridHeight + _threadGroupSize.height - 1) / _threadGroupSize.height,
            1
        );

        // Create textures
        if (![self createTexturesWithError:error]) {
            return nil;
        }

        // Create pipelines
        if (![self createPipelinesWithError:error]) {
            return nil;
        }

        // Create uniform buffers
        if (![self createBuffers]) {
            if (error) {
                *error = [NSError errorWithDomain:FluidSimulationErrorDomain
                                             code:FluidSimulationErrorCodePipelineCreationFailed
                                         userInfo:@{NSLocalizedDescriptionKey: @"Failed to create uniform buffers"}];
            }
            return nil;
        }

        _isInitialized = YES;
        NSLog(@"[FluidSimulation] Initialized %dx%d grid", config.gridWidth, config.gridHeight);
    }
    return self;
}

- (BOOL)createTexturesWithError:(NSError **)error {
    MTLTextureDescriptor *velocityDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                                           width:self.config.gridWidth
                                                                                          height:self.config.gridHeight
                                                                                       mipmapped:NO];
    velocityDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    velocityDesc.storageMode = MTLStorageModePrivate;

    MTLTextureDescriptor *dyeDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                       width:self.config.gridWidth
                                                                                      height:self.config.gridHeight
                                                                                   mipmapped:NO];
    dyeDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    dyeDesc.storageMode = MTLStorageModePrivate;

    MTLTextureDescriptor *scalarDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                          width:self.config.gridWidth
                                                                                         height:self.config.gridHeight
                                                                                      mipmapped:NO];
    scalarDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    scalarDesc.storageMode = MTLStorageModePrivate;

    // Create velocity textures (double buffered)
    self.velocityTexture = [self.device newTextureWithDescriptor:velocityDesc];
    self.velocityTempTexture = [self.device newTextureWithDescriptor:velocityDesc];
    self.velocityTexture.label = @"Velocity";
    self.velocityTempTexture.label = @"Velocity Temp";

    // Create dye textures (double buffered)
    self.dyeTexture = [self.device newTextureWithDescriptor:dyeDesc];
    self.dyeTempTexture = [self.device newTextureWithDescriptor:dyeDesc];
    self.dyeTexture.label = @"Dye";
    self.dyeTempTexture.label = @"Dye Temp";

    // Create pressure textures (double buffered for Jacobi iteration)
    self.pressureTexture = [self.device newTextureWithDescriptor:scalarDesc];
    self.pressureTempTexture = [self.device newTextureWithDescriptor:scalarDesc];
    self.pressureTexture.label = @"Pressure";
    self.pressureTempTexture.label = @"Pressure Temp";

    // Create divergence texture
    self.divergenceTexture = [self.device newTextureWithDescriptor:scalarDesc];
    self.divergenceTexture.label = @"Divergence";

    // Create vorticity texture
    self.vorticityTexture = [self.device newTextureWithDescriptor:scalarDesc];
    self.vorticityTexture.label = @"Vorticity";

    // Verify all textures created
    if (!self.velocityTexture || !self.velocityTempTexture ||
        !self.dyeTexture || !self.dyeTempTexture ||
        !self.pressureTexture || !self.pressureTempTexture ||
        !self.divergenceTexture || !self.vorticityTexture) {
        if (error) {
            *error = [NSError errorWithDomain:FluidSimulationErrorDomain
                                         code:FluidSimulationErrorCodeTextureCreationFailed
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to create simulation textures"}];
        }
        return NO;
    }

    return YES;
}

- (BOOL)createPipelinesWithError:(NSError **)error {
    NSArray *shaderNames = @[
        @"advect", @"divergence", @"jacobi", @"gradientSubtract",
        @"vorticity", @"vorticityForce", @"addImpulse", @"addDye",
        @"boundary", @"clear", @"copy"
    ];

    NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];

    for (NSString *name in shaderNames) {
        NSString *functionName = [NSString stringWithFormat:@"%@Kernel", name];
        id<MTLFunction> function = [self.library newFunctionWithName:functionName];

        if (!function) {
            NSLog(@"[FluidSimulation] Warning: Shader function '%@' not found", functionName);
            continue;
        }

        NSError *pipelineError = nil;
        id<MTLComputePipelineState> pipeline = [self.device newComputePipelineStateWithFunction:function
                                                                                          error:&pipelineError];
        if (!pipeline) {
            NSLog(@"[FluidSimulation] Warning: Failed to create pipeline for '%@': %@",
                  name, pipelineError.localizedDescription);
            continue;
        }

        pipelines[name] = pipeline;
    }

    // Assign pipelines
    self.advectionPipeline = pipelines[@"advect"];
    self.divergencePipeline = pipelines[@"divergence"];
    self.pressurePipeline = pipelines[@"jacobi"];
    self.gradientSubtractPipeline = pipelines[@"gradientSubtract"];
    self.vorticityPipeline = pipelines[@"vorticity"];
    self.vorticityForcePipeline = pipelines[@"vorticityForce"];
    self.addImpulsePipeline = pipelines[@"addImpulse"];
    self.addDyePipeline = pipelines[@"addDye"];
    self.boundaryPipeline = pipelines[@"boundary"];
    self.clearPipeline = pipelines[@"clear"];
    self.copyPipeline = pipelines[@"copy"];

    // Check critical pipelines
    if (!self.advectionPipeline || !self.divergencePipeline ||
        !self.pressurePipeline || !self.gradientSubtractPipeline) {
        if (error) {
            *error = [NSError errorWithDomain:FluidSimulationErrorDomain
                                         code:FluidSimulationErrorCodePipelineCreationFailed
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to create critical compute pipelines"}];
        }
        return NO;
    }

    return YES;
}

- (BOOL)createBuffers {
    // Create params buffer
    FluidParams params = {
        .width = self.config.gridWidth,
        .height = self.config.gridHeight,
        .dx = 1.0f / (float)self.config.gridWidth,
        .dt = self.config.timeStep,
        .viscosity = self.config.viscosity,
        .diffusion = self.config.diffusion,
        .dissipation = self.config.dissipation,
        .dyeDissipation = self.config.dyeDissipation,
        .jacobiIterations = self.config.jacobiIterations,
        .vorticityStrength = self.config.vorticityStrength
    };

    self.paramsBuffer = [self.device newBufferWithBytes:&params
                                                 length:sizeof(FluidParams)
                                                options:MTLResourceStorageModeShared];
    self.paramsBuffer.label = @"Fluid Params";

    // Create impulse buffer
    FluidImpulse impulse = {};
    self.impulseBuffer = [self.device newBufferWithBytes:&impulse
                                                  length:sizeof(FluidImpulse)
                                                 options:MTLResourceStorageModeShared];
    self.impulseBuffer.label = @"Impulse";

    return (self.paramsBuffer != nil && self.impulseBuffer != nil);
}

- (void)updateParams {
    FluidParams *params = (FluidParams *)self.paramsBuffer.contents;
    params->dt = self.config.timeStep;
    params->viscosity = self.config.viscosity;
    params->diffusion = self.config.diffusion;
    params->dissipation = self.config.dissipation;
    params->dyeDissipation = self.config.dyeDissipation;
    params->jacobiIterations = self.config.jacobiIterations;
    params->vorticityStrength = self.config.vorticityStrength;
}

#pragma mark - Simulation Control

- (void)stepWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (self.paused || !self.isInitialized) {
        return;
    }

    [self updateParams];

    // 1. Advect velocity
    [self advectVelocityWithCommandBuffer:commandBuffer];

    // 2. Apply vorticity confinement
    if (self.vorticityPipeline && self.vorticityForcePipeline) {
        [self applyVorticityWithCommandBuffer:commandBuffer];
    }

    // 3. Compute divergence
    [self computeDivergenceWithCommandBuffer:commandBuffer];

    // 4. Solve pressure (Jacobi iteration)
    [self solvePressureWithCommandBuffer:commandBuffer];

    // 5. Subtract pressure gradient (projection)
    [self subtractGradientWithCommandBuffer:commandBuffer];

    // 6. Advect dye
    [self advectDyeWithCommandBuffer:commandBuffer];

    self.simulationTime += self.config.timeStep;
}

- (void)advectVelocityWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Advect Velocity";

    [encoder setComputePipelineState:self.advectionPipeline];
    [encoder setTexture:self.velocityTexture atIndex:0];      // velocity field
    [encoder setTexture:self.velocityTexture atIndex:1];      // quantity to advect
    [encoder setTexture:self.velocityTempTexture atIndex:2];  // output
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

    // Set dissipation
    float dissipation = self.config.dissipation;
    [encoder setBytes:&dissipation length:sizeof(float) atIndex:1];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];

    // Swap buffers
    id<MTLTexture> temp = self.velocityTexture;
    self.velocityTexture = self.velocityTempTexture;
    self.velocityTempTexture = temp;
}

- (void)applyVorticityWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    // Compute vorticity
    {
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        encoder.label = @"Compute Vorticity";

        [encoder setComputePipelineState:self.vorticityPipeline];
        [encoder setTexture:self.velocityTexture atIndex:0];
        [encoder setTexture:self.vorticityTexture atIndex:1];
        [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

        [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
        [encoder endEncoding];
    }

    // Apply vorticity force
    {
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        encoder.label = @"Apply Vorticity Force";

        [encoder setComputePipelineState:self.vorticityForcePipeline];
        [encoder setTexture:self.velocityTexture atIndex:0];
        [encoder setTexture:self.vorticityTexture atIndex:1];
        [encoder setTexture:self.velocityTempTexture atIndex:2];
        [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

        [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
        [encoder endEncoding];
    }

    // Swap
    id<MTLTexture> temp = self.velocityTexture;
    self.velocityTexture = self.velocityTempTexture;
    self.velocityTempTexture = temp;
}

- (void)computeDivergenceWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Compute Divergence";

    [encoder setComputePipelineState:self.divergencePipeline];
    [encoder setTexture:self.velocityTexture atIndex:0];
    [encoder setTexture:self.divergenceTexture atIndex:1];
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];
}

- (void)solvePressureWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    // Clear pressure
    {
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        encoder.label = @"Clear Pressure";

        [encoder setComputePipelineState:self.clearPipeline];
        [encoder setTexture:self.pressureTexture atIndex:0];

        [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
        [encoder endEncoding];
    }

    // Jacobi iterations
    for (uint32_t i = 0; i < self.config.jacobiIterations; i++) {
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        encoder.label = [NSString stringWithFormat:@"Jacobi %d", i];

        [encoder setComputePipelineState:self.pressurePipeline];
        [encoder setTexture:self.pressureTexture atIndex:0];
        [encoder setTexture:self.divergenceTexture atIndex:1];
        [encoder setTexture:self.pressureTempTexture atIndex:2];
        [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

        [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
        [encoder endEncoding];

        // Swap pressure buffers
        id<MTLTexture> temp = self.pressureTexture;
        self.pressureTexture = self.pressureTempTexture;
        self.pressureTempTexture = temp;
    }
}

- (void)subtractGradientWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Subtract Gradient";

    [encoder setComputePipelineState:self.gradientSubtractPipeline];
    [encoder setTexture:self.velocityTexture atIndex:0];
    [encoder setTexture:self.pressureTexture atIndex:1];
    [encoder setTexture:self.velocityTempTexture atIndex:2];
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];

    // Swap
    id<MTLTexture> temp = self.velocityTexture;
    self.velocityTexture = self.velocityTempTexture;
    self.velocityTempTexture = temp;
}

- (void)advectDyeWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Advect Dye";

    [encoder setComputePipelineState:self.advectionPipeline];
    [encoder setTexture:self.velocityTexture atIndex:0];
    [encoder setTexture:self.dyeTexture atIndex:1];
    [encoder setTexture:self.dyeTempTexture atIndex:2];
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];

    float dissipation = self.config.dyeDissipation;
    [encoder setBytes:&dissipation length:sizeof(float) atIndex:1];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];

    // Swap
    id<MTLTexture> temp = self.dyeTexture;
    self.dyeTexture = self.dyeTempTexture;
    self.dyeTempTexture = temp;
}

- (void)reset {
    // Clear all textures
    id<MTLCommandBuffer> commandBuffer = [self.commandQueue commandBuffer];

    if (self.clearPipeline) {
        NSArray *textures = @[self.velocityTexture, self.velocityTempTexture,
                              self.dyeTexture, self.dyeTempTexture,
                              self.pressureTexture, self.pressureTempTexture,
                              self.divergenceTexture, self.vorticityTexture];

        for (id<MTLTexture> texture in textures) {
            id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
            [encoder setComputePipelineState:self.clearPipeline];
            [encoder setTexture:texture atIndex:0];
            [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
            [encoder endEncoding];
        }
    }

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];

    self.simulationTime = 0.0f;
    NSLog(@"[FluidSimulation] Reset");
}

#pragma mark - Impulse Methods

- (void)addImpulse:(FluidImpulse)impulse commandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    [self addVelocityAtPosition:impulse.position
                       velocity:impulse.velocity
                         radius:impulse.radius
                  commandBuffer:commandBuffer];

    [self addDyeAtPosition:impulse.position
                     color:impulse.color
                    radius:impulse.radius
                   density:impulse.density
             commandBuffer:commandBuffer];
}

- (void)addVelocityAtPosition:(simd_float2)position
                     velocity:(simd_float2)velocity
                       radius:(float)radius
                commandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (!self.addImpulsePipeline) {
        return;
    }

    // Update impulse buffer
    FluidImpulse *impulse = (FluidImpulse *)self.impulseBuffer.contents;
    impulse->position = position;
    impulse->velocity = velocity;
    impulse->radius = radius;

    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Add Velocity Impulse";

    [encoder setComputePipelineState:self.addImpulsePipeline];
    [encoder setTexture:self.velocityTexture atIndex:0];
    [encoder setTexture:self.velocityTempTexture atIndex:1];
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];
    [encoder setBuffer:self.impulseBuffer offset:0 atIndex:1];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];

    // Swap
    id<MTLTexture> temp = self.velocityTexture;
    self.velocityTexture = self.velocityTempTexture;
    self.velocityTempTexture = temp;
}

- (void)addDyeAtPosition:(simd_float2)position
                   color:(simd_float3)color
                  radius:(float)radius
                 density:(float)density
           commandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (!self.addDyePipeline) {
        return;
    }

    // Update impulse buffer
    FluidImpulse *impulse = (FluidImpulse *)self.impulseBuffer.contents;
    impulse->position = position;
    impulse->color = color;
    impulse->radius = radius;
    impulse->density = density;

    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    encoder.label = @"Add Dye";

    [encoder setComputePipelineState:self.addDyePipeline];
    [encoder setTexture:self.dyeTexture atIndex:0];
    [encoder setTexture:self.dyeTempTexture atIndex:1];
    [encoder setBuffer:self.paramsBuffer offset:0 atIndex:0];
    [encoder setBuffer:self.impulseBuffer offset:0 atIndex:1];

    [encoder dispatchThreadgroups:self.threadGroupCount threadsPerThreadgroup:self.threadGroupSize];
    [encoder endEncoding];

    // Swap
    id<MTLTexture> temp = self.dyeTexture;
    self.dyeTexture = self.dyeTempTexture;
    self.dyeTempTexture = temp;
}

#pragma mark - Visualization

- (id<MTLTexture>)visualizationTexture {
    return self.dyeTexture;
}

- (id<MTLTexture>)velocityVisualizationTexture {
    return self.velocityTexture;
}

@end
