//
//  FluidSimulation.h
//  Navier-Stokes Fluid Simulation
//
//  GPU-accelerated 2D fluid simulation using Metal compute shaders
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

NS_ASSUME_NONNULL_BEGIN

#pragma mark - Simulation Parameters

typedef struct {
    uint32_t width;
    uint32_t height;
    float dx;              // Grid spacing
    float dt;              // Time step
    float viscosity;       // Kinematic viscosity
    float diffusion;       // Dye diffusion rate
    float dissipation;     // Velocity dissipation
    float dyeDissipation;  // Dye dissipation
    uint32_t jacobiIterations;  // Pressure solver iterations
    float vorticityStrength;    // Vorticity confinement
} FluidParams;

typedef struct {
    simd_float2 position;  // Normalized [0,1]
    simd_float2 velocity;
    simd_float3 color;
    float radius;
    float density;
} FluidImpulse;

#pragma mark - Fluid Simulation Configuration

@interface FluidSimulationConfig : NSObject

@property (nonatomic, assign) uint32_t gridWidth;
@property (nonatomic, assign) uint32_t gridHeight;
@property (nonatomic, assign) float viscosity;
@property (nonatomic, assign) float diffusion;
@property (nonatomic, assign) float dissipation;
@property (nonatomic, assign) float dyeDissipation;
@property (nonatomic, assign) uint32_t jacobiIterations;
@property (nonatomic, assign) float vorticityStrength;
@property (nonatomic, assign) float timeStep;

+ (instancetype)defaultConfig;
+ (instancetype)highQualityConfig;

@end

#pragma mark - Fluid Simulation

@interface FluidSimulation : NSObject

// Metal resources
@property (nonatomic, strong, readonly) id<MTLDevice> device;
@property (nonatomic, strong, readonly) id<MTLCommandQueue> commandQueue;

// Simulation textures (for visualization)
@property (nonatomic, strong, readonly) id<MTLTexture> velocityTexture;
@property (nonatomic, strong, readonly) id<MTLTexture> dyeTexture;
@property (nonatomic, strong, readonly) id<MTLTexture> pressureTexture;
@property (nonatomic, strong, readonly) id<MTLTexture> divergenceTexture;
@property (nonatomic, strong, readonly) id<MTLTexture> vorticityTexture;

// Configuration
@property (nonatomic, strong, readonly) FluidSimulationConfig *config;
@property (nonatomic, assign, readonly) BOOL isInitialized;

// Simulation state
@property (nonatomic, assign) BOOL paused;
@property (nonatomic, assign) float simulationTime;

#pragma mark - Initialization

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                           commandQueue:(id<MTLCommandQueue>)commandQueue
                                 config:(FluidSimulationConfig *)config
                                  error:(NSError **)error;

#pragma mark - Simulation Control

/// Perform one simulation step
- (void)stepWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;

/// Reset simulation to initial state
- (void)reset;

/// Add an impulse (force + dye) at a position
- (void)addImpulse:(FluidImpulse)impulse
     commandBuffer:(id<MTLCommandBuffer>)commandBuffer;

/// Add velocity at a normalized position
- (void)addVelocityAtPosition:(simd_float2)position
                     velocity:(simd_float2)velocity
                       radius:(float)radius
                commandBuffer:(id<MTLCommandBuffer>)commandBuffer;

/// Add dye (color) at a normalized position
- (void)addDyeAtPosition:(simd_float2)position
                   color:(simd_float3)color
                  radius:(float)radius
                 density:(float)density
           commandBuffer:(id<MTLCommandBuffer>)commandBuffer;

#pragma mark - Visualization

/// Get a texture suitable for rendering (dye field)
- (id<MTLTexture>)visualizationTexture;

/// Get velocity field for visualization
- (id<MTLTexture>)velocityVisualizationTexture;

@end

NS_ASSUME_NONNULL_END
