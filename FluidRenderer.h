//
//  FluidRenderer.h
//  Navier-Stokes Fluid Simulation
//
//  Metal renderer for fluid visualization with mouse interaction
//

#import "MetalRenderer.h"
#import "FluidSimulation.h"

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, FluidVisualizationMode) {
    FluidVisualizationModeDye = 0,
    FluidVisualizationModeVelocity,
    FluidVisualizationModePressure,
    FluidVisualizationModeVorticity,
    FluidVisualizationModeBloom,
};

@interface FluidRenderer : MetalRenderer

// Fluid simulation
@property (nonatomic, strong, readonly) FluidSimulation *simulation;

// Visualization
@property (nonatomic, assign) FluidVisualizationMode visualizationMode;
@property (nonatomic, assign) float dyeBrushRadius;
@property (nonatomic, assign) float velocityMultiplier;

// Interaction state
@property (nonatomic, assign) BOOL isInteracting;
@property (nonatomic, assign) simd_float2 currentMousePosition;
@property (nonatomic, assign) simd_float2 previousMousePosition;

// Colors
@property (nonatomic, assign) simd_float3 currentColor;
@property (nonatomic, assign) BOOL autoColorCycle;
@property (nonatomic, assign) float colorHue;

#pragma mark - Initialization

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                 config:(MetalRendererConfig *)config
                       simulationConfig:(FluidSimulationConfig *)simConfig
                                  error:(NSError **)error;

#pragma mark - Interaction

/// Handle mouse/touch down at normalized position [0,1]
- (void)mouseDownAtPosition:(simd_float2)position;

/// Handle mouse/touch drag to normalized position [0,1]
- (void)mouseDraggedToPosition:(simd_float2)position;

/// Handle mouse/touch up
- (void)mouseUp;

/// Add a splat (impulse) at position with velocity
- (void)addSplatAtPosition:(simd_float2)position
                  velocity:(simd_float2)velocity
                     color:(simd_float3)color
                    radius:(float)radius;

#pragma mark - Control

/// Reset the simulation
- (void)resetSimulation;

/// Toggle pause
- (void)togglePause;

/// Cycle visualization mode
- (void)cycleVisualizationMode;

/// Step through one frame (when paused)
- (void)stepFrame;

@end

NS_ASSUME_NONNULL_END
