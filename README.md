# Metal Framework with Navier-Stokes Fluid Simulation

A comprehensive Metal rendering framework for macOS/iOS with a GPU-accelerated 2D Navier-Stokes fluid dynamics simulation.

## Project Structure

### Core Metal Framework
| File | Description |
|------|-------------|
| `MetalRenderer.h/mm` | Core renderer with device, command queue, and pipeline setup |
| `Shaders.metal` | Basic vertex, fragment, and compute shaders |
| `ExampleRenderer.h/mm` | Example subclass with rotating cube demo |
| `main.mm` | Basic Metal demo application |

### Fluid Simulation
| File | Description |
|------|-------------|
| `FluidSimulation.h/mm` | Navier-Stokes simulation engine |
| `FluidShaders.metal` | Compute shaders for fluid dynamics |
| `FluidRenderer.h/mm` | Visualization renderer with mouse interaction |
| `FluidDemo.mm` | Interactive fluid simulation application |

## Navier-Stokes Simulation

The fluid simulation implements the incompressible Navier-Stokes equations using a GPU-accelerated grid-based approach:

### Algorithm Steps (per frame)

1. **Advection** - Semi-Lagrangian method traces particles backwards through the velocity field
2. **Vorticity Confinement** - Enhances small-scale vortices lost to numerical dissipation
3. **Divergence** - Computes velocity field divergence
4. **Pressure Solve** - Jacobi iteration solves the Poisson equation for pressure
5. **Projection** - Subtracts pressure gradient to enforce incompressibility
6. **Dye Advection** - Moves visual dye through the velocity field

### Physics Parameters

```objc
FluidSimulationConfig *config = [FluidSimulationConfig defaultConfig];
config.gridWidth = 512;           // Simulation resolution
config.gridHeight = 512;
config.viscosity = 0.0001f;       // Fluid viscosity
config.diffusion = 0.0001f;       // Dye diffusion rate
config.dissipation = 0.99f;       // Velocity decay per frame
config.dyeDissipation = 0.98f;    // Dye fade rate
config.jacobiIterations = 40;     // Pressure solver accuracy
config.vorticityStrength = 30.0f; // Curl enhancement
config.timeStep = 1.0f / 60.0f;   // Simulation timestep
```

### Visualization Modes

- **Dye** - Colored fluid visualization
- **Velocity** - Direction (RG) and magnitude (B) field
- **Pressure** - Red (positive) / Blue (negative) pressure
- **Vorticity** - Curl field (rotation visualization)
- **Bloom** - Dye with glow post-processing

## Building

### Fluid Simulation Demo

```bash
# Compile all Metal shaders
xcrun -sdk macosx metal -c Shaders.metal -o Shaders.air
xcrun -sdk macosx metal -c FluidShaders.metal -o FluidShaders.air
xcrun -sdk macosx metallib Shaders.air FluidShaders.air -o default.metallib

# Compile fluid demo
clang++ -fobjc-arc -framework Cocoa -framework Metal -framework MetalKit \
    -std=c++17 \
    MetalRenderer.mm FluidSimulation.mm FluidRenderer.mm FluidDemo.mm \
    -o FluidDemo

# Run
./FluidDemo
```

### Basic Metal Demo

```bash
xcrun -sdk macosx metal -c Shaders.metal -o Shaders.air
xcrun -sdk macosx metallib Shaders.air -o default.metallib

clang++ -fobjc-arc -framework Cocoa -framework Metal -framework MetalKit \
    -std=c++17 \
    MetalRenderer.mm ExampleRenderer.mm main.mm \
    -o MetalExample

./MetalExample
```

## Controls (Fluid Demo)

| Key | Action |
|-----|--------|
| Mouse drag | Add fluid and dye |
| Space | Pause/Resume simulation |
| R | Reset simulation |
| V | Cycle visualization mode |
| C | Toggle auto color cycling |
| 1-5 | Select visualization mode |
| +/- | Adjust brush size |
| . | Step single frame (when paused) |

## Usage Examples

### Basic Fluid Renderer Setup

```objc
#import "FluidRenderer.h"

id<MTLDevice> device = MTLCreateSystemDefaultDevice();

MetalRendererConfig *renderConfig = [MetalRendererConfig defaultConfig];
FluidSimulationConfig *simConfig = [FluidSimulationConfig defaultConfig];

NSError *error = nil;
FluidRenderer *renderer = [[FluidRenderer alloc] initWithDevice:device
                                                         config:renderConfig
                                               simulationConfig:simConfig
                                                          error:&error];

MTKView *view = [[MTKView alloc] initWithFrame:frame device:device];
[renderer setupWithView:view error:&error];
```

### Adding Fluid Programmatically

```objc
// Add a splat with velocity and color
[renderer addSplatAtPosition:simd_make_float2(0.5f, 0.5f)  // Center
                    velocity:simd_make_float2(2.0f, 1.0f)  // Moving right-up
                       color:simd_make_float3(1.0f, 0.3f, 0.1f)  // Orange
                      radius:0.05f];

// Or use the simulation directly
FluidImpulse impulse = {
    .position = simd_make_float2(0.3f, 0.7f),
    .velocity = simd_make_float2(-1.0f, 0.5f),
    .color = simd_make_float3(0.2f, 0.5f, 1.0f),
    .radius = 0.03f,
    .density = 1.0f
};

id<MTLCommandBuffer> cmdBuffer = [commandQueue commandBuffer];
[simulation addImpulse:impulse commandBuffer:cmdBuffer];
[cmdBuffer commit];
```

### Accessing Simulation Textures

```objc
// For custom rendering/post-processing
id<MTLTexture> dyeField = renderer.simulation.dyeTexture;
id<MTLTexture> velocityField = renderer.simulation.velocityTexture;
id<MTLTexture> pressureField = renderer.simulation.pressureTexture;
id<MTLTexture> vorticityField = renderer.simulation.vorticityTexture;
```

## Compute Shader Functions

### Fluid Simulation Kernels
| Kernel | Description |
|--------|-------------|
| `advectKernel` | Semi-Lagrangian advection |
| `divergenceKernel` | Compute velocity divergence |
| `jacobiKernel` | Pressure Poisson solver iteration |
| `gradientSubtractKernel` | Velocity projection |
| `vorticityKernel` | Compute curl of velocity |
| `vorticityForceKernel` | Apply vorticity confinement |
| `addImpulseKernel` | Add velocity at point |
| `addDyeKernel` | Add color at point |
| `clearKernel` | Clear texture to zero |
| `copyKernel` | Copy texture contents |

### Visualization Shaders
| Shader | Description |
|--------|-------------|
| `fluidVisualizationVertex` | Fullscreen triangle vertex shader |
| `fluidDyeFragment` | Render dye with tonemapping |
| `fluidVelocityFragment` | Velocity field as RGB |
| `fluidPressureFragment` | Pressure as red/blue divergence |
| `fluidVorticityFragment` | Vorticity as cyan/magenta |
| `fluidBloomFragment` | Dye with bloom effect |

## Performance Tips

1. **Grid Resolution**: 512x512 is good balance; 1024x1024 for high quality
2. **Jacobi Iterations**: 20-40 for real-time, 80+ for accuracy
3. **Dissipation**: Lower values = longer-lasting motion (but may accumulate error)
4. **Vorticity**: Higher values create more turbulent, swirling motion

## Requirements

- macOS 10.13+ / iOS 11.0+ / tvOS 11.0+
- Xcode 12+ (Metal shader compiler)
- GPU with Metal support

## References

- Jos Stam, "Stable Fluids" (SIGGRAPH 1999)
- GPU Gems Chapter 38: Fast Fluid Dynamics Simulation
- Nvidia CUDA Samples: Smoke Particles

## License

MIT License - Use freely in your projects.
