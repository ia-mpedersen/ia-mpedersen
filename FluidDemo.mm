//
//  FluidDemo.mm
//  Navier-Stokes Fluid Simulation
//
//  Interactive macOS application demonstrating fluid simulation
//

#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>
#import "FluidRenderer.h"

#pragma mark - Custom MTKView for Mouse Events

@interface FluidMetalView : MTKView

@property (nonatomic, weak) FluidRenderer *fluidRenderer;

@end

@implementation FluidMetalView

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (simd_float2)normalizedPositionForEvent:(NSEvent *)event {
    NSPoint location = [self convertPoint:event.locationInWindow fromView:nil];
    return simd_make_float2(location.x / self.bounds.size.width,
                            1.0f - location.y / self.bounds.size.height);  // Flip Y
}

- (void)mouseDown:(NSEvent *)event {
    simd_float2 pos = [self normalizedPositionForEvent:event];
    [self.fluidRenderer mouseDownAtPosition:pos];
}

- (void)mouseDragged:(NSEvent *)event {
    simd_float2 pos = [self normalizedPositionForEvent:event];
    [self.fluidRenderer mouseDraggedToPosition:pos];
}

- (void)mouseUp:(NSEvent *)event {
    [self.fluidRenderer mouseUp];
}

- (void)keyDown:(NSEvent *)event {
    switch ([event.characters characterAtIndex:0]) {
        case ' ':
            [self.fluidRenderer togglePause];
            break;
        case 'r':
        case 'R':
            [self.fluidRenderer resetSimulation];
            break;
        case 'v':
        case 'V':
            [self.fluidRenderer cycleVisualizationMode];
            break;
        case 'c':
        case 'C':
            self.fluidRenderer.autoColorCycle = !self.fluidRenderer.autoColorCycle;
            NSLog(@"Auto color cycle: %@", self.fluidRenderer.autoColorCycle ? @"ON" : @"OFF");
            break;
        case '.':
            [self.fluidRenderer stepFrame];
            break;
        case '+':
        case '=':
            self.fluidRenderer.dyeBrushRadius = MIN(self.fluidRenderer.dyeBrushRadius * 1.2f, 0.2f);
            NSLog(@"Brush radius: %.3f", self.fluidRenderer.dyeBrushRadius);
            break;
        case '-':
        case '_':
            self.fluidRenderer.dyeBrushRadius = MAX(self.fluidRenderer.dyeBrushRadius / 1.2f, 0.005f);
            NSLog(@"Brush radius: %.3f", self.fluidRenderer.dyeBrushRadius);
            break;
        case '1':
            self.fluidRenderer.visualizationMode = FluidVisualizationModeDye;
            NSLog(@"Visualization: Dye");
            break;
        case '2':
            self.fluidRenderer.visualizationMode = FluidVisualizationModeVelocity;
            NSLog(@"Visualization: Velocity");
            break;
        case '3':
            self.fluidRenderer.visualizationMode = FluidVisualizationModePressure;
            NSLog(@"Visualization: Pressure");
            break;
        case '4':
            self.fluidRenderer.visualizationMode = FluidVisualizationModeVorticity;
            NSLog(@"Visualization: Vorticity");
            break;
        case '5':
            self.fluidRenderer.visualizationMode = FluidVisualizationModeBloom;
            NSLog(@"Visualization: Bloom");
            break;
        default:
            [super keyDown:event];
            break;
    }
}

@end

#pragma mark - Application Delegate

@interface FluidAppDelegate : NSObject <NSApplicationDelegate>

@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) FluidMetalView *metalView;
@property (nonatomic, strong) FluidRenderer *renderer;
@property (nonatomic, strong) NSTimer *splatTimer;

@end

@implementation FluidAppDelegate

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [self setupWindow];
    [self setupMetal];
    [self printHelp];

    // Optional: Start automatic splats
    // [self startAutoSplats];
}

- (void)setupWindow {
    NSRect frame = NSMakeRect(0, 0, 1024, 768);
    NSWindowStyleMask style = NSWindowStyleMaskTitled |
                              NSWindowStyleMaskClosable |
                              NSWindowStyleMaskResizable |
                              NSWindowStyleMaskMiniaturizable;

    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];

    self.window.title = @"Navier-Stokes Fluid Simulation";
    self.window.minSize = NSMakeSize(400, 300);
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
}

- (void)setupMetal {
    // Create Metal device
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"Error: Metal is not supported on this device");
        [NSApp terminate:nil];
        return;
    }

    NSLog(@"Using Metal device: %@", device.name);
    NSLog(@"Max buffer length: %lu MB", (unsigned long)(device.maxBufferLength / (1024 * 1024)));

    // Create MTKView
    self.metalView = [[FluidMetalView alloc] initWithFrame:self.window.contentView.bounds
                                                    device:device];
    self.metalView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    // Configure renderer
    MetalRendererConfig *renderConfig = [MetalRendererConfig defaultConfig];
    renderConfig.sampleCount = 1;  // No MSAA for fluid (already smooth)

    // Configure simulation
    FluidSimulationConfig *simConfig = [FluidSimulationConfig defaultConfig];
    // Adjust for performance vs quality
    simConfig.gridWidth = 512;
    simConfig.gridHeight = 512;
    simConfig.jacobiIterations = 40;
    simConfig.vorticityStrength = 30.0f;

    // Create renderer
    NSError *error = nil;
    self.renderer = [[FluidRenderer alloc] initWithDevice:device
                                                   config:renderConfig
                                         simulationConfig:simConfig
                                                    error:&error];

    if (!self.renderer) {
        NSLog(@"Error: Failed to create fluid renderer: %@", error.localizedDescription);
        [NSApp terminate:nil];
        return;
    }

    // Setup renderer with view
    if (![self.renderer setupWithView:self.metalView error:&error]) {
        NSLog(@"Warning: Setup incomplete: %@", error.localizedDescription);
    }

    // Connect view to renderer
    self.metalView.fluidRenderer = self.renderer;

    // Add view to window
    [self.window.contentView addSubview:self.metalView];

    // Make view first responder for keyboard events
    [self.window makeFirstResponder:self.metalView];
}

- (void)startAutoSplats {
    self.splatTimer = [NSTimer scheduledTimerWithTimeInterval:0.5
                                                       target:self
                                                     selector:@selector(addRandomSplat)
                                                     userInfo:nil
                                                      repeats:YES];
}

- (void)addRandomSplat {
    float x = (float)arc4random() / UINT32_MAX;
    float y = (float)arc4random() / UINT32_MAX;
    float angle = ((float)arc4random() / UINT32_MAX) * M_PI * 2.0f;
    float speed = 2.0f + ((float)arc4random() / UINT32_MAX) * 3.0f;

    simd_float2 position = simd_make_float2(x, y);
    simd_float2 velocity = simd_make_float2(cosf(angle), sinf(angle)) * speed;

    // Random color
    float hue = (float)arc4random() / UINT32_MAX;
    simd_float3 color = [self hsvToRgb:simd_make_float3(hue, 0.9f, 1.0f)];

    [self.renderer addSplatAtPosition:position
                             velocity:velocity
                                color:color
                               radius:0.03f];
}

- (simd_float3)hsvToRgb:(simd_float3)hsv {
    float h = hsv.x;
    float s = hsv.y;
    float v = hsv.z;

    float c = v * s;
    float x = c * (1.0f - fabsf(fmodf(h * 6.0f, 2.0f) - 1.0f));
    float m = v - c;

    simd_float3 rgb;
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

- (void)printHelp {
    NSLog(@"\n=== Navier-Stokes Fluid Simulation ===");
    NSLog(@"Controls:");
    NSLog(@"  Mouse drag  - Add fluid/dye");
    NSLog(@"  Space       - Pause/Resume");
    NSLog(@"  R           - Reset simulation");
    NSLog(@"  V           - Cycle visualization mode");
    NSLog(@"  C           - Toggle auto color cycle");
    NSLog(@"  1-5         - Select visualization mode");
    NSLog(@"    1: Dye");
    NSLog(@"    2: Velocity");
    NSLog(@"    3: Pressure");
    NSLog(@"    4: Vorticity");
    NSLog(@"    5: Bloom");
    NSLog(@"  +/-         - Adjust brush size");
    NSLog(@"  .           - Step frame (when paused)");
    NSLog(@"=====================================\n");
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    [self.splatTimer invalidate];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    return YES;
}

@end

#pragma mark - Main Entry Point

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];

        FluidAppDelegate *delegate = [[FluidAppDelegate alloc] init];
        app.delegate = delegate;

        // Create menu bar
        NSMenu *menuBar = [[NSMenu alloc] init];

        // Application menu
        NSMenuItem *appMenuItem = [[NSMenuItem alloc] init];
        [menuBar addItem:appMenuItem];

        NSMenu *appMenu = [[NSMenu alloc] init];

        [appMenu addItemWithTitle:@"About Fluid Simulation"
                           action:@selector(orderFrontStandardAboutPanel:)
                    keyEquivalent:@""];
        [appMenu addItem:[NSMenuItem separatorItem]];

        NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit"
                                                          action:@selector(terminate:)
                                                   keyEquivalent:@"q"];
        [appMenu addItem:quitItem];
        appMenuItem.submenu = appMenu;

        // View menu
        NSMenuItem *viewMenuItem = [[NSMenuItem alloc] init];
        [menuBar addItem:viewMenuItem];

        NSMenu *viewMenu = [[NSMenu alloc] initWithTitle:@"View"];

        [viewMenu addItemWithTitle:@"Dye" action:nil keyEquivalent:@"1"];
        [viewMenu addItemWithTitle:@"Velocity" action:nil keyEquivalent:@"2"];
        [viewMenu addItemWithTitle:@"Pressure" action:nil keyEquivalent:@"3"];
        [viewMenu addItemWithTitle:@"Vorticity" action:nil keyEquivalent:@"4"];
        [viewMenu addItemWithTitle:@"Bloom" action:nil keyEquivalent:@"5"];

        viewMenuItem.submenu = viewMenu;

        // Simulation menu
        NSMenuItem *simMenuItem = [[NSMenuItem alloc] init];
        [menuBar addItem:simMenuItem];

        NSMenu *simMenu = [[NSMenu alloc] initWithTitle:@"Simulation"];

        [simMenu addItemWithTitle:@"Pause/Resume" action:nil keyEquivalent:@" "];
        [simMenu addItemWithTitle:@"Reset" action:nil keyEquivalent:@"r"];
        [simMenu addItemWithTitle:@"Step Frame" action:nil keyEquivalent:@"."];

        simMenuItem.submenu = simMenu;

        app.mainMenu = menuBar;

        [app activateIgnoringOtherApps:YES];
        [app run];
    }
    return 0;
}
