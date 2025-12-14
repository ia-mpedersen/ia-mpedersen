//
//  main.mm
//  Metal Initialization
//
//  Example macOS application demonstrating Metal initialization
//

#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>
#import "ExampleRenderer.h"

#pragma mark - Application Delegate

@interface AppDelegate : NSObject <NSApplicationDelegate>

@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) MTKView *metalView;
@property (nonatomic, strong) ExampleRenderer *renderer;

@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [self setupWindow];
    [self setupMetal];
}

- (void)setupWindow {
    // Create window
    NSRect frame = NSMakeRect(0, 0, 800, 600);
    NSWindowStyleMask style = NSWindowStyleMaskTitled |
                              NSWindowStyleMaskClosable |
                              NSWindowStyleMaskResizable |
                              NSWindowStyleMaskMiniaturizable;

    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];

    self.window.title = @"Metal Initialization Example";
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
}

- (void)setupMetal {
    // Create Metal device
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"Metal is not supported on this device");
        [NSApp terminate:nil];
        return;
    }

    NSLog(@"Using Metal device: %@", device.name);

    // Create MTKView
    self.metalView = [[MTKView alloc] initWithFrame:self.window.contentView.bounds
                                             device:device];
    self.metalView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    // Create renderer with configuration
    MetalRendererConfig *config = [MetalRendererConfig defaultConfig];
    config.sampleCount = 4; // Enable 4x MSAA

    self.renderer = [[ExampleRenderer alloc] initWithDevice:device config:config];

    if (!self.renderer) {
        NSLog(@"Failed to create renderer");
        [NSApp terminate:nil];
        return;
    }

    // Setup renderer with view
    NSError *error = nil;
    if (![self.renderer setupWithView:self.metalView error:&error]) {
        NSLog(@"Failed to setup renderer: %@", error.localizedDescription);
        // Continue anyway - shaders might not be compiled yet
    }

    // Load geometry
    [self.renderer loadCubeGeometry];
    // Alternative: [self.renderer loadTriangleGeometry];

    // Add view to window
    [self.window.contentView addSubview:self.metalView];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    return YES;
}

@end

#pragma mark - Main Entry Point

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        // Create application
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];

        // Create and set delegate
        AppDelegate *delegate = [[AppDelegate alloc] init];
        app.delegate = delegate;

        // Create menu bar
        NSMenu *menuBar = [[NSMenu alloc] init];
        NSMenuItem *appMenuItem = [[NSMenuItem alloc] init];
        [menuBar addItem:appMenuItem];

        NSMenu *appMenu = [[NSMenu alloc] init];
        NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit"
                                                          action:@selector(terminate:)
                                                   keyEquivalent:@"q"];
        [appMenu addItem:quitItem];
        appMenuItem.submenu = appMenu;

        app.mainMenu = menuBar;

        // Run
        [app activateIgnoringOtherApps:YES];
        [app run];
    }
    return 0;
}

#pragma mark - Alternative: iOS/tvOS Usage Example

/*
 For iOS/tvOS, you would use this pattern instead:

 // In your ViewController.m or ViewController.mm:

 @interface ViewController ()
 @property (nonatomic, strong) MTKView *metalView;
 @property (nonatomic, strong) ExampleRenderer *renderer;
 @end

 @implementation ViewController

 - (void)viewDidLoad {
     [super viewDidLoad];

     // Get Metal device
     id<MTLDevice> device = MTLCreateSystemDefaultDevice();
     if (!device) {
         NSLog(@"Metal is not supported on this device");
         return;
     }

     // Setup MTKView
     self.metalView = (MTKView *)self.view;
     self.metalView.device = device;

     // Create and setup renderer
     self.renderer = [[ExampleRenderer alloc] initWithDevice:device
                                                      config:[MetalRendererConfig defaultConfig]];

     NSError *error = nil;
     [self.renderer setupWithView:self.metalView error:&error];

     // Load geometry
     [self.renderer loadCubeGeometry];
 }

 @end

 // In your storyboard, set the view class to MTKView
*/

#pragma mark - Alternative: Headless/Offscreen Rendering

/*
 For offscreen rendering without a view:

 id<MTLDevice> device = MTLCreateSystemDefaultDevice();
 MetalRenderer *renderer = [[MetalRenderer alloc] initWithDevice:device];

 // Create offscreen texture
 MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                 width:1920
                                                                                height:1080
                                                                             mipmapped:NO];
 desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
 desc.storageMode = MTLStorageModePrivate;
 id<MTLTexture> renderTarget = [device newTextureWithDescriptor:desc];

 // Render to texture
 id<MTLCommandBuffer> commandBuffer = [renderer.commandQueue commandBuffer];

 MTLRenderPassDescriptor *passDesc = [[MTLRenderPassDescriptor alloc] init];
 passDesc.colorAttachments[0].texture = renderTarget;
 passDesc.colorAttachments[0].loadAction = MTLLoadActionClear;
 passDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
 passDesc.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);

 id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:passDesc];
 // ... encode draw calls ...
 [encoder endEncoding];

 [commandBuffer commit];
 [commandBuffer waitUntilCompleted];
*/
