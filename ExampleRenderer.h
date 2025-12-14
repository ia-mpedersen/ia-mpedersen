//
//  ExampleRenderer.h
//  Metal Initialization
//
//  Example subclass showing how to use MetalRenderer
//

#import "MetalRenderer.h"

NS_ASSUME_NONNULL_BEGIN

@interface ExampleRenderer : MetalRenderer

/// Rotation angle for animated rendering
@property (nonatomic, assign) float rotationAngle;

/// Enable/disable animation
@property (nonatomic, assign) BOOL animationEnabled;

/// Load example geometry (a colored triangle)
- (void)loadTriangleGeometry;

/// Load example geometry (a colored cube)
- (void)loadCubeGeometry;

@end

NS_ASSUME_NONNULL_END
