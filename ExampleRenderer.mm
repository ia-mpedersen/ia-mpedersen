//
//  ExampleRenderer.mm
//  Metal Initialization
//
//  Example subclass showing how to use MetalRenderer
//

#import "ExampleRenderer.h"

#pragma mark - Matrix Utilities

static simd_float4x4 matrix_identity() {
    return (simd_float4x4){
        .columns[0] = {1, 0, 0, 0},
        .columns[1] = {0, 1, 0, 0},
        .columns[2] = {0, 0, 1, 0},
        .columns[3] = {0, 0, 0, 1}
    };
}

static simd_float4x4 matrix_rotation_y(float radians) {
    float c = cosf(radians);
    float s = sinf(radians);
    return (simd_float4x4){
        .columns[0] = { c, 0, s, 0},
        .columns[1] = { 0, 1, 0, 0},
        .columns[2] = {-s, 0, c, 0},
        .columns[3] = { 0, 0, 0, 1}
    };
}

static simd_float4x4 matrix_rotation_x(float radians) {
    float c = cosf(radians);
    float s = sinf(radians);
    return (simd_float4x4){
        .columns[0] = {1, 0,  0, 0},
        .columns[1] = {0, c, -s, 0},
        .columns[2] = {0, s,  c, 0},
        .columns[3] = {0, 0,  0, 1}
    };
}

static simd_float4x4 matrix_translation(float x, float y, float z) {
    return (simd_float4x4){
        .columns[0] = {1, 0, 0, 0},
        .columns[1] = {0, 1, 0, 0},
        .columns[2] = {0, 0, 1, 0},
        .columns[3] = {x, y, z, 1}
    };
}

static simd_float4x4 matrix_perspective(float fovyRadians, float aspect, float nearZ, float farZ) {
    float ys = 1 / tanf(fovyRadians * 0.5f);
    float xs = ys / aspect;
    float zs = farZ / (nearZ - farZ);
    return (simd_float4x4){
        .columns[0] = {xs,  0,  0,  0},
        .columns[1] = { 0, ys,  0,  0},
        .columns[2] = { 0,  0, zs, -1},
        .columns[3] = { 0,  0, zs * nearZ, 0}
    };
}

static simd_float4x4 matrix_multiply(simd_float4x4 a, simd_float4x4 b) {
    return simd_mul(a, b);
}

#pragma mark - ExampleRenderer Private

@interface ExampleRenderer ()

@property (nonatomic, strong) id<MTLBuffer> vertexBuffer;
@property (nonatomic, strong) id<MTLBuffer> indexBuffer;
@property (nonatomic, strong) id<MTLBuffer> uniformBuffer;
@property (nonatomic, assign) NSUInteger vertexCount;
@property (nonatomic, assign) NSUInteger indexCount;
@property (nonatomic, assign) BOOL useIndexBuffer;

@end

#pragma mark - ExampleRenderer Implementation

@implementation ExampleRenderer

- (instancetype)initWithDevice:(id<MTLDevice>)device
                        config:(MetalRendererConfig *)config {
    self = [super initWithDevice:device config:config];
    if (self) {
        _rotationAngle = 0.0f;
        _animationEnabled = YES;
        _useIndexBuffer = NO;

        // Create uniform buffer
        _uniformBuffer = [self createBufferWithLength:sizeof(MetalUniforms)
                                              options:MTLResourceStorageModeShared];
        _uniformBuffer.label = @"Uniform Buffer";
    }
    return self;
}

- (void)loadTriangleGeometry {
    // Define a simple colored triangle
    MetalVertex triangleVertices[] = {
        // Position                 Color                       TexCoord
        {{ 0.0f,  0.5f, 0.0f},  {1.0f, 0.0f, 0.0f, 1.0f},  {0.5f, 0.0f}},  // Top (red)
        {{-0.5f, -0.5f, 0.0f},  {0.0f, 1.0f, 0.0f, 1.0f},  {0.0f, 1.0f}},  // Bottom-left (green)
        {{ 0.5f, -0.5f, 0.0f},  {0.0f, 0.0f, 1.0f, 1.0f},  {1.0f, 1.0f}},  // Bottom-right (blue)
    };

    self.vertexBuffer = [self createBufferWithBytes:triangleVertices
                                             length:sizeof(triangleVertices)
                                            options:MTLResourceStorageModeShared];
    self.vertexBuffer.label = @"Triangle Vertices";
    self.vertexCount = 3;
    self.useIndexBuffer = NO;

    NSLog(@"[ExampleRenderer] Loaded triangle geometry");
}

- (void)loadCubeGeometry {
    // Define cube vertices with colors
    MetalVertex cubeVertices[] = {
        // Front face (red)
        {{-0.5f, -0.5f,  0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
        {{ 0.5f, -0.5f,  0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
        {{ 0.5f,  0.5f,  0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
        {{-0.5f,  0.5f,  0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},

        // Back face (green)
        {{ 0.5f, -0.5f, -0.5f}, {0.0f, 1.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
        {{-0.5f, -0.5f, -0.5f}, {0.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
        {{-0.5f,  0.5f, -0.5f}, {0.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
        {{ 0.5f,  0.5f, -0.5f}, {0.0f, 1.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},

        // Top face (blue)
        {{-0.5f,  0.5f,  0.5f}, {0.0f, 0.0f, 1.0f, 1.0f}, {0.0f, 1.0f}},
        {{ 0.5f,  0.5f,  0.5f}, {0.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 1.0f}},
        {{ 0.5f,  0.5f, -0.5f}, {0.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 0.0f}},
        {{-0.5f,  0.5f, -0.5f}, {0.0f, 0.0f, 1.0f, 1.0f}, {0.0f, 0.0f}},

        // Bottom face (yellow)
        {{-0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
        {{ 0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
        {{ 0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
        {{-0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},

        // Right face (magenta)
        {{ 0.5f, -0.5f,  0.5f}, {1.0f, 0.0f, 1.0f, 1.0f}, {0.0f, 1.0f}},
        {{ 0.5f, -0.5f, -0.5f}, {1.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 1.0f}},
        {{ 0.5f,  0.5f, -0.5f}, {1.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 0.0f}},
        {{ 0.5f,  0.5f,  0.5f}, {1.0f, 0.0f, 1.0f, 1.0f}, {0.0f, 0.0f}},

        // Left face (cyan)
        {{-0.5f, -0.5f, -0.5f}, {0.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 1.0f}},
        {{-0.5f, -0.5f,  0.5f}, {0.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 1.0f}},
        {{-0.5f,  0.5f,  0.5f}, {0.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 0.0f}},
        {{-0.5f,  0.5f, -0.5f}, {0.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f}},
    };

    // Index buffer for the cube (two triangles per face)
    uint16_t cubeIndices[] = {
        // Front
        0, 1, 2,  2, 3, 0,
        // Back
        4, 5, 6,  6, 7, 4,
        // Top
        8, 9, 10,  10, 11, 8,
        // Bottom
        12, 13, 14,  14, 15, 12,
        // Right
        16, 17, 18,  18, 19, 16,
        // Left
        20, 21, 22,  22, 23, 20
    };

    self.vertexBuffer = [self createBufferWithBytes:cubeVertices
                                             length:sizeof(cubeVertices)
                                            options:MTLResourceStorageModeShared];
    self.vertexBuffer.label = @"Cube Vertices";

    self.indexBuffer = [self createBufferWithBytes:cubeIndices
                                            length:sizeof(cubeIndices)
                                           options:MTLResourceStorageModeShared];
    self.indexBuffer.label = @"Cube Indices";

    self.indexCount = sizeof(cubeIndices) / sizeof(uint16_t);
    self.useIndexBuffer = YES;

    NSLog(@"[ExampleRenderer] Loaded cube geometry with %lu indices", (unsigned long)self.indexCount);
}

- (void)updateUniforms {
    // Calculate aspect ratio
    float aspect = self.viewportSize.width / self.viewportSize.height;

    // Create model matrix with rotation
    simd_float4x4 rotationY = matrix_rotation_y(self.rotationAngle);
    simd_float4x4 rotationX = matrix_rotation_x(self.rotationAngle * 0.5f);
    simd_float4x4 modelMatrix = matrix_multiply(rotationY, rotationX);

    // Create view matrix (camera looking at origin from z=3)
    simd_float4x4 viewMatrix = matrix_translation(0.0f, 0.0f, -3.0f);

    // Create projection matrix
    simd_float4x4 projectionMatrix = matrix_perspective(M_PI / 4.0f, aspect, 0.1f, 100.0f);

    // Update uniform buffer
    MetalUniforms uniforms = {
        .modelMatrix = modelMatrix,
        .viewMatrix = viewMatrix,
        .projectionMatrix = projectionMatrix
    };

    memcpy(self.uniformBuffer.contents, &uniforms, sizeof(MetalUniforms));
}

#pragma mark - MTKViewDelegate Override

- (void)drawInMTKView:(MTKView *)view {
    // Update animation
    if (self.animationEnabled) {
        self.rotationAngle += 0.01f;
    }

    // Update uniforms
    [self updateUniforms];

    // Get drawable
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        return;
    }

    // Begin frame
    id<MTLCommandBuffer> commandBuffer = [self beginFrame];

    // Get render pass descriptor
    MTLRenderPassDescriptor *renderPassDescriptor = view.currentRenderPassDescriptor;
    if (!renderPassDescriptor) {
        [self endFrame:commandBuffer drawable:drawable];
        return;
    }

    // Set clear color
    renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.1, 0.15, 1.0);

    // Create render encoder
    id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
    encoder.label = @"Example Render Pass";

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

    // Set pipeline state
    if (self.renderPipelineState) {
        [encoder setRenderPipelineState:self.renderPipelineState];
    }

    // Set depth stencil state
    if (self.depthStencilState) {
        [encoder setDepthStencilState:self.depthStencilState];
    }

    // Set cull mode
    [encoder setCullMode:MTLCullModeBack];
    [encoder setFrontFacingWinding:MTLWindingCounterClockwise];

    // Bind vertex buffer
    if (self.vertexBuffer) {
        [encoder setVertexBuffer:self.vertexBuffer offset:0 atIndex:0];
        [encoder setVertexBuffer:self.uniformBuffer offset:0 atIndex:1];

        // Draw
        if (self.useIndexBuffer && self.indexBuffer) {
            [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                indexCount:self.indexCount
                                 indexType:MTLIndexTypeUInt16
                               indexBuffer:self.indexBuffer
                         indexBufferOffset:0];
        } else {
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:self.vertexCount];
        }
    }

    [encoder endEncoding];

    // End frame
    [self endFrame:commandBuffer drawable:drawable];
}

@end
