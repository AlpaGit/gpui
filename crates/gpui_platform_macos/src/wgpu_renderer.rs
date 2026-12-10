//! BUBBLE: windows drawn by `gpui_renderer_wgpu` (Metal through wgpu), the renderer Windows uses
//! with the `wgpu` feature: external game textures, image effects, opacity layers and device
//! recovery come with it. The window keeps its view, its `CAMetalLayer` and its frame pacing
//! (`CADisplayLink`, or `CVDisplayLink` before macOS 14), which only wake it: wgpu takes each
//! drawable with `nextDrawable` and presents into that layer. Same interface as
//! `gpui_platform_apple::metal_renderer`, which `window.rs` calls `renderer`.

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, GpuSpecs, Scene, Size, size};
use gpui_renderer_wgpu::{WgpuAtlas, WgpuRenderer, WgpuSurfaceConfig};
use objc2::rc::Retained;
use objc2_quartz_core::{CAAutoresizingMask, CAMetalLayer};
use raw_window_handle as rwh;
use std::{ptr::NonNull, sync::Arc};

/// The wgpu context shared by every window: the first renderer creates the device in it.
pub type Context = gpui_renderer_wgpu::GpuContext;

/// The AppKit display handle, the only one wgpu asks for a Metal surface; the device recovery
/// thread receives a copy. `Copy`: an empty type.
#[derive(Clone, Copy, Debug)]
struct AppKitDisplay;

impl rwh::HasDisplayHandle for AppKitDisplay {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::appkit())
    }
}

pub struct Renderer {
    /// The view's backing layer (`makeBackingLayer`). Kept for the renderer's whole life: wgpu
    /// creates its surfaces on it again after a device loss.
    layer: Retained<CAMetalLayer>,
    wgpu: WgpuRenderer,
    /// The renderer asked for a whole frame (rebuilt atlas): the next frame request forces it,
    /// like `force_render_pending` on Windows.
    force_render_pending: bool,
}

/// `use_display_p3` has no effect: wgpu sets the sRGB space of its configuration on the layer.
pub fn new_renderer(
    context: Context,
    transparent: bool,
    _use_display_p3: bool,
) -> Result<Renderer> {
    // Wakes device recovery on the main thread even when no window draws (all minimized). The
    // same for every window: it replaces the previous one.
    gpui_renderer_wgpu::set_recovery_waker(|| {
        dispatch2::DispatchQueue::main().exec_async(gpui_renderer_wgpu::pump_recovery);
    });

    let layer = CAMetalLayer::new();
    layer.setOpaque(!transparent);
    layer.setNeedsDisplayOnBoundsChange(true);
    layer.setAutoresizingMask(
        CAAutoresizingMask::LayerWidthSizable | CAAutoresizingMask::LayerHeightSizable,
    );
    let config = WgpuSurfaceConfig {
        // The view has no size yet: the first scale update gives the real one.
        size: size(DevicePixels(1), DevicePixels(1)),
        transparent,
        // Synchronized with the display, which already paces the frame requests.
        preferred_present_mode: Some(gpui_renderer_wgpu::wgpu::PresentMode::Fifo),
    };
    let layer_ptr = NonNull::from(&*layer).cast();
    // SAFETY: `layer_ptr` points to the `CAMetalLayer` that `Renderer` keeps retained in `layer`
    // for its whole life, so it outlives the wgpu surfaces created on it.
    let wgpu = unsafe { WgpuRenderer::new_from_layer(context, &AppKitDisplay, layer_ptr, config) }
        .context("creating the wgpu renderer of a macOS window")?;
    Ok(Renderer {
        layer,
        wgpu,
        force_render_pending: false,
    })
}

impl Renderer {
    pub fn layer(&self) -> Option<&CAMetalLayer> {
        Some(&self.layer)
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        Retained::as_ptr(&self.layer).cast_mut()
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        self.wgpu.sprite_atlas()
    }

    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.wgpu.gpu_specs()
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.layer.presentsWithTransaction()
    }

    /// wgpu-hal reads this layer setting for every drawable it presents.
    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.layer
            .setPresentsWithTransaction(presents_with_transaction);
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        self.wgpu.update_drawable_size(size);
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.layer.setOpaque(!transparent);
        self.wgpu.update_transparency(transparent);
    }

    pub fn destroy(&mut self) {
        self.wgpu.destroy();
    }

    /// The renderer follows the device in service before each frame request; `true` when the
    /// frame must be drawn whole (resources rebuilt, or the last draw asked for it).
    pub fn follow_device(&mut self) -> bool {
        let rebuilt = self.wgpu.follow_device();
        rebuilt | std::mem::take(&mut self.force_render_pending)
    }

    /// A frame a surface incident skipped is presented again.
    pub fn present_due(&self) -> bool {
        self.wgpu.present_due()
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        let submitted = self.wgpu.draw(scene);
        if self.wgpu.needs_redraw() {
            self.force_render_pending = true;
        }
        submitted
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<image::RgbaImage> {
        self.wgpu.render_to_image(scene)
    }
}
