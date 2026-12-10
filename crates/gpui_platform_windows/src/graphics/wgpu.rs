//! Windows drawn by `gpui_renderer_wgpu`: Direct3D 12, then Vulkan, then OpenGL, then WARP
//! (`WgpuContext`), behind the same interface as the Direct3D 11 renderer.
//!
//! The wgpu device is shared by every window and created with the first one, from its surface.
//! A lost device is recovered off the UI thread by `gpui_renderer_wgpu`'s recovery, which wakes
//! the platform window (`WM_GPUI_GPU_RECOVERY`); the vsync thread doesn't watch the device.

use std::{num::NonZeroIsize, rc::Rc, sync::Arc};

use anyhow::{Context as _, Result};
use gpui::{
    DevicePixels, GpuSpecs, PlatformAtlas, PlatformTextSystem, Scene, Size,
    WindowBackgroundAppearance, size,
};
use gpui_renderer_wgpu::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
use raw_window_handle as rwh;
use windows::Win32::{
    Foundation::{HWND, RECT},
    UI::WindowsAndMessaging::{
        GWL_EXSTYLE, GetClientRect, GetWindowLongPtrW, WS_EX_NOREDIRECTIONBITMAP,
    },
};

use super::{FrameOutcome, FrameStart, GraphicsRendererExt, GraphicsSessionExt};
use crate::direct_write::FontRenderingParams;

/// The windows' shared wgpu context. `Clone` shares it: an `Rc` to the context of the UI
/// thread, empty until the first window creates its device.
#[derive(Clone)]
pub(crate) struct GraphicsSession {
    context: GpuContext,
}

impl GraphicsSession {
    pub(crate) fn new(_disable_direct_composition: bool) -> Result<Self> {
        Ok(Self {
            context: GpuContext::default(),
        })
    }

    /// The vsync thread's device check. wgpu notices a lost device while drawing, and its
    /// recovery wakes the UI thread itself, so there is nothing to check here.
    pub(crate) fn device_monitor(
        &self,
        _on_recovered: impl Fn(&Self) + Send + 'static,
    ) -> fn() -> Result<()> {
        || Ok(())
    }

    /// Windows keep their redirection bitmap: their swapchain is bound to the HWND. Only a
    /// transparent popup is composed (`composes_transparent_popups`).
    pub(crate) fn uses_direct_composition(&self) -> bool {
        false
    }

    pub(crate) fn create_renderer(
        &self,
        hwnd: HWND,
        font_params: &FontRenderingParams,
    ) -> Result<GraphicsRenderer> {
        Ok(GraphicsRenderer {
            hwnd,
            context: Rc::clone(&self.context),
            is_bgr: font_params.is_bgr(),
            renderer: None,
            composed: false,
        })
    }
}

impl GraphicsSessionExt for GraphicsSession {
    fn composes_transparent_popups(&self) -> bool {
        true
    }
}

/// A window's wgpu renderer, created by [`GraphicsRendererExt::attach`] once `CreateWindowExW`
/// has returned. Until then, the messages of the creation pass without it.
pub(crate) struct GraphicsRenderer {
    hwnd: HWND,
    context: GpuContext,
    is_bgr: bool,
    renderer: Option<WgpuRenderer>,
    composed: bool,
}

impl GraphicsRenderer {
    /// Notes the new size; the surface is reconfigured by the next draw, so this message
    /// doesn't wait on the GPU.
    pub(crate) fn resize(&mut self, size: Size<DevicePixels>) {
        if let Some(renderer) = &mut self.renderer {
            renderer.update_drawable_size(size);
        }
    }

    /// wgpu doesn't stop drawing after a lost device: its recovery hands each renderer the
    /// next device (`begin_frame`).
    pub(crate) fn mark_drawable(&mut self) {}

    pub(crate) fn render_to_image(
        &mut self,
        scene: &Scene,
        _background_appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        self.renderer
            .as_mut()
            .context("window renderer not created")?
            .render_to_image(scene)
    }

    pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        match &self.renderer {
            Some(renderer) => Arc::clone(renderer.sprite_atlas()) as Arc<dyn PlatformAtlas>,
            // GPUI asks for the atlas once the window is open, which attaches the renderer.
            None => Arc::new(gpui::HeadlessAtlas::default()),
        }
    }

    pub(crate) fn gpu_specs(&self) -> Result<GpuSpecs> {
        self.renderer
            .as_ref()
            .and_then(WgpuRenderer::gpu_specs)
            .context("window renderer not created")
    }
}

impl GraphicsRendererExt for GraphicsRenderer {
    /// Creates the surface at the client area's size, at least 1 × 1: its first configuration
    /// matches the HWND's real extent, which Vulkan requires
    /// (`VUID-VkSwapchainCreateInfoKHR-imageExtent-01274`).
    fn attach(&mut self) -> Result<()> {
        let window = RawWindow::new(self.hwnd)?;
        let mut client = RECT::default();
        // SAFETY: `self.hwnd` is the window `CreateWindowExW` just returned, alive on this
        // thread; `client` is a local the call fills.
        let initial_size = match unsafe { GetClientRect(self.hwnd, &mut client) } {
            Ok(()) => initial_surface_size(client),
            // The first `WM_SIZE` of the placement gives the size.
            Err(error) => {
                log::warn!("GetClientRect before renderer creation: {error}");
                size(DevicePixels(1), DevicePixels(1))
            }
        };
        // SAFETY: as above.
        let exstyle = unsafe { GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE) };
        self.composed = exstyle & WS_EX_NOREDIRECTIONBITMAP.0 as isize != 0;
        let config = WgpuSurfaceConfig {
            size: initial_size,
            transparent: self.composed,
            // A composed surface goes through DWM's vblank. The vsync thread already paces the
            // other windows, so Mailbox avoids waiting twice.
            preferred_present_mode: Some(if self.composed {
                gpui_renderer_wgpu::wgpu::PresentMode::Fifo
            } else {
                gpui_renderer_wgpu::wgpu::PresentMode::Mailbox
            }),
        };
        let mut renderer = if self.composed {
            WgpuRenderer::new_composition(Rc::clone(&self.context), &window, config)
        } else {
            WgpuRenderer::new(Rc::clone(&self.context), &window, config, None)
        }
        .context("Creating wgpu renderer")?;
        renderer.set_subpixel_layout(self.is_bgr);
        self.renderer = Some(renderer);
        Ok(())
    }

    fn release_surface(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.destroy();
        }
    }

    fn begin_frame(&mut self) -> FrameStart {
        let Some(renderer) = &mut self.renderer else {
            return FrameStart::default();
        };
        FrameStart {
            rebuilt: renderer.follow_device(),
            present_due: renderer.present_due(),
        }
    }

    fn draw_frame(
        &mut self,
        scene: &Scene,
        _background_appearance: WindowBackgroundAppearance,
    ) -> FrameOutcome {
        let Some(renderer) = &mut self.renderer else {
            return FrameOutcome {
                submitted: false,
                needs_redraw: false,
            };
        };
        // A lost device isn't recovered here, window by window on this thread: the recovery
        // empties every window and looks for a device on its own thread. Until this window's
        // resources are on the device in service, `draw` presents nothing.
        let submitted = renderer.draw(scene);
        FrameOutcome {
            submitted,
            needs_redraw: renderer.needs_redraw(),
        }
    }

    fn is_composed(&self) -> bool {
        self.composed
    }
}

/// The text system of a window drawn by wgpu: cosmic-text, as on Linux and the web, so a
/// window has the same glyphs and metrics everywhere. System fonts are the fallback (emoji,
/// symbols missing from the app's fonts). The system's text settings tune the glyph shaders.
pub(crate) fn text_system() -> Result<Arc<dyn PlatformTextSystem>> {
    gpui_renderer_wgpu::set_platform_text_rendering(
        crate::direct_write::system_font_rendering_params().to_wgpu(),
    );
    Ok(Arc::new(gpui_renderer_wgpu::CosmicTextSystem::new(
        "Segoe UI",
    )))
}

/// The Win32 handle wgpu keeps to create its surface again. `Clone` and `Debug`: required by
/// `WgpuRenderer::new`; `Copy`: two integers. A Vulkan surface (`vkCreateWin32SurfaceKHR`)
/// needs the instance of the module that created the window; Direct3D 12 and OpenGL ignore it.
#[derive(Clone, Copy, Debug)]
struct RawWindow {
    hwnd: NonZeroIsize,
    hinstance: Option<NonZeroIsize>,
}

impl RawWindow {
    fn new(hwnd: HWND) -> Result<Self> {
        let hwnd = NonZeroIsize::new(hwnd.0 as isize).context("null HWND")?;
        let hinstance = NonZeroIsize::new(crate::get_module_handle().0 as isize);
        Ok(Self { hwnd, hinstance })
    }
}

impl rwh::HasWindowHandle for RawWindow {
    fn window_handle(&self) -> std::result::Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let mut handle = rwh::Win32WindowHandle::new(self.hwnd);
        handle.hinstance = self.hinstance;
        // SAFETY: the renderer's surface is released on `WM_DESTROY`, while the HWND is still
        // valid, and again before `DestroyWindow` when the window is dropped.
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl rwh::HasDisplayHandle for RawWindow {
    fn display_handle(&self) -> std::result::Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::windows())
    }
}

/// The surface's first size, from the HWND's client area, at least 1 × 1.
fn initial_surface_size(client: RECT) -> Size<DevicePixels> {
    let width = client.right.saturating_sub(client.left).max(1);
    let height = client.bottom.saturating_sub(client.top).max(1);
    size(DevicePixels(width), DevicePixels(height))
}

#[cfg(test)]
mod tests {
    use super::initial_surface_size;
    use gpui::{DevicePixels, size};
    use windows::Win32::Foundation::RECT;

    #[test]
    fn initial_surface_size_uses_client_rect_and_clamps_empty_to_one() {
        let rect = |left, top, right, bottom| RECT {
            left,
            top,
            right,
            bottom,
        };
        assert_eq!(
            initial_surface_size(rect(0, 0, 1040, 832)),
            size(DevicePixels(1040), DevicePixels(832))
        );
        assert_eq!(
            initial_surface_size(rect(0, 0, 0, 0)),
            size(DevicePixels(1), DevicePixels(1))
        );
        assert_eq!(
            initial_surface_size(rect(20, 30, 10, 5)),
            size(DevicePixels(1), DevicePixels(1))
        );
    }
}
