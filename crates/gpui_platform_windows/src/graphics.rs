// The renderer that draws windows. `wgpu` takes precedence over `d3d11` when both are enabled.
#[cfg(feature = "wgpu")]
mod wgpu;

#[cfg(feature = "wgpu")]
pub(crate) use self::wgpu::{GraphicsRenderer, GraphicsSession};

#[cfg(all(feature = "d3d11", not(feature = "wgpu")))]
pub(crate) use gpui_renderer_d3d11::{
    D3D11Renderer as GraphicsRenderer, D3D11Session as GraphicsSession,
};

#[cfg(not(any(feature = "d3d11", feature = "wgpu")))]
pub(crate) use unavailable::{GraphicsRenderer, GraphicsSession};

use std::sync::Arc;

use anyhow::Result;
use gpui::{PlatformTextSystem, Scene, WindowBackgroundAppearance};

/// What a window learns from its renderer before it requests a frame.
#[derive(Clone, Copy, Default)]
pub(crate) struct FrameStart {
    /// The renderer rebuilt its resources on a new device: its atlas is empty, so the next
    /// frame must be drawn in full.
    pub(crate) rebuilt: bool,
    /// A frame was skipped by a surface incident and must be presented again.
    pub(crate) present_due: bool,
}

/// What became of a frame handed to the renderer.
#[derive(Clone, Copy)]
pub(crate) struct FrameOutcome {
    /// The compositor received the frame.
    pub(crate) submitted: bool,
    /// The next frame must be drawn in full rather than replayed from the view cache.
    pub(crate) needs_redraw: bool,
}

/// What the Windows platform asks of a renderer beyond drawing a scene. The Direct3D 11
/// renderer needs none of it and keeps the defaults.
pub(crate) trait GraphicsRendererExt {
    /// Finishes creating the renderer once `CreateWindowExW` has returned.
    fn attach(&mut self) -> Result<()> {
        Ok(())
    }

    /// Lets go of the window's surface while its HWND is still valid.
    fn release_surface(&mut self) {}

    /// Called on each frame signal, before the frame is requested.
    fn begin_frame(&mut self) -> FrameStart {
        FrameStart::default()
    }

    /// Draws `scene` and presents it.
    fn draw_frame(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> FrameOutcome;

    /// Whether the window blends its premultiplied content with the desktop.
    fn is_composed(&self) -> bool {
        false
    }
}

/// What the Windows platform asks of a graphics session beyond the Direct3D 11 interface.
pub(crate) trait GraphicsSessionExt {
    /// Whether a transparent popup gets its own DirectComposition visual, and the window
    /// styles that go with it.
    fn composes_transparent_popups(&self) -> bool {
        false
    }
}

#[cfg(all(feature = "d3d11", not(feature = "wgpu")))]
impl GraphicsRendererExt for GraphicsRenderer {
    fn draw_frame(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> FrameOutcome {
        let submitted = match self.draw(scene, background_appearance) {
            Ok(()) => true,
            Err(error) => {
                log::error!("{error:#}");
                false
            }
        };
        FrameOutcome {
            submitted,
            needs_redraw: false,
        }
    }
}

#[cfg(all(feature = "d3d11", not(feature = "wgpu")))]
impl GraphicsSessionExt for GraphicsSession {}

/// The text system of a windowed platform.
pub(crate) fn text_system() -> Result<Arc<dyn PlatformTextSystem>> {
    #[cfg(feature = "wgpu")]
    {
        self::wgpu::text_system()
    }
    #[cfg(not(feature = "wgpu"))]
    {
        use anyhow::Context as _;
        Ok(Arc::new(
            crate::DirectWriteTextSystem::new().context("Error creating DirectWriteTextSystem")?,
        ))
    }
}

#[cfg(not(any(feature = "d3d11", feature = "wgpu")))]
mod unavailable {
    use std::sync::Arc;

    use anyhow::Result;
    use gpui::{DevicePixels, GpuSpecs, PlatformAtlas, Scene, Size, WindowBackgroundAppearance};
    use windows::Win32::Foundation::HWND;

    #[derive(Clone)]
    pub(crate) enum GraphicsSession {}

    impl GraphicsSession {
        pub(crate) fn new(_disable_direct_composition: bool) -> Result<Self> {
            anyhow::bail!(crate::graphics::WINDOWING_REQUIRES_D3D11)
        }

        pub(crate) fn device_monitor(
            &self,
            _on_recovered: impl Fn(&Self) + Send + 'static,
        ) -> fn() -> Result<()> {
            match *self {}
        }

        pub(crate) fn uses_direct_composition(&self) -> bool {
            match *self {}
        }

        pub(crate) fn create_renderer(
            &self,
            _hwnd: HWND,
            _font_params: &crate::direct_write::FontRenderingParams,
        ) -> Result<GraphicsRenderer> {
            match *self {}
        }
    }

    impl super::GraphicsSessionExt for GraphicsSession {}

    pub(crate) enum GraphicsRenderer {}

    impl GraphicsRenderer {
        pub(crate) fn resize(&mut self, _size: Size<DevicePixels>) {
            match *self {}
        }

        pub(crate) fn mark_drawable(&mut self) {
            match *self {}
        }

        #[cfg(feature = "test-support")]
        pub(crate) fn render_to_image(
            &mut self,
            _scene: &Scene,
            _background_appearance: WindowBackgroundAppearance,
        ) -> Result<image::RgbaImage> {
            match *self {}
        }

        pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
            match *self {}
        }

        pub(crate) fn gpu_specs(&self) -> Result<GpuSpecs> {
            match *self {}
        }
    }

    impl super::GraphicsRendererExt for GraphicsRenderer {
        fn draw_frame(
            &mut self,
            _scene: &Scene,
            _background_appearance: WindowBackgroundAppearance,
        ) -> super::FrameOutcome {
            match *self {}
        }
    }
}
pub(crate) const WINDOWING_REQUIRES_D3D11: &str =
    "Windows windowing requires the `d3d11` or the `wgpu` feature";
