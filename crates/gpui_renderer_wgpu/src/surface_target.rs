#[cfg(not(target_family = "wasm"))]
use raw_window_handle::RawWindowHandle;
#[cfg(windows)]
use std::rc::Rc;

#[cfg(windows)]
mod composition;

#[cfg(windows)]
pub(crate) use composition::PresentationSurface;
#[cfg(not(windows))]
pub(crate) type PresentationSurface = wgpu::Surface<'static>;

#[cfg(not(target_family = "wasm"))]
pub(super) enum SurfaceTarget {
    Window(RawWindowHandle),
    /// BUBBLE: le `CAMetalLayer` d'une vue AppKit (`gpui_macos`), que la fenêtre garde en vie
    /// tant que le renderer existe : la vue continue de l'héberger comme sous Metal.
    #[cfg(target_os = "macos")]
    CoreAnimationLayer(std::ptr::NonNull<std::ffi::c_void>),
    #[cfg(windows)]
    Composition(Rc<composition::Composition>),
}

#[cfg(not(target_family = "wasm"))]
impl SurfaceTarget {
    #[cfg(windows)]
    pub(super) fn composition(window: RawWindowHandle) -> anyhow::Result<Self> {
        Ok(Self::Composition(Rc::new(composition::Composition::new(
            window,
        )?)))
    }

    pub(super) fn create(&self, instance: &wgpu::Instance) -> anyhow::Result<PresentationSurface> {
        let target = match self {
            Self::Window(raw_window_handle) => wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle: *raw_window_handle,
            },
            #[cfg(windows)]
            Self::Composition(composition) => composition.target(),
            #[cfg(target_os = "macos")]
            Self::CoreAnimationLayer(layer) => {
                wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer.as_ptr())
            }
        };
        // SAFETY: The native window remains valid until the renderer releases its surface. A
        // composition visual is also retained by the renderer, including during recovery. A
        // macOS layer is retained by its window for as long as the renderer exists.
        let surface = unsafe { instance.create_surface_unsafe(target) }?;
        #[cfg(windows)]
        let surface = PresentationSurface::new(
            surface,
            match self {
                Self::Window(_) => None,
                Self::Composition(composition) => Some(Rc::clone(composition)),
            },
        );
        Ok(surface)
    }
}
