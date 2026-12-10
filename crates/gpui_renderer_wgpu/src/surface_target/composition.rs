//! BUBBLE: attache une surface wgpu alpha à une seule fenêtre Win32.

use std::{ops::Deref, rc::Rc};

use anyhow::{Context as _, ensure};
use raw_window_handle::RawWindowHandle;
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::DirectComposition::{
            DCompositionCreateDevice2, IDCompositionDevice, IDCompositionTarget,
            IDCompositionVisual,
        },
    },
    core::{IUnknown, Interface as _},
};

pub(crate) struct Composition {
    visual: IDCompositionVisual,
    // Le HWND garde son arbre tant que sa cible et le device restent en vie.
    _target: IDCompositionTarget,
    device: IDCompositionDevice,
}

impl Composition {
    pub(super) fn new(window: RawWindowHandle) -> anyhow::Result<Self> {
        let RawWindowHandle::Win32(window) = window else {
            anyhow::bail!("DirectComposition requires a Win32 window");
        };
        let hwnd = HWND(window.hwnd.get() as *mut _);
        ensure!(
            !hwnd.is_invalid(),
            "DirectComposition requires a valid HWND"
        );
        // SAFETY: le renderer reçoit un HWND vivant, dont il libère la surface avant
        // destruction. wgpu fournit la swapchain, donc le device de composition peut
        // être créé sans second device de rendu.
        unsafe {
            let device: IDCompositionDevice = DCompositionCreateDevice2(None::<&IUnknown>)
                .context("creating the DirectComposition device")?;
            let target = device
                .CreateTargetForHwnd(hwnd, true)
                .context("creating the DirectComposition window target")?;
            let visual = device
                .CreateVisual()
                .context("creating the composition visual")?;
            target
                .SetRoot(&visual)
                .context("attaching the composition visual")?;
            Ok(Self {
                visual,
                _target: target,
                device,
            })
        }
    }

    pub(super) fn target(&self) -> wgpu::SurfaceTargetUnsafe {
        wgpu::SurfaceTargetUnsafe::CompositionVisual(self.visual.as_raw())
    }

    pub(super) fn commit(&self) -> windows::core::Result<()> {
        // wgpu a affecté la swapchain au visuel. Le compositeur prend en compte cette
        // mise à jour à la configuration de la surface, sans travail par image.
        // SAFETY: self possède le device, et ces appels restent sur le fil UI.
        unsafe { self.device.Commit() }
    }
}

// La surface retient le visuel remis à wgpu. Quand le renderer ou la récupération GPU
// lâche cette surface, le compositeur doit aussi rendre sa référence à la swapchain.
pub(crate) struct PresentationSurface {
    surface: wgpu::Surface<'static>,
    composition: Option<Rc<Composition>>,
}

impl PresentationSurface {
    pub(super) fn new(
        surface: wgpu::Surface<'static>,
        composition: Option<Rc<Composition>>,
    ) -> Self {
        Self {
            surface,
            composition,
        }
    }

    pub(crate) fn commit(&self) -> windows::core::Result<()> {
        if let Some(composition) = &self.composition {
            composition.commit()?;
        }
        Ok(())
    }
}

impl Deref for PresentationSurface {
    type Target = wgpu::Surface<'static>;

    fn deref(&self) -> &Self::Target {
        &self.surface
    }
}

impl Drop for PresentationSurface {
    fn drop(&mut self) {
        if let Some(composition) = &self.composition {
            // SetContent remplace l'ancienne swapchain et Commit publie le retrait.
            // Aucun des deux ne redessine une fenêtre native déjà détruite.
            // SAFETY: la surface retient le visuel jusqu'à la fin du détachement.
            let detached = unsafe { composition.visual.SetContent(None::<&IUnknown>) }
                .and_then(|()| composition.commit());
            if let Err(error) = detached {
                log::warn!("releasing the DirectComposition surface: {error}");
            }
        }
    }
}
