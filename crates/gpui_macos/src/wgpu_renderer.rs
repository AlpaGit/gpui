//! BUBBLE: rendu des fenêtres macOS par `gpui_wgpu` (Metal derrière wgpu), le même moteur que
//! Windows : textures du jeu (`external.rs`), effets d'image, opacité de groupe et perte du
//! device viennent avec lui. La fenêtre garde sa vue, son `CAMetalLayer` et sa cadence
//! (`CVDisplayLink`) ; wgpu présente dans ce layer et prend son image par `nextDrawable`.
//! Même interface que `gpui_apple::metal_renderer`, que `window.rs` appelle sous le nom
//! `renderer`. Préparation et écarts restants : `client_rust/docs/FORK-MACOS-WGPU.md`.

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, GpuSpecs, Scene, Size, size};
use gpui_wgpu::{WgpuAtlas, WgpuRenderer, WgpuSurfaceConfig};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_quartz_core::{CAAutoresizingMask, CAMetalDrawable, CAMetalLayer};
use raw_window_handle as rwh;
use std::{ptr::NonNull, sync::Arc};

/// Le contexte wgpu partagé par toutes les fenêtres : le premier renderer y crée le device.
pub type Context = gpui_wgpu::GpuContext;

/// Poignée d'affichage AppKit, la seule que wgpu demande pour une surface Metal ; le fil de
/// récupération du device en reçoit une copie. `Copy` : un type vide.
#[derive(Clone, Copy, Debug)]
struct AppKitDisplay;

impl rwh::HasDisplayHandle for AppKitDisplay {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::appkit())
    }
}

pub struct Renderer {
    /// Le layer de la vue (`makeBackingLayer`). Gardé ici pour toute la vie du renderer, que
    /// wgpu peut recréer sur ce même layer après une perte du device.
    layer: Retained<CAMetalLayer>,
    wgpu: WgpuRenderer,
    /// Le renderer a demandé une frame complète (atlas refait) : la prochaine demande de frame
    /// la force, comme `force_render_pending` sous Windows.
    force_render_pending: bool,
}

/// `use_display_p3` est sans effet : wgpu pose l'espace sRGB de sa configuration sur le layer.
pub fn new_renderer(
    context: Context,
    transparent: bool,
    _use_display_p3: bool,
) -> Result<Renderer> {
    // Réveil de l'autorité de récupération sur le fil principal, même quand aucune fenêtre ne
    // dessine (toutes minimisées). Le même à chaque fenêtre : il remplace le précédent.
    gpui_wgpu::set_recovery_waker(|| {
        dispatch2::DispatchQueue::main().exec_async(gpui_wgpu::pump_recovery);
    });

    let layer = CAMetalLayer::new();
    layer.setOpaque(!transparent);
    layer.setNeedsDisplayOnBoundsChange(true);
    layer.setAutoresizingMask(
        CAAutoresizingMask::LayerWidthSizable | CAAutoresizingMask::LayerHeightSizable,
    );
    let config = WgpuSurfaceConfig {
        // La vue n'a pas encore de taille : la première mise à l'échelle donne la vraie
        // (`update_window_scale_factor`).
        size: size(DevicePixels(1), DevicePixels(1)),
        transparent,
        // Synchronisé à l'écran : le `CVDisplayLink` cadence déjà les demandes de frame.
        preferred_present_mode: Some(gpui_wgpu::wgpu::PresentMode::Fifo),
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

    /// Les fenêtres ne prennent jamais de `CAMetalDisplayLink` (`window.rs`) : wgpu prend son
    /// image par `nextDrawable`. Une image reçue quand même retourne au layer.
    pub fn set_frame_drawable(
        &mut self,
        drawable: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) -> Option<Retained<ProtocolObject<dyn CAMetalDrawable>>> {
        drawable
    }

    pub fn set_display_link_attached(&mut self, _attached: bool) {}

    /// wgpu-hal lit ce réglage du layer à chaque image (`present_with_transaction`).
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

    /// Le renderer suit le device en service avant chaque demande de frame ; `true` quand la
    /// frame doit être redessinée en entière (ressources refaites, ou demande du dernier dessin).
    pub fn follow_device(&mut self) -> bool {
        let rebuilt = self.wgpu.follow_device();
        rebuilt | std::mem::take(&mut self.force_render_pending)
    }

    /// Une image sautée par un incident de la surface est à présenter de nouveau.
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
