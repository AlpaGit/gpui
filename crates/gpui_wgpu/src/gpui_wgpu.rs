mod cosmic_text_system;
// BUBBLE: perte du device provoquée, pour la sonde de perte du device de Bubble seulement.
#[cfg(target_os = "windows")]
mod device_removal;
// FORK: Direct3D 12 adapters read from DXGI, opening one device at a time.
#[cfg(any(target_os = "windows", test))]
mod dx12_selection;
// BUBBLE: portées d'erreur qui rendent une erreur GPU à celui qui a fait le travail.
mod error_scopes;
// BUBBLE: textures du moteur de jeu affichées par l'élément `surface`.
mod external;
// BUBBLE: temps GPU des images (relevé de scène du jeu).
mod gpu_clock;
// BUBBLE: pipelines de rendu créés à la demande et préchauffés hors du fil de l'UI.
mod lazy_pipelines;
// BUBBLE: calques d'opacité de groupe (`Window::with_opacity_layer`).
mod opacity_layer;
// BUBBLE: cache des pipelines gardé sur le disque (Vulkan).
#[cfg(not(target_family = "wasm"))]
mod pipeline_cache;
// BUBBLE: récupération après la perte du device partagé, hors du fil de l'UI. Pas dans le
// navigateur, où un contexte perdu ne se récupère pas (la page se recharge).
#[cfg(not(target_family = "wasm"))]
mod recovery;
// BUBBLE: incidents de la surface d'une fenêtre, à la place de la panique de l'amont.
mod surface_health;
mod surface_target;
mod wgpu_atlas;
mod wgpu_context;
mod wgpu_renderer;

pub use cosmic_text_system::*;
// Intended for GPU device-loss probe tooling (`--gpu-loss-probe`).
#[cfg(target_os = "windows")]
pub use device_removal::remove_device_for_loss_probe;
// BUBBLE: + `pipelines_on_context_thread` pour le repli GL / WebGPU.
pub use external::{
    ExternalGpu, ExternalGpuEvent, ExternalGpuWatch, ExternalTexture, external_gpu,
    pipelines_on_context_thread, watch_external_gpu,
};
pub use gpu_clock::{GpuClock, GpuSpan};
#[cfg(not(target_family = "wasm"))]
pub use recovery::{
    DeviceLoss, LostGpuHold, RecoveryReport, RendererReport, hold_lost_gpu, pump_recovery,
    recovery_report, retire_gpu_objects, set_recovery_waker, take_device_loss,
};
// Intended for GPU device-loss probe tooling (`--gpu-loss-probe`).
#[cfg(not(target_family = "wasm"))]
pub use recovery::{RecoveryProbeStage, set_recovery_probe_for_loss_probe};

/// BUBBLE: dans le navigateur, pas de fil « GpuRecovery » ni de device détruit à retardement :
/// ce qui tenait l'ancien device se lâche tout de suite (un contexte perdu recharge la page).
#[cfg(target_family = "wasm")]
pub fn retire_gpu_objects(objects: impl gpui::MaybeSend + 'static) {
    drop(objects);
}
pub use wgpu;
pub use wgpu_atlas::*;
pub use wgpu_context::*;
#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
pub use wgpu_renderer::WgpuHeadlessRenderer;
// BUBBLE: + réglages de texte de la plateforme.
pub use wgpu_renderer::{
    GpuContext, PlatformTextRendering, WgpuRenderer, WgpuSurfaceConfig, set_platform_text_rendering,
};
