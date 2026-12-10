#[cfg(not(target_family = "wasm"))]
use crate::{WgpuRenderer, WgpuSurfaceConfig};
#[cfg(not(target_family = "wasm"))]
use anyhow::Context as _;
#[cfg(not(target_family = "wasm"))]
use gpui_util::ResultExt;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use wgpu::TextureFormat;

#[derive(Clone)]
pub struct WgpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    backend: WgpuBackend,
    dual_source_blending: bool,
    /// BUBBLE: les données d'instance passent par une texture (`texture_transport`).
    texture_transport: bool,
    color_texture_format: wgpu::TextureFormat,
    errors: Arc<DeviceErrorState>,
    /// BUBBLE: numéro de ce device dans le processus ([`WgpuContext::generation`]).
    generation: u64,
    /// BUBBLE: cache des pipelines du device gardé sur le disque, là où l'API en a un (Vulkan).
    pipeline_cache: DiskPipelineCacheHandle,
}

/// BUBBLE: cache des pipelines d'un device gardé sur le disque (`pipeline_cache`). `Arc` :
/// partagé par les clones du contexte, les pipelines des fenêtres et les fils de préchauffage,
/// dont le dernier l'enregistre.
#[cfg(not(target_family = "wasm"))]
pub(crate) type DiskPipelineCacheHandle = Option<Arc<crate::pipeline_cache::DiskPipelineCache>>;
/// BUBBLE: dans le navigateur, aucun.
#[cfg(target_family = "wasm")]
pub(crate) type DiskPipelineCacheHandle = Option<std::convert::Infallible>;

/// BUBBLE: chaque device créé dans le processus reçoit un numéro, sa génération. Tout ce qui
/// dépend d'un device la porte (ressources d'une fenêtre, textures du jeu, rappels de wgpu,
/// résultats d'un travail de fond) : ce qui vient d'une autre génération que celle en service
/// est ignoré (`recovery`). Jamais zéro, qui veut dire « sans device ».
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// BUBBLE: taille des blocs de la mémoire du GPU, en octets (`request_device`). Ramené de 8 à
/// 4 Mio : réduit la place libre par bloc et permet à chaque page couleur 1024 × 1024 (4 Mio ;
/// monochrome : 1 Mio) d'occuper un bloc entier, rendu à sa libération hors dernier bloc vide.
const MEMORY_BLOCK: u64 = 4 << 20;

/// BUBBLE: entrées du tas de descripteurs visibles des shaders en Direct3D 12 (`request_device`),
/// 3 Mio au lieu des 30,5 du défaut de wgpu.
const MAX_NON_SAMPLER_BINDINGS: u32 = 100_000;

/// Errors reported by wgpu's device-wide callbacks.
///
/// A device has exactly one lost callback and one uncaptured-error callback, so this
/// state is installed once per device and shared by every renderer using it. Renderers
/// keep their own handle so they can keep observing a loss after the context that
/// produced it has been dropped for recovery.
///
/// BUBBLE: an error that reaches the uncaptured-error callback was raised outside every error
/// scope, so nobody knows whose it is: the game's (shared device) or a window's work done
/// outside its frame. It is logged here, at most one line per [`UnattributedLog::INTERVAL`],
/// and no longer counted as a failed frame by every window (upstream panicked the process
/// after ten of them). A window counts only the errors of its own frames (`ErrorScopes`).
#[derive(Default)]
pub struct DeviceErrorState {
    lost: AtomicBool,
    last_error: Mutex<(u64, Option<String>)>,
    unattributed: Mutex<UnattributedLog>,
}

/// BUBBLE: cadence du journal des erreurs GPU non attribuées. Un travail fautif répété à
/// chaque image écrirait sinon une ligne par frame.
#[derive(Default)]
struct UnattributedLog {
    /// Erreurs tues depuis la dernière ligne écrite.
    silenced: u64,
    /// Hors du navigateur, où l'horloge existe : instant de la dernière ligne.
    #[cfg(not(target_family = "wasm"))]
    last_line: Option<std::time::Instant>,
    /// Dans le navigateur : nombre total d'erreurs, une ligne à chaque puissance de deux.
    #[cfg(target_family = "wasm")]
    total: u64,
}

impl UnattributedLog {
    #[cfg(not(target_family = "wasm"))]
    const INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

    /// `Some(n)` quand cette erreur s'écrit au journal, avec le nombre d'erreurs tues depuis
    /// la ligne précédente.
    #[cfg(not(target_family = "wasm"))]
    fn admit(&mut self, now: std::time::Instant) -> Option<u64> {
        let due = self
            .last_line
            .is_none_or(|last| now.duration_since(last) >= Self::INTERVAL);
        if !due {
            self.silenced += 1;
            return None;
        }
        self.last_line = Some(now);
        Some(std::mem::take(&mut self.silenced))
    }

    #[cfg(target_family = "wasm")]
    fn admit(&mut self) -> Option<u64> {
        self.total += 1;
        if !self.total.is_power_of_two() {
            self.silenced += 1;
            return None;
        }
        Some(std::mem::take(&mut self.silenced))
    }
}

impl DeviceErrorState {
    /// BUBBLE: + la génération du device. wgpu n'appelle le rappel de perte qu'une fois par
    /// device, sur le fil qui a touché l'erreur : la perte est donc écrite au journal une fois
    /// par génération, ici, puis signalée à l'autorité de récupération, qui vide tous les
    /// consommateurs sur le fil de l'UI et cherche un autre device hors de ce fil.
    fn install(device: &wgpu::Device, generation: u64) -> Arc<Self> {
        let errors = Arc::new(Self::default());
        device.set_device_lost_callback({
            let errors = Arc::clone(&errors);
            move |reason, message| {
                // Le drapeau avant tout le reste : un autre fil qui vient d'échouer sur ce
                // device le lit aussitôt (configuration d'une surface, pose d'un device).
                let lost = reason != wgpu::DeviceLostReason::Destroyed;
                if lost {
                    errors.lost.store(true, Ordering::Relaxed);
                }
                log::error!(
                    "wgpu device lost: generation={generation}, reason={reason:?}, message={message}"
                );
                #[cfg(not(target_family = "wasm"))]
                if lost {
                    crate::recovery::report_lost(generation);
                }
            }
        });
        device.on_uncaptured_error(Arc::new({
            let errors = Arc::clone(&errors);
            move |error| errors.record(error.to_string())
        }));
        errors
    }

    /// Returns true if the GPU device was lost (e.g., due to driver crash, suspend/resume).
    pub fn device_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    fn record(&self, error: String) {
        // BUBBLE: journal cadencé, à la place du compte des frames ratées de chaque fenêtre.
        #[cfg(not(target_family = "wasm"))]
        let admitted = self.unattributed.lock().admit(std::time::Instant::now());
        #[cfg(target_family = "wasm")]
        let admitted = self.unattributed.lock().admit();
        if let Some(silenced) = admitted {
            log::error!(
                "GPU error outside any error scope ({silenced} more since the last report): {error}"
            );
        }
        let mut last_error = self.last_error.lock();
        last_error.0 = last_error.0.wrapping_add(1);
        last_error.1 = Some(error);
    }

    /// Returns the latest error once per observer, without consuming shared state.
    /// Start each observer at zero, including after switching devices, so errors
    /// raised during construction are observed. Multiple errors between observations
    /// coalesce into the latest error; this is not an error queue.
    pub fn observe_error(&self, generation: &mut u64) -> Option<String> {
        let last_error = self.last_error.lock();
        if *generation == last_error.0 {
            return None;
        }
        *generation = last_error.0;
        last_error.1.clone()
    }

    /// The generation an observer should start from to see only errors raised after
    /// this call, for a renderer joining a device other renderers already used.
    pub fn current_generation(&self) -> u64 {
        self.last_error.lock().0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WgpuBackend {
    BrowserWebGpu,
    Gl,
    Native(wgpu::Backend),
}

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WebBackendPreference {
    #[default]
    Auto,
    WebGpu,
    WebGl,
}

#[cfg(target_family = "wasm")]
pub struct PreparedWebGraphics {
    pub context: WgpuContext,
    pub surface: wgpu::Surface<'static>,
}

/// wgpu-core refuses to create a surface when neither the instance nor the surface
/// target carries a display handle, and `SurfaceTarget::Canvas` always passes `None`.
/// The WebGL2 backend never reads the handle (WebGPU bypasses wgpu-core entirely), so
/// a unit web display handle on the instance satisfies the check.
#[cfg(target_family = "wasm")]
#[derive(Debug)]
struct WebDisplaySource;

#[cfg(target_family = "wasm")]
impl raw_window_handle::HasDisplayHandle for WebDisplaySource {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Ok(raw_window_handle::DisplayHandle::web())
    }
}

#[derive(Clone, Copy)]
pub struct CompositorGpuHint {
    pub vendor_id: u32,
    pub device_id: u32,
}

static DX12_SHADER_COMPILER: std::sync::OnceLock<wgpu::Dx12Compiler> = std::sync::OnceLock::new();

/// BUBBLE: compilateur de shaders Direct3D 12 de l'instance, à appeler avant la première
/// fenêtre ; seul le premier appel compte. Bubble y met DXC, livré à côté de l'exécutable,
/// roughly twice as fast as FXC on its shaders.
pub fn set_dx12_shader_compiler(compiler: wgpu::Dx12Compiler) {
    DX12_SHADER_COMPILER.get_or_init(|| compiler);
}

/// BUBBLE: DXC a caché la carte graphique (limitée au shader model 5.1, que wgpu ne propose
/// pas avec DXC) et le processus est repassé à FXC : les instances suivantes, dont celles de
/// la récupération après une perte du device, le gardent.
#[cfg(not(target_family = "wasm"))]
static DX12_FXC_FALLBACK: AtomicBool = AtomicBool::new(false);

/// BUBBLE: quels adaptateurs une passe de sélection accepte d'essayer.
///
/// En `PreferredHardware`, une passe sur un PC hybride (GPU dédié + iGPU) ne tente que la carte
/// ciblée par `GPUI_DEVICE_ID` ou les cartes dédiées : si la carte dédiée échoue en Direct3D 12
/// in DX12 or Vulkan, the iGPU is deferred to a `SecondaryHardware` pass
/// ultérieure afin de tester d'abord la carte dédiée sur les autres API matérielles. Sur un PC
/// sans carte dédiée (ou si `GPUI_DEVICE_ID` vise l'iGPU), l'iGPU est lui-même préféré et ouvert
/// dès la première passe, sans charger Vulkan ni OpenGL.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AdapterScope {
    #[cfg(any(target_os = "windows", test))]
    PreferredHardware,
    #[cfg(any(target_os = "windows", test))]
    SecondaryHardware,
    AnyHardware,
    AnyIncludingSoftware,
}

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidateAction {
    Try,
    SkipSoftware,
    #[cfg(any(target_os = "windows", test))]
    DeferSecondary,
    #[cfg(any(target_os = "windows", test))]
    SkipAlreadyTried,
}

#[cfg(not(target_family = "wasm"))]
impl AdapterScope {
    #[cfg(any(target_os = "windows", test))]
    pub(crate) const fn software(self) -> bool {
        matches!(self, Self::AnyIncludingSoftware)
    }

    const fn decision(self, software: bool, preferred: bool) -> CandidateAction {
        match self {
            #[cfg(any(target_os = "windows", test))]
            Self::PreferredHardware => {
                if software {
                    CandidateAction::SkipSoftware
                } else if preferred {
                    CandidateAction::Try
                } else {
                    CandidateAction::DeferSecondary
                }
            }
            #[cfg(any(target_os = "windows", test))]
            Self::SecondaryHardware => {
                if software {
                    CandidateAction::SkipSoftware
                } else if preferred {
                    CandidateAction::SkipAlreadyTried
                } else {
                    CandidateAction::Try
                }
            }
            Self::AnyHardware => {
                let _ = preferred;
                if software {
                    CandidateAction::SkipSoftware
                } else {
                    CandidateAction::Try
                }
            }
            Self::AnyIncludingSoftware => {
                let _ = (software, preferred);
                CandidateAction::Try
            }
        }
    }
}

/// BUBBLE: échec d'une passe de sélection, indiquant si des adaptateurs matériels secondaires
/// (iGPU sur un poste hybride) ont été reportés et si un GPU dédié a été observé dans cette passe
/// afin de préserver la règle de préférence entre les passes.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct PassFailure {
    pub(crate) error: anyhow::Error,
    #[cfg(any(target_os = "windows", test))]
    pub(crate) deferred_secondary: bool,
    #[cfg(any(target_os = "windows", test))]
    pub(crate) saw_discrete: bool,
}

#[cfg(not(target_family = "wasm"))]
impl PassFailure {
    fn plain(error: anyhow::Error) -> Self {
        Self {
            error,
            #[cfg(any(target_os = "windows", test))]
            deferred_secondary: false,
            #[cfg(any(target_os = "windows", test))]
            saw_discrete: false,
        }
    }
}

/// BUBBLE: une passe de la sélection du premier device sous Windows : une API et son filtre
/// d'adaptateurs. `Copy` : deux étiquettes.
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct NativePass {
    pub(crate) api: wgpu::Backend,
    pub(crate) scope: AdapterScope,
}

#[cfg(any(target_os = "windows", test))]
const DX12_PREFERRED: NativePass = NativePass {
    api: wgpu::Backend::Dx12,
    scope: AdapterScope::PreferredHardware,
};
#[cfg(any(target_os = "windows", test))]
const DX12_SECONDARY: NativePass = NativePass {
    api: wgpu::Backend::Dx12,
    scope: AdapterScope::SecondaryHardware,
};
#[cfg(any(target_os = "windows", test))]
const DX12_HARDWARE: NativePass = NativePass {
    api: wgpu::Backend::Dx12,
    scope: AdapterScope::AnyHardware,
};
#[cfg(any(target_os = "windows", test))]
const VULKAN_PREFERRED: NativePass = NativePass {
    api: wgpu::Backend::Vulkan,
    scope: AdapterScope::PreferredHardware,
};
#[cfg(any(target_os = "windows", test))]
const VULKAN_SECONDARY: NativePass = NativePass {
    api: wgpu::Backend::Vulkan,
    scope: AdapterScope::SecondaryHardware,
};
#[cfg(any(target_os = "windows", test))]
const GL_HARDWARE: NativePass = NativePass {
    api: wgpu::Backend::Gl,
    scope: AdapterScope::AnyHardware,
};
#[cfg(any(target_os = "windows", test))]
const DX12_SOFTWARE: NativePass = NativePass {
    api: wgpu::Backend::Dx12,
    scope: AdapterScope::AnyIncludingSoftware,
};

/// BUBBLE: le moteur que la garde de démarrage de Bubble impose (`crash::gpu_guard`), avant la
/// première fenêtre ; il prime sur `BUBBLE_GPU_BACKEND`, que la garde a déjà lu.
#[cfg(target_os = "windows")]
static GUARDED_BACKEND: std::sync::OnceLock<BackendForce> = std::sync::OnceLock::new();

/// Forces the Windows native GPU backend pass order (`dx12`, `vulkan`, `gl`/`angle`) before the
/// first window opens; only the first call takes effect. Returns `false` for unknown or `auto`.
#[cfg(target_os = "windows")]
pub fn set_native_backend(name: &str) -> bool {
    match BackendForce::parse(Some(name)) {
        Ok(BackendForce::Auto) | Err(_) => false,
        Ok(force) => GUARDED_BACKEND.set(force).is_ok(),
    }
}

/// GPU backend override parsed from `BUBBLE_GPU_BACKEND` (`dx12`, `vulkan`, `gl` or `angle`);
/// `Auto` when unset, empty, or `auto`.
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BackendForce {
    Auto,
    Dx12,
    Vulkan,
    Gl,
}

#[cfg(any(target_os = "windows", test))]
impl BackendForce {
    /// Environment variable for forcing a backend.
    #[cfg(target_os = "windows")]
    pub(crate) const VARIABLE: &str = "BUBBLE_GPU_BACKEND";

    /// Parses the override value (case-insensitive, trimmed). Returns `Err` for unknown values.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, &str> {
        let Some(value) = value.map(str::trim) else {
            return Ok(Self::Auto);
        };
        if value.is_empty() || value.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if value.eq_ignore_ascii_case("dx12") {
            Ok(Self::Dx12)
        } else if value.eq_ignore_ascii_case("vulkan") {
            Ok(Self::Vulkan)
        } else if value.eq_ignore_ascii_case("gl") || value.eq_ignore_ascii_case("angle") {
            Ok(Self::Gl)
        } else {
            Err(value)
        }
    }

    /// Windows selection passes in order: preferred hardware (discrete or `GPUI_DEVICE_ID`) across
    /// Direct3D 12, Vulkan, and GL/ANGLE, then deferred secondary hardware (iGPU on hybrid systems)
    /// in DX12 and Vulkan, and finally WARP software rendering.
    pub(crate) const fn passes(self) -> &'static [NativePass] {
        match self {
            Self::Auto => &[
                DX12_PREFERRED,
                VULKAN_PREFERRED,
                GL_HARDWARE,
                DX12_SECONDARY,
                VULKAN_SECONDARY,
                DX12_SOFTWARE,
            ],
            Self::Dx12 => &[DX12_HARDWARE, DX12_SOFTWARE],
            Self::Vulkan => &[
                VULKAN_PREFERRED,
                DX12_PREFERRED,
                GL_HARDWARE,
                VULKAN_SECONDARY,
                DX12_SECONDARY,
                DX12_SOFTWARE,
            ],
            Self::Gl => &[
                GL_HARDWARE,
                DX12_PREFERRED,
                VULKAN_PREFERRED,
                DX12_SECONDARY,
                VULKAN_SECONDARY,
                DX12_SOFTWARE,
            ],
        }
    }
}

/// BUBBLE: déroule les passes de sélection Windows (`BackendForce::passes`) en sautant les passes
/// `SecondaryHardware` dont l'API n'a reporté aucun adaptateur secondaire, en propageant la
/// présence constatée d'un GPU dédié entre les passes (`discrete_known`), et en appliquant une
/// seule fois le repli DXC vers FXC sur la première passe Direct3D 12 matérielle. Isolé de wgpu
/// so multi-GPU selection scenarios can be unit-tested deterministically.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn run_native_passes<T>(
    passes: &[NativePass],
    mut uses_dxc: impl FnMut() -> bool,
    mut fall_back_to_fxc: impl FnMut(),
    mut attempt: impl FnMut(NativePass, bool) -> Result<T, PassFailure>,
) -> anyhow::Result<T> {
    let mut last = None;
    let mut deferred_apis = wgpu::Backends::empty();
    let mut discrete_known = false;
    for &pass in passes {
        if pass.scope == AdapterScope::SecondaryHardware
            && !deferred_apis.contains(wgpu::Backends::from(pass.api))
        {
            continue;
        }
        log::info!("GPU selection pass: {pass:?}");
        let failed = match attempt(pass, discrete_known) {
            Ok(found) => return Ok(found),
            // Avec DXC, une carte limitée au shader model 5.1 n'est pas proposée ; FXC la
            // fait tourner. Le repli vaut pour les instances suivantes du processus.
            Err(failure)
                if pass.api == wgpu::Backend::Dx12
                    && !pass.scope.software()
                    && pass.scope != AdapterScope::SecondaryHardware
                    && uses_dxc() =>
            {
                discrete_known |= failure.saw_discrete;
                log::warn!(
                    "DXC n'a trouvé aucune carte Direct3D 12 matérielle ({:#}) : nouvel essai avec FXC",
                    failure.error
                );
                fall_back_to_fxc();
                match attempt(pass, discrete_known) {
                    Ok(found) => return Ok(found),
                    Err(retry) => retry,
                }
            }
            Err(failure) => failure,
        };
        if failed.deferred_secondary {
            deferred_apis |= wgpu::Backends::from(pass.api);
        }
        discrete_known |= failed.saw_discrete;
        log::warn!("GPU selection pass {pass:?} failed: {:#}", failed.error);
        last = Some(failed.error);
    }
    Err(last.unwrap_or_else(|| anyhow::anyhow!("no GPU selection pass")))
}

impl WgpuContext {
    /// BUBBLE: compilateur des instances à venir.
    #[cfg(not(target_family = "wasm"))]
    fn dx12_compiler() -> wgpu::Dx12Compiler {
        if DX12_FXC_FALLBACK.load(Ordering::Relaxed) {
            return wgpu::Dx12Compiler::Fxc;
        }
        DX12_SHADER_COMPILER
            .get()
            .cloned()
            .unwrap_or(wgpu::Dx12Compiler::Fxc)
    }

    /// BUBBLE: DXC est le compilateur des instances à venir. Une carte limitée au shader model
    /// 5.1 (pilotes d'avant 2017 à 2018) n'est pas proposée avec DXC, alors que FXC la fait
    /// tourner : la passe Direct3D 12 matérielle se refait alors avec FXC.
    #[cfg(target_os = "windows")]
    pub(crate) fn uses_dxc() -> bool {
        matches!(
            Self::dx12_compiler(),
            wgpu::Dx12Compiler::DynamicDxc { .. } | wgpu::Dx12Compiler::StaticDxc
        )
    }

    /// BUBBLE: passe le processus à FXC pour toutes les instances suivantes.
    #[cfg(target_os = "windows")]
    pub(crate) fn fall_back_to_fxc() {
        DX12_FXC_FALLBACK.store(true, Ordering::Relaxed);
    }

    /// BUBBLE: les passes de la sélection du premier device, d'après `BUBBLE_GPU_BACKEND`, lu
    /// une fois à l'ouverture de la première fenêtre.
    #[cfg(target_os = "windows")]
    pub(crate) fn native_passes() -> &'static [NativePass] {
        if let Some(force) = GUARDED_BACKEND.get() {
            log::info!("garde GPU : {force:?} imposé");
            return force.passes();
        }
        let value = std::env::var(BackendForce::VARIABLE).ok();
        let force = BackendForce::parse(value.as_deref()).unwrap_or_else(|unknown| {
            log::warn!(
                "{}={unknown:?} inconnu (attendu : dx12, vulkan, angle ou auto) : sélection automatique",
                BackendForce::VARIABLE
            );
            BackendForce::Auto
        });
        if force != BackendForce::Auto {
            log::info!("{}: {force:?} imposé", BackendForce::VARIABLE);
        }
        force.passes()
    }

    /// One API per Windows instance, during selection and recovery.
    #[cfg(target_os = "windows")]
    pub(crate) fn instance_for(
        api: wgpu::Backend,
        display: Box<dyn wgpu::wgt::WgpuHasDisplayHandle>,
    ) -> anyhow::Result<wgpu::Instance> {
        #[cfg(windows_angle)]
        if api == wgpu::Backend::Gl {
            // Verify shipped ANGLE DLLs beside the executable so wgpu does not search cwd.
            let mut dll = std::env::current_exe()?;
            for name in ["libEGL.dll", "libGLESv2.dll", "d3dcompiler_47.dll"] {
                dll.set_file_name(name);
                anyhow::ensure!(dll.is_file(), "{name} missing next to executable");
            }
        }
        Ok(Self::instance_with_backends(api.into(), Some(display)))
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn new(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self> {
        Self::new_with_scope(
            instance,
            surface,
            config,
            compositor_gpu,
            AdapterScope::AnyIncludingSoftware,
            false,
        )
        .map_err(|failure| failure.error)
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn new_rejecting_software(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self> {
        Self::new_with_scope(
            instance,
            surface,
            config,
            compositor_gpu,
            AdapterScope::AnyHardware,
            false,
        )
        .map_err(|failure| failure.error)
    }

    /// BUBBLE: le contexte d'une passe de la sélection sous Windows (`native_passes`).
    #[cfg(target_os = "windows")]
    pub(crate) fn new_for_pass(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        pass: NativePass,
        discrete_known: bool,
    ) -> Result<Self, PassFailure> {
        Self::new_with_scope(
            instance,
            surface,
            config,
            compositor_gpu,
            pass.scope,
            discrete_known,
        )
    }

    #[cfg(not(target_family = "wasm"))]
    fn new_with_scope(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        scope: AdapterScope,
        discrete_known: bool,
    ) -> Result<Self, PassFailure> {
        let device_id_filter = Self::device_id_filter();

        // Select an adapter by actually testing surface configuration with the real device.
        // This is the only reliable way to determine compatibility on hybrid GPU systems.
        let (adapter, device, queue, dual_source_blending, color_texture_format) =
            gpui::block_on(Self::select_adapter_and_device(
                &instance,
                device_id_filter,
                surface,
                config,
                compositor_gpu.as_ref(),
                scope,
                discrete_known,
            ))?;

        let context = Self::assemble(
            instance,
            adapter,
            device,
            queue,
            dual_source_blending,
            color_texture_format,
        );
        // BUBBLE: pas d'annonce au jeu ici. Le renderer qui crée ce contexte l'annonce
        // (`publish`) une fois le contexte partagé relâché et le choix entre DXC et FXC fait.
        Ok(context)
    }

    #[cfg(all(
        not(target_family = "wasm"),
        any(test, feature = "bench-support", feature = "test-support")
    ))]
    pub(crate) fn new_headless() -> anyhow::Result<(Self, wgpu::TextureFormat)> {
        // Creating a device takes tens of milliseconds, and benchmarks create a headless
        // renderer for every window they open, so the process shares one device until it
        // is lost. A static rather than a thread-local: the cached device is never dropped,
        // because wgpu's queue reads its own thread-locals on drop and would panic if
        // dropped while a thread's thread-locals are being destroyed.
        static HEADLESS: Mutex<Option<(WgpuContext, wgpu::TextureFormat)>> = Mutex::new(None);
        let mut headless = HEADLESS.lock();
        if let Some((context, format)) = headless.as_ref()
            && !context.device_lost()
        {
            return Ok((context.clone(), *format));
        }
        let created = Self::create_headless()?;
        *headless = Some(created.clone());
        Ok(created)
    }

    #[cfg(all(
        not(target_family = "wasm"),
        any(test, feature = "bench-support", feature = "test-support")
    ))]
    fn create_headless() -> anyhow::Result<(Self, wgpu::TextureFormat)> {
        let instance = Self::instance(None);
        let device_id_filter = Self::device_id_filter();
        let (adapter, device, queue, dual_source_blending, color_texture_format, target_format) =
            gpui::block_on(async {
                let mut adapters = Self::distinct_adapters(&instance).await;
                Self::sort_adapters(&mut adapters, device_id_filter, None);

                // BUBBLE: par index, les adaptateurs écartés partent ensemble (`release_adapters`).
                let mut selected = None;
                for (index, adapter) in adapters.iter().enumerate() {
                    let adapter_info = adapter.get_info();
                    let Some(target_format) = Self::headless_target_format(adapter) else {
                        log::warn!(
                            "Adapter {:?} has no supported headless render target format",
                            adapter_info.name
                        );
                        continue;
                    };

                    match Self::create_device(adapter).await {
                        Ok(created) => {
                            #[cfg(feature = "bench-support")]
                            // BUBBLE: classement commun du rendu logiciel (ANGLE inclus).
                            if is_software_adapter(&adapter_info) {
                                log::error!(
                                    "Headless renderer selected software adapter {:?}; \
                                     benchmark results measure CPU software rendering, not hardware GPU rendering",
                                    adapter_info.name
                                );
                            }
                            selected = Some((index, created, target_format));
                            break;
                        }
                        Err(error) => {
                            log::warn!(
                                "Failed to create a headless device for adapter {:?}: {error:#}",
                                adapter_info.name
                            );
                        }
                    }
                }

                let Some((
                    index,
                    (device, queue, dual_source_blending, color_texture_format),
                    target_format,
                )) = selected
                else {
                    release_adapters(adapters);
                    anyhow::bail!("No usable headless GPU adapter found")
                };
                let adapter = adapters.swap_remove(index);
                release_adapters(adapters);
                Ok((
                    adapter,
                    device,
                    queue,
                    dual_source_blending,
                    color_texture_format,
                    target_format,
                ))
            })?;

        let context = Self::assemble(
            instance,
            adapter,
            device,
            queue,
            dual_source_blending,
            color_texture_format,
        );
        context.publish();
        Ok((context, target_format))
    }

    #[cfg(all(
        not(target_family = "wasm"),
        any(test, feature = "bench-support", feature = "test-support")
    ))]
    /// Both candidates are 8-bit RGBA-ordered or BGRA-ordered formats: headless readback
    /// copies rows as 4 bytes per pixel and only swizzles, so no other formats may be added
    /// here without updating it.
    fn headless_target_format(adapter: &wgpu::Adapter) -> Option<wgpu::TextureFormat> {
        let required_usages =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ]
        .into_iter()
        .find(|format| {
            adapter
                .get_texture_format_features(*format)
                .allowed_usages
                .contains(required_usages)
        })
    }

    /// BUBBLE: `from_native_adapter_and_device` de l'amont, sans sa publication au jeu
    /// (`publish`) : le fil de récupération assemble un contexte, le fil de l'UI le publie.
    #[cfg(not(target_family = "wasm"))]
    fn assemble(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        dual_source_blending: bool,
        color_texture_format: TextureFormat,
    ) -> Self {
        let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
        let errors = DeviceErrorState::install(&device, generation);

        let info = adapter.get_info();
        let texture_transport = Self::texture_transport(&adapter);
        log::info!(
            "Selected GPU adapter: {:?} ({:?}, {:?}, vendor={:#06x}, device={:#06x}, driver={:?} {:?}, \
             texture_transport={texture_transport})",
            info.name,
            info.backend,
            info.device_type,
            info.vendor,
            info.device,
            info.driver,
            info.driver_info,
        );
        let backend = WgpuBackend::Native(info.backend);
        // BUBBLE: lu ici, une fois par device, avant le premier pipeline.
        let pipeline_cache = crate::pipeline_cache::DiskPipelineCache::open(
            &device,
            &info,
            &crate::wgpu_renderer::SHADER_SOURCES,
        )
        .map(Arc::new);
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        Self {
            instance,
            adapter,
            device,
            queue,
            backend,
            dual_source_blending,
            texture_transport,
            color_texture_format,
            errors,
            generation,
            pipeline_cache,
        }
    }

    /// BUBBLE: cache des pipelines du device gardé sur le disque, s'il y en a un.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn pipeline_cache(&self) -> DiskPipelineCacheHandle {
        self.pipeline_cache.as_ref().map(Arc::clone)
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn pipeline_cache(&self) -> DiskPipelineCacheHandle {
        self.pipeline_cache
    }

    /// BUBBLE: donne ce device au jeu, qui dessine ses textures avec (`external_gpu`). Sur le
    /// fil de l'UI, où vit le registre des textures du jeu.
    pub(crate) fn publish(&self) {
        crate::external::set_gpu(self);
    }

    /// BUBBLE: génération de ce device (`NEXT_GENERATION`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// BUBBLE: nouveau device pour la récupération, sur le fil « GpuRecovery ». Une instance
    /// neuve à chaque essai : celle d'avant la perte garde l'ancienne énumération. Pas de test
    /// de surface comme à l'ouverture (`select_adapter_and_device`) : la carte d'origine l'a
    /// passé, et chaque fenêtre reconfigure la sienne à sa reconstruction.
    ///
    /// `Ok(None)` : aucune carte acceptable pour l'instant (`recovery::machine::choose`). Sous
    /// Direct3D 12, la carte d'origine manque à l'énumération tant qu'une référence à l'ancien
    /// device traîne.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn recreate(
        display: Box<dyn wgpu::wgt::WgpuHasDisplayHandle>,
        search: &crate::recovery::Search,
        waited: std::time::Duration,
    ) -> anyhow::Result<Option<Self>> {
        use crate::recovery::{AdapterIdentity, Candidate, Choice, Purpose, choose};

        // BUBBLE: la recherche garde l'API du device perdu, même sur un poste multi-GPU.
        #[cfg(target_os = "windows")]
        let instance = Self::instance_for(search.original.backend, display)?;
        #[cfg(not(target_os = "windows"))]
        let instance = Self::instance(Some(display));
        gpui::block_on(async {
            let mut adapters = Self::distinct_adapters(&instance).await;
            Self::sort_adapters(&mut adapters, Self::device_id_filter(), None);
            // Une entrée par carte du poste, une fois par essai, sur le fil de récupération.
            let candidates: Vec<Candidate> = adapters
                .iter()
                .map(|adapter| {
                    let info = adapter.get_info();
                    Candidate {
                        identity: AdapterIdentity::of(&info),
                        software: is_software_adapter(&info),
                    }
                })
                .collect();
            let index = match choose(
                &search.original,
                &candidates,
                waited,
                search.purpose == Purpose::Recover,
            ) {
                Choice::Original(index) => index,
                Choice::Other(index) => {
                    log::warn!(
                        "GPU {:?} not back after {} s, using {:?} until it returns",
                        search.original.name,
                        waited.as_secs(),
                        candidates[index].identity.name
                    );
                    index
                }
                Choice::Wait => {
                    release_adapters(adapters);
                    return Ok(None);
                }
            };
            let adapter = adapters.swap_remove(index);
            // BUBBLE: les autres cartes sont lâchées hors de ce fil : un pilote bloqué dans leur
            // libération n'arrête pas la récupération.
            release_adapters(adapters);
            let (device, queue, dual_source_blending, color_texture_format) =
                Self::create_device(&adapter).await?;
            Ok(Some(Self::assemble(
                // L'instance du contexte : une poignée de plus sur la même instance.
                instance.clone(),
                adapter,
                device,
                queue,
                dual_source_blending,
                color_texture_format,
            )))
        })
    }

    /// BUBBLE: identité de la carte de ce device, que la récupération exige puis reprend.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn adapter_identity(&self) -> crate::recovery::AdapterIdentity {
        crate::recovery::AdapterIdentity::of(&self.adapter.get_info())
    }

    #[cfg(not(target_family = "wasm"))]
    fn device_id_filter() -> Option<u32> {
        match std::env::var("GPUI_DEVICE_ID") {
            Ok(value) => parse_pci_id(&value)
                .context("Failed to parse device ID from `GPUI_DEVICE_ID` environment variable")
                .log_err(),
            Err(std::env::VarError::NotPresent) => None,
            error => {
                error
                    .context("Failed to read value of `GPUI_DEVICE_ID` environment variable")
                    .log_err();
                None
            }
        }
    }

    pub fn supports_transient_attachments(&self) -> bool {
        #[cfg(target_family = "wasm")]
        if self.backend == WgpuBackend::BrowserWebGpu {
            // wgpu passes usage bits straight to the browser without knowing
            // whether it recognizes this one.
            return js_sys::Reflect::get(&js_sys::global(), &"GPUTextureUsage".into())
                .and_then(|usage| js_sys::Reflect::has(&usage, &"TRANSIENT_ATTACHMENT".into()))
                .unwrap_or(false);
        }
        true
    }

    #[cfg(target_family = "wasm")]
    pub async fn new_web(
        canvas: &web_sys::HtmlCanvasElement,
        preference: WebBackendPreference,
    ) -> anyhow::Result<PreparedWebGraphics> {
        Self::new_web_with_backend(canvas, preference).await
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    async fn new_web_with_backend(
        canvas: &web_sys::HtmlCanvasElement,
        preference: WebBackendPreference,
    ) -> anyhow::Result<PreparedWebGraphics> {
        let backends = match preference {
            WebBackendPreference::Auto => wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
            WebBackendPreference::WebGpu => wgpu::Backends::BROWSER_WEBGPU,
            WebBackendPreference::WebGl => wgpu::Backends::GL,
        };
        let descriptor = wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::default(),
            backend_options: wgpu::BackendOptions::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: Some(Box::new(WebDisplaySource)),
        };
        let instance = if preference == WebBackendPreference::Auto {
            wgpu::util::new_instance_with_webgpu_detection(descriptor).await
        } else {
            wgpu::Instance::new(descriptor)
        };
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|error| {
                anyhow::anyhow!("Failed to create browser graphics surface: {error}")
            })?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| {
                anyhow::anyhow!(
                    "Failed to request a {preference:?} adapter compatible with the canvas: {error}"
                )
            })?;
        let adapter_info = adapter.get_info();
        let backend = match adapter_info.backend {
            wgpu::Backend::BrowserWebGpu => WgpuBackend::BrowserWebGpu,
            wgpu::Backend::Gl => WgpuBackend::Gl,
            backend => {
                anyhow::bail!(
                    "Browser graphics initialization selected unexpected backend {backend:?}"
                )
            }
        };

        let (device, queue, dual_source_blending, color_texture_format) =
            Self::create_device(&adapter).await?;
        // BUBBLE: génération du device, comme hors du navigateur (`assemble`).
        let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
        let errors = DeviceErrorState::install(&device, generation);
        log::info!(
            "Browser graphics initialized: requested={preference:?}, selected={backend:?}, \
             adapter={:?}, limits={:?}, dual_source_blending={dual_source_blending}",
            adapter_info.name,
            device.limits(),
        );

        let texture_transport = Self::texture_transport(&adapter);
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let context = Self {
            instance,
            adapter,
            device,
            queue,
            backend,
            dual_source_blending,
            texture_transport,
            color_texture_format,
            errors,
            generation,
            pipeline_cache: None,
        };
        // BUBBLE: le jeu dessine ses textures avec ce device.
        context.publish();
        Ok(PreparedWebGraphics { context, surface })
    }

    async fn create_device(
        adapter: &wgpu::Adapter,
    ) -> anyhow::Result<(wgpu::Device, wgpu::Queue, bool, TextureFormat)> {
        let dual_source_blending = adapter
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);

        let mut required_features = adapter.features() & wgpu::Features::DUAL_SOURCE_BLENDING;
        if !dual_source_blending {
            log::warn!(
                "Dual-source blending not available on this GPU. \
                Subpixel text antialiasing will be disabled."
            );
        }

        // BUBBLE: textures compressées des assets du jeu (BC7 pour les cartes et les acteurs),
        // envoyées telles quelles au GPU. Toutes les cartes Direct3D 12 l'ont ; sans elle, le
        // jeu les décode en RGBA8 sur le processeur (`bubble-scene/src/blocks.rs`).
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            required_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }

        // BUBBLE: cache des pipelines gardé sur le disque (`pipeline_cache`). Seul Vulkan
        // l'annonce dans cette révision de wgpu ; demandé seulement s'il est annoncé, pour
        // qu'aucune API sans lui (Direct3D 12, OpenGL, WARP) ne refuse le device.
        #[cfg(not(target_family = "wasm"))]
        {
            required_features |= adapter.features() & wgpu::Features::PIPELINE_CACHE;
        }

        // BUBBLE: horodatage dans les encodeurs, pour le temps GPU du relevé de scène
        // (`GpuClock`) ; sans lui, le relevé n'a pas de temps GPU.
        if adapter.features().contains(crate::gpu_clock::FEATURES) {
            required_features |= crate::gpu_clock::FEATURES;
        }

        // BUBBLE: Map3 vérifie la couleur et le stencil avant de préparer le MSAA.
        // Sans cette capacité optionnelle, les niveaux du contrat WebGPU restent utilisables.
        required_features |= crate::external::adapter_texture_formats(
            adapter.get_info().backend,
            adapter.features(),
        );

        let color_atlas_texture_format = Self::select_color_texture_format(adapter)?;
        // BUBBLE: les limites du transport des instances (`texture_transport`) : celles de
        // WebGL2 quand il passe par une texture, pour qu'un OpenGL natif sans tampon de stockage
        // ouvre son device au lieu d'être écarté.
        let adapter_limits = adapter.limits();
        let required_limits = if Self::texture_transport(adapter) {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::downlevel_defaults()
        }
        .using_resolution(adapter_limits.clone())
        .using_alignment(adapter_limits);
        // BUBBLE: le tas de descripteurs visibles des shaders de Direct3D 12 (seul moteur qui lit
        // cette limite) se réserve en entier à la création du device, en mémoire vidéo : 1 000 000
        // d'entrées par défaut, 30,5 Mio à 32 octets l'entrée, quand le jeu en tient quelques
        // milliers (groupes de liaison de la carte, des acteurs, des aperçus et des atlas de
        // l'interface). [`MAX_NON_SAMPLER_BINDINGS`] garde une marge d'un ordre de grandeur.
        let required_limits = wgpu::Limits {
            max_non_sampler_bindings: MAX_NON_SAMPLER_BINDINGS,
            ..required_limits
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("gpui_device"),
                required_features,
                required_limits,
                // BUBBLE: blocs fixes de 4 Mio pour la mémoire dédiée (4 Mio de plancher pour la
                // mémoire visible du processeur dans wgpu-hal) en Direct3D 12 et en Vulkan ; GL,
                // Metal et WebGPU ignorent ce réglage, et wgpu ne sous-alloue pas sur les
                // Iris(R) Xe. Avec `MemoryUsage`, un bloc double de 8 à 64 Mio avec leur nombre,
                // et gpu-allocator range une allocation dans le premier bloc qui l'accepte en
                // partant de la fin de sa liste : une texture d'atlas, ou le tampon d'indices de
                // samplers d'un groupe de liaison, créé pendant le rendu d'une carte y tombe et
                // garde ouvert un bloc de 64 Mio après elle ; le dernier bloc vide n'est jamais
                // rendu. Une allocation plus grande qu'un bloc a le sien, rendu à sa libération.
                memory_hints: wgpu::MemoryHints::Manual {
                    suballocated_device_memory_block_size: MEMORY_BLOCK..MEMORY_BLOCK,
                },
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                default_queue: wgpu::QueueDescriptor::default(),
            })
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create wgpu device: {e}"))?;

        Ok((
            device,
            queue,
            dual_source_blending,
            color_atlas_texture_format,
        ))
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn instance(display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>) -> wgpu::Instance {
        let backends = if cfg!(target_os = "windows") {
            wgpu::Backends::DX12
        } else if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN | wgpu::Backends::GL
        };
        Self::instance_with_backends(backends, display)
    }

    // BUBBLE: énumérer Vulkan charge les overlays tiers et une instance GLES charge ANGLE.
    // Sous Windows, l'appelant choisit donc une seule API par instance.
    #[cfg(not(target_family = "wasm"))]
    fn instance_with_backends(
        backends: wgpu::Backends,
        display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
    ) -> wgpu::Instance {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::default(),
            // BUBBLE: compilateur de shaders Direct3D 12 choisi par l'application
            // (`set_dx12_shader_compiler`), FXC sinon : livré avec Windows, il ne dépend
            // d'aucun fichier. Le défaut `Auto` prendrait le `dxcompiler.dll` trouvé dans le
            // PATH : celui du SDK sur un poste de dev, aucun chez un joueur.
            backend_options: wgpu::BackendOptions {
                dx12: wgpu::Dx12BackendOptions {
                    shader_compiler: Self::dx12_compiler(),
                    ..Default::default()
                },
                ..Default::default()
            },
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display,
        })
    }

    pub fn check_compatible_with_surface(&self, surface: &wgpu::Surface<'_>) -> anyhow::Result<()> {
        let caps = surface.get_capabilities(&self.adapter);
        if caps.formats.is_empty() {
            let info = self.adapter.get_info();
            anyhow::bail!(
                "Adapter {:?} (backend={:?}, device={:#06x}) is not compatible with the \
                 display surface for this window.",
                info.name,
                info.backend,
                info.device,
            );
        }
        Ok(())
    }

    /// BUBBLE: les adaptateurs de l'instance, une entrée par carte. DXGI peut rendre deux fois la
    /// same adapter, under one LUID or two (e.g. RTX 4070
    /// SUPER en `14efc` et `23f2f`, pilote 621.24), et wgpu-hal ne fusionne pas les doublons
    /// (`auxil/dxgi/factory.rs`) : il crée un `ID3D12Device` pour lire les capacités de chacun.
    /// La première entrée de chaque carte reste (`dx12_twin_of`). Chaque jumeau est oublié
    /// (`mem::forget`), jamais lâché, ni ici ni sur un autre fil : la libération de son device
    /// bloque pour toujours dans le pilote NVIDIA (`~CUMDAdapter`, verrou SRW de `nvwgf2umx`), et
    /// un fil bloqué là pourrait tenir un verrou du pilote contre le device retenu ; bloquée, la
    /// libération ne rendrait pas la mémoire non plus. Coût borné : un device Direct3D 12 est
    /// unique par adaptateur dans un processus, l'énumération suivante (récupération) reprend le
    /// même (mesuré sur une RTX 4070 Ti SUPER : 48 Mio au premier oubli, 47 Kio par énumération
    /// suivante). Sans effet hors de Direct3D 12.
    #[cfg(not(target_family = "wasm"))]
    async fn distinct_adapters(instance: &wgpu::Instance) -> Vec<wgpu::Adapter> {
        // Only Windows drops DXGI twins from the list.
        #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
        #[cfg(target_os = "windows")]
        {
            // Identité de chaque entrée, lue une fois (`get_info` copie ses textes) plutôt qu'à
            // chaque comparaison : quelques adaptateurs, une énumération par sélection.
            let identities: Vec<(wgpu::AdapterInfo, Option<u64>)> = adapters
                .iter()
                .map(|adapter| (adapter.get_info(), dxgi_luid(adapter)))
                .collect();
            // `extract_if` visite les entrées dans l'ordre : `position` suit `identities`.
            let mut position = 0;
            let twins = adapters.extract_if(.., |_| {
                let index = position;
                position += 1;
                let Some(first) = dx12_twin_of(&identities, index) else {
                    return false;
                };
                if let (Some((info, luid)), Some((_, first_luid))) =
                    (identities.get(index), identities.get(first))
                {
                    log::info!(
                        "Skipping DXGI twin adapter: {} (luid={luid:x?}, same card as \
                         luid={first_luid:x?})",
                        info.name,
                    );
                }
                true
            });
            for twin in twins {
                std::mem::forget(twin);
            }
        }
        adapters
    }

    /// Select an adapter and create a device, testing that the surface can actually be configured.
    /// This is the only reliable way to determine compatibility on hybrid GPU systems, where
    /// adapters may report surface compatibility via get_capabilities() but fail when actually
    /// configuring (e.g., NVIDIA reporting Vulkan Wayland support but failing because the
    /// Wayland compositor runs on the Intel GPU).
    #[cfg(not(target_family = "wasm"))]
    async fn select_adapter_and_device(
        instance: &wgpu::Instance,
        device_id_filter: Option<u32>,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<&CompositorGpuHint>,
        scope: AdapterScope,
        discrete_known: bool,
    ) -> Result<
        (
            wgpu::Adapter,
            wgpu::Device,
            wgpu::Queue,
            bool,
            TextureFormat,
        ),
        PassFailure,
    > {
        // BUBBLE: sous Direct3D 12, seule la carte essayée a un device (`select_dx12_adapter`).
        #[cfg(target_os = "windows")]
        // SAFETY: l'instance wgpu-hal n'est que lue, pendant que `instance` la tient.
        if let Some(hal) = unsafe { instance.as_hal::<wgpu::hal::api::Dx12>() } {
            return Self::select_dx12_adapter(
                instance,
                hal,
                device_id_filter,
                surface,
                config,
                scope,
                discrete_known,
            )
            .await;
        }

        let mut adapters = Self::distinct_adapters(instance).await;

        if adapters.is_empty() {
            return Err(PassFailure::plain(anyhow::anyhow!("No GPU adapters found")));
        }

        if let Some(device_id) = device_id_filter {
            log::info!("GPUI_DEVICE_ID filter: {:#06x}", device_id);
        }

        Self::sort_adapters(&mut adapters, device_id_filter, compositor_gpu);

        // BUBBLE: une fiche lue une fois par adaptateur (quelques cartes par poste) pour le
        // journal et la règle de préférence (`InfoPreferredRule`).
        let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(wgpu::Adapter::get_info).collect();
        #[cfg(any(target_os = "windows", test))]
        let (preferred_rule, saw_discrete) =
            InfoPreferredRule::from_infos(infos.iter(), device_id_filter, discrete_known);
        #[cfg(not(any(target_os = "windows", test)))]
        let _ = discrete_known;

        // Log all available adapters (in sorted order)
        log::info!("Found {} GPU adapter(s):", adapters.len());
        for (adapter, info) in adapters.iter().zip(&infos) {
            // BUBBLE: + le LUID DXGI, qui distingue deux cartes identiques d'une même carte
            // rendue deux fois.
            #[cfg(target_os = "windows")]
            let luid = dxgi_luid(adapter);
            #[cfg(not(target_os = "windows"))]
            let luid: Option<u64> = {
                let _ = adapter;
                None
            };
            log::info!(
                "  - {} (vendor={:#06x}, device={:#06x}, backend={:?}, type={:?}, luid={:x?})",
                info.name,
                info.vendor,
                info.device,
                info.backend,
                info.device_type,
                luid,
            );
        }

        // Test each adapter by creating a device and configuring the surface
        // BUBBLE: par index, sans sortir l'adaptateur de la liste : ceux qui restent sont lâchés
        // ensemble hors de ce fil (`release_adapters`), jamais l'un après l'autre sur l'UI.
        let mut selected = None;
        #[cfg(any(target_os = "windows", test))]
        let mut deferred_secondary = false;
        for (index, (adapter, info)) in adapters.iter().zip(&infos).enumerate() {
            let software = is_software_adapter(info);
            #[cfg(any(target_os = "windows", test))]
            let preferred = preferred_rule.matches(info);
            #[cfg(not(any(target_os = "windows", test)))]
            let preferred = true;
            match scope.decision(software, preferred) {
                CandidateAction::SkipSoftware => {
                    log::info!(
                        "Skipping software renderer: {} ({:?})",
                        info.name,
                        info.backend
                    );
                    continue;
                }
                #[cfg(any(target_os = "windows", test))]
                CandidateAction::DeferSecondary => {
                    deferred_secondary = true;
                    log::info!(
                        "Deferring secondary adapter {} ({:?}) until preferred GPU is tried on other APIs",
                        info.name,
                        info.backend
                    );
                    continue;
                }
                #[cfg(any(target_os = "windows", test))]
                CandidateAction::SkipAlreadyTried => continue,
                CandidateAction::Try => {}
            }

            log::info!("Testing adapter: {} ({:?})...", info.name, info.backend);

            match Self::try_adapter_with_surface(adapter, info.backend, surface, config).await {
                Ok(found) => {
                    log::info!(
                        "Selected GPU (passed configuration test): {} ({:?})",
                        info.name,
                        info.backend
                    );
                    selected = Some((index, found));
                    break;
                }
                Err(e) => {
                    log::info!(
                        "  Adapter {} ({:?}) failed: {}, trying next...",
                        info.name,
                        info.backend,
                        e
                    );
                }
            }
        }

        let Some((index, (device, queue, dual_source_blending, color_atlas_texture_format))) =
            selected
        else {
            release_adapters(adapters);
            return Err(PassFailure {
                error: anyhow::anyhow!(
                    "No GPU adapter found that can configure the display surface"
                ),
                #[cfg(any(target_os = "windows", test))]
                deferred_secondary,
                #[cfg(any(target_os = "windows", test))]
                saw_discrete,
            });
        };
        let adapter = adapters.swap_remove(index);
        release_adapters(adapters);
        Ok((
            adapter,
            device,
            queue,
            dual_source_blending,
            color_atlas_texture_format,
        ))
    }

    /// BUBBLE: la sélection Direct3D 12, une carte à la fois. DXGI liste les cartes sans device
    /// (`dx12_selection::candidates`) ; chacune n'est ouverte qu'à son essai
    /// (`expose_adapter`), et la première dont la surface se configure est gardée. Seules les
    /// cartes essayées ont eu un device. Celles dont la surface est refusée partent ensemble hors
    /// de ce fil (`release_adapters`) ; celle que wgpu-hal refuse après avoir créé son device
    /// (Resource Binding Tier 1, `dx12/adapter.rs`) le libère au retour d'`expose_adapter`, sur ce
    /// fil, comme avant. Une carte retenue du premier coup n'en laisse aucun à lâcher pendant
    /// window creation.
    #[cfg(target_os = "windows")]
    async fn select_dx12_adapter(
        instance: &wgpu::Instance,
        hal: &wgpu::hal::dx12::Instance,
        device_id_filter: Option<u32>,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        scope: AdapterScope,
        discrete_known: bool,
    ) -> Result<
        (
            wgpu::Adapter,
            wgpu::Device,
            wgpu::Queue,
            bool,
            TextureFormat,
        ),
        PassFailure,
    > {
        let candidates = crate::dx12_selection::candidates(hal, device_id_filter);
        if candidates.is_empty() {
            return Err(PassFailure::plain(anyhow::anyhow!("No GPU adapters found")));
        }
        let (preferred_rule, saw_discrete) = crate::dx12_selection::PreferredRule::from_candidates(
            &candidates,
            device_id_filter,
            discrete_known,
        );
        if let Some(device_id) = device_id_filter {
            log::info!("GPUI_DEVICE_ID filter: {:#06x}", device_id);
        }
        log::info!("Found {} GPU adapter(s):", candidates.len());
        for candidate in &candidates {
            log::info!(
                "  - {} (vendor={:#06x}, device={:#06x}, backend=Dx12, software={}, luid={:x})",
                candidate.name,
                candidate.vendor,
                candidate.device,
                candidate.software,
                candidate.luid,
            );
        }

        // Les cartes essayées sans succès : aucune d'ordinaire.
        let mut refused = Vec::new();
        let mut deferred_secondary = false;
        for candidate in &candidates {
            match scope.decision(candidate.software, preferred_rule.matches(candidate)) {
                CandidateAction::SkipSoftware => {
                    log::info!("Skipping software renderer: {} (Dx12)", candidate.name);
                    continue;
                }
                CandidateAction::DeferSecondary => {
                    deferred_secondary = true;
                    log::info!(
                        "Deferring secondary adapter {} (Dx12) until preferred GPU is tried on other APIs",
                        candidate.name
                    );
                    continue;
                }
                CandidateAction::SkipAlreadyTried => continue,
                CandidateAction::Try => {}
            }
            log::info!("Testing adapter: {} (Dx12)...", candidate.name);
            let Some(exposed) = hal.expose_adapter(crate::dx12_selection::luid(candidate.luid))
            else {
                log::info!(
                    "  Adapter {} (Dx12) failed: no Direct3D 12 device, trying next...",
                    candidate.name
                );
                continue;
            };
            // SAFETY: `exposed` vient de l'instance wgpu-hal de `instance` (`as_hal`).
            let adapter = unsafe { instance.create_adapter_from_hal(exposed) };
            match Self::try_adapter_with_surface(&adapter, wgpu::Backend::Dx12, surface, config)
                .await
            {
                Ok((device, queue, dual_source_blending, color_atlas_texture_format)) => {
                    log::info!(
                        "Selected GPU (passed configuration test): {} (Dx12)",
                        candidate.name
                    );
                    release_adapters(refused);
                    return Ok((
                        adapter,
                        device,
                        queue,
                        dual_source_blending,
                        color_atlas_texture_format,
                    ));
                }
                Err(e) => {
                    log::info!(
                        "  Adapter {} (Dx12) failed: {}, trying next...",
                        candidate.name,
                        e
                    );
                    refused.push(adapter);
                }
            }
        }
        release_adapters(refused);
        Err(PassFailure {
            error: anyhow::anyhow!("No GPU adapter found that can configure the display surface"),
            deferred_secondary,
            saw_discrete,
        })
    }

    /// Sort adapters into a single priority order (BUBBLE: tiers in `adapter_rank`).
    #[cfg(not(target_family = "wasm"))]
    fn sort_adapters(
        adapters: &mut [wgpu::Adapter],
        device_id_filter: Option<u32>,
        compositor_gpu: Option<&CompositorGpuHint>,
    ) {
        // BUBBLE: le rang vient d'`adapter_rank`, que les essais vérifient sans carte.
        adapters.sort_by_key(|adapter| {
            adapter_rank(&adapter.get_info(), device_id_filter, compositor_gpu)
        });
    }

    /// Try to use an adapter with a surface by creating a device and testing configuration.
    /// Returns the device and queue if successful, allowing them to be reused.
    #[cfg(not(target_family = "wasm"))]
    async fn try_adapter_with_surface(
        adapter: &wgpu::Adapter,
        backend: wgpu::Backend,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(wgpu::Device, wgpu::Queue, bool, TextureFormat)> {
        let caps = surface.get_capabilities(adapter);
        if caps.formats.is_empty() {
            anyhow::bail!("no compatible surface formats");
        }
        if caps.alpha_modes.is_empty() {
            anyhow::bail!("no compatible alpha modes");
        }

        let (device, queue, dual_source_blending, color_atlas_texture_format) =
            Self::create_device(adapter).await?;
        // `DeviceErrorState::install` is only registered once the adapter is chosen (`assemble`).
        // Without a temporary callback here, a device loss during `surface.configure` would stay
        // silent because wgpu does not route `ErrorType::DeviceLost` into error scopes.
        let device_lost = Arc::new(Mutex::new(None::<String>));
        device.set_device_lost_callback({
            let device_lost = Arc::clone(&device_lost);
            move |reason, message| {
                *device_lost.lock() = Some(format!("{reason:?}: {message}"));
            }
        });
        // Test with the configuration the renderer will use, so that it doesn't need to
        // configure the surface a second time.
        let (surface_config, _, _) =
            WgpuRenderer::surface_configuration(surface, adapter, &device, config)?;
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);

        surface.configure(&device, &surface_config);

        // Popped in reverse push order.
        let internal_error = internal_scope.pop().await;
        let oom_error = oom_scope.pop().await;
        let validation_error = validation_scope.pop().await;
        let scope_error = validation_error
            .or(oom_error)
            .or(internal_error)
            .map(|error| error.to_string());
        let lost_reason = device_lost.lock().take();
        verify_surface_configuration(
            scope_error.as_deref(),
            lost_reason.as_deref(),
            crate::wgpu_renderer::surface_has_swapchain(surface, backend),
        )?;

        Ok((
            device,
            queue,
            dual_source_blending,
            color_atlas_texture_format,
        ))
    }

    fn select_color_texture_format(adapter: &wgpu::Adapter) -> anyhow::Result<wgpu::TextureFormat> {
        let required_usages = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let bgra_features = adapter.get_texture_format_features(wgpu::TextureFormat::Bgra8Unorm);
        let rgba_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm);
        #[cfg(target_family = "wasm")]
        if adapter.get_info().backend == wgpu::Backend::Gl
            && rgba_features.allowed_usages.contains(required_usages)
        {
            return Ok(wgpu::TextureFormat::Rgba8Unorm);
        }
        if bgra_features.allowed_usages.contains(required_usages) {
            return Ok(wgpu::TextureFormat::Bgra8Unorm);
        }
        if rgba_features.allowed_usages.contains(required_usages) {
            let info = adapter.get_info();
            log::warn!(
                "Adapter {} ({:?}) does not support Bgra8Unorm atlas textures with usages {:?}; \
                 falling back to Rgba8Unorm atlas textures.",
                info.name,
                info.backend,
                required_usages,
            );
            return Ok(wgpu::TextureFormat::Rgba8Unorm);
        }

        let info = adapter.get_info();
        Err(anyhow::anyhow!(
            "Adapter {} ({:?}, device={:#06x}) does not support a usable color atlas texture \
             format with usages {:?}. Bgra8Unorm allowed usages: {:?}; \
             Rgba8Unorm allowed usages: {:?}.",
            info.name,
            info.backend,
            info.device,
            required_usages,
            bgra_features.allowed_usages,
            rgba_features.allowed_usages,
        ))
    }
    pub fn backend(&self) -> WgpuBackend {
        self.backend
    }

    /// BUBBLE: vrai aussi pour un OpenGL natif sans tampon de stockage (`texture_transport`).
    pub fn uses_webgl_instance_data(&self) -> bool {
        self.texture_transport
    }

    /// BUBBLE: les données d'instance passent par une texture (`shaders_webgl.wgsl`) au lieu de
    /// tampons de stockage : en WebGL2, et sous un OpenGL natif dont les sommets ne lisent pas
    /// de tampon de stockage (OpenGL d'avant 4.3 sans `GL_ARB_shader_storage_buffer_object`)
    /// ou qui n'atteint pas les limites de `downlevel_defaults`. Le device s'ouvre alors avec
    /// les limites de WebGL2 (`create_device`). Direct3D 12, Vulkan et Metal : jamais.
    fn texture_transport(adapter: &wgpu::Adapter) -> bool {
        if adapter.get_info().backend != wgpu::Backend::Gl {
            return false;
        }
        if cfg!(target_family = "wasm") {
            return true;
        }
        Self::native_gl_texture_transport(
            adapter.get_downlevel_capabilities().flags,
            adapter.limits(),
        )
    }

    // BUBBLE: requiert le stockage aux deux étapes et le profil natif pour garder ses pipelines.
    fn native_gl_texture_transport(flags: wgpu::DownlevelFlags, limits: wgpu::Limits) -> bool {
        let storage = wgpu::DownlevelFlags::VERTEX_STORAGE | wgpu::DownlevelFlags::FRAGMENT_STORAGE;
        !flags.contains(storage)
            || !wgpu::Limits::downlevel_defaults()
                .using_resolution(limits.clone())
                .using_alignment(limits.clone())
                .check_limits(&limits)
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.dual_source_blending
    }

    pub fn color_texture_format(&self) -> wgpu::TextureFormat {
        self.color_texture_format
    }

    /// Returns true if the GPU device was lost (e.g., due to driver crash, suspend/resume).
    /// When this returns true, the context should be recreated.
    pub fn device_lost(&self) -> bool {
        self.errors.device_lost()
    }

    /// The device-wide error state, shared with renderers on this device.
    pub fn errors(&self) -> &Arc<DeviceErrorState> {
        &self.errors
    }
}

/// BUBBLE: règle déterminant les adaptateurs préférés d'une passe non-DX12 (`wgpu::AdapterInfo`).
/// Symétrique de `dx12_selection::PreferredRule` : si `GPUI_DEVICE_ID` est renseigné (non nul),
/// seule cette carte est préférée (même si elle manque à cette passe, afin de ne jamais rabattre
/// vers un iGPU avant d'avoir essayé les autres API) ; sinon, en présence d'un `DiscreteGpu` (dans
/// cette passe ou une passe précédente `discrete_known`) et d'un matériel non discret, seuls les
/// `DiscreteGpu` sont préférés ; sinon tout matériel est préféré.
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InfoPreferredRule {
    ByDeviceId(u32),
    DiscreteOnly,
    AllHardware,
}

#[cfg(any(target_os = "windows", test))]
impl InfoPreferredRule {
    fn from_infos<'a>(
        infos: impl Iterator<Item = &'a wgpu::AdapterInfo>,
        device_id_filter: Option<u32>,
        discrete_known: bool,
    ) -> (Self, bool) {
        let mut has_discrete = false;
        let mut has_non_discrete = false;
        for info in infos {
            if is_software_adapter(info) {
                continue;
            }
            if info.device_type == wgpu::DeviceType::DiscreteGpu {
                has_discrete = true;
            } else {
                has_non_discrete = true;
            }
        }
        if let Some(id) = device_id_filter
            && id != 0
        {
            return (Self::ByDeviceId(id), has_discrete);
        }
        if (has_discrete || discrete_known) && has_non_discrete {
            return (Self::DiscreteOnly, has_discrete);
        }
        (Self::AllHardware, has_discrete)
    }

    fn matches(self, info: &wgpu::AdapterInfo) -> bool {
        if is_software_adapter(info) {
            return false;
        }
        match self {
            Self::ByDeviceId(id) => info.device != 0 && info.device == id,
            Self::DiscreteOnly => info.device_type == wgpu::DeviceType::DiscreteGpu,
            Self::AllHardware => true,
        }
    }
}

/// Priority of an adapter, lowest first. Tiers (from highest to lowest):
///
/// 1. GPUI_DEVICE_ID match — explicit user override
/// 2. Compositor GPU match — the GPU the display server is rendering on
/// 3. Device type (Discrete > Integrated > Other > Virtual > Cpu).
///    "Other" ranks above "Virtual" because OpenGL seems to count as "Other".
/// 4. Backend — prefer Vulkan/Metal/Dx12 over GL/etc.
///
/// BUBBLE: sorti de `sort_adapters` pour les essais. Deux cartes de même rang gardent l'ordre
/// de l'énumération (tri stable) : DXGI rend d'abord la carte de l'écran principal.
#[cfg(not(target_family = "wasm"))]
fn adapter_rank(
    info: &wgpu::AdapterInfo,
    device_id_filter: Option<u32>,
    compositor_gpu: Option<&CompositorGpuHint>,
) -> (u8, u8, u8, u8) {
    // Backends like OpenGL report device=0 for all adapters, so
    // device-based matching is only meaningful when non-zero.
    let device_known = info.device != 0;
    let user_override: u8 = match device_id_filter {
        Some(id) if device_known && info.device == id => 0,
        _ => 1,
    };
    let compositor_match: u8 = match compositor_gpu {
        Some(hint)
            if device_known && info.vendor == hint.vendor_id && info.device == hint.device_id =>
        {
            0
        }
        _ => 1,
    };
    // BUBBLE: un pilote logiciel annoncé en `Other` par ANGLE passe après toute vraie carte.
    let type_priority: u8 = if is_software_adapter(info) {
        4
    } else {
        match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::Other => 2,
            wgpu::DeviceType::VirtualGpu => 3,
            wgpu::DeviceType::Cpu => 4,
        }
    };
    let backend_priority: u8 = match info.backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0,
        _ => 1,
    };
    (
        user_override,
        compositor_match,
        type_priority,
        backend_priority,
    )
}

/// BUBBLE: l'entrée plus tôt dans `entries` (identité, LUID DXGI) dont `entries[index]` est le
/// jumeau : la première entrée Direct3D 12 de même LUID, ou de même API, fabricant, modèle et
/// driver under another LUID. `None` for the first entry of a card and
/// hors de Direct3D 12 (sans LUID). Deux cartes physiques identiques sur un même pilote passent
/// aussi pour des jumeaux, faute d'autre signe chez DXGI : la première, celle de l'écran
/// principal, reste. Une liste de quelques adaptateurs : un parcours, sans allocation.
#[cfg(any(target_os = "windows", test))]
fn dx12_twin_of(entries: &[(wgpu::AdapterInfo, Option<u64>)], index: usize) -> Option<usize> {
    let (info, luid) = entries.get(index)?;
    let luid = (*luid)?;
    entries
        .get(..index)?
        .iter()
        .position(|(earlier, earlier_luid)| {
            earlier_luid.is_some_and(|earlier_luid| {
                earlier_luid == luid
                    || (earlier.backend == info.backend
                        && earlier.vendor == info.vendor
                        && earlier.device == info.device
                        && earlier.driver == info.driver
                        && earlier.driver_info == info.driver_info)
            })
        })
}

/// BUBBLE: lâche les adaptateurs écartés par une sélection sans arrêter le fil appelant (UI,
/// récupération). Un adaptateur Direct3D 12 tient un `ID3D12Device` dont la libération entre dans
/// le pilote (`~CUMDAdapter`) : ceux d'une liste partent ensemble sur un fil détaché, qui libère
/// la mémoire du pilote, là où un oubli la garderait pour la session (WARP compris). Les jumeaux,
/// seuls connus pour bloquer, sont déjà oubliés (`distinct_adapters`). Les autres API se lâchent
/// sur place, comme avant : un adaptateur Vulkan ne tient aucun device, et un contexte OpenGL ne
/// change pas de fil.
#[cfg(not(target_family = "wasm"))]
fn release_adapters(adapters: Vec<wgpu::Adapter>) {
    #[cfg(target_os = "windows")]
    if adapters.iter().any(|adapter| dxgi_luid(adapter).is_some()) {
        // Si le fil ne part pas, la fermeture est lâchée ici sans son contenu : les adaptateurs
        // sont alors oubliés plutôt que lâchés sur le fil appelant.
        let adapters = std::mem::ManuallyDrop::new(adapters);
        // Le nom du fil est une `String` de `thread::Builder` : une par sélection.
        let spawned = std::thread::Builder::new()
            .name(String::from("gpu-adapter-release"))
            .spawn(move || drop(std::mem::ManuallyDrop::into_inner(adapters)));
        if let Err(error) = spawned {
            log::warn!("GPU adapters left unreleased: no release thread ({error})");
        }
        return;
    }
    drop(adapters);
}

/// BUBBLE: l'`AdapterLuid` DXGI d'un adaptateur Direct3D 12, qui désigne une carte pour toute la
/// session du système ; `None` sous Vulkan et OpenGL.
#[cfg(target_os = "windows")]
fn dxgi_luid(adapter: &wgpu::Adapter) -> Option<u64> {
    // SAFETY: l'adaptateur wgpu-hal n'est que lu, et la poignée rendue est lâchée avant la fin de
    // la fonction, pendant que `adapter` le tient ; `None` pour une autre API.
    let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }?;
    // SAFETY: `GetDesc2` remplit une description par valeur sur l'adaptateur DXGI vivant que
    // tient `hal` ; aucun pointeur n'en sort.
    let desc = unsafe { hal.raw_adapter().GetDesc2() }.ok()?;
    let luid = desc.AdapterLuid;
    Some((u64::from(luid.HighPart.cast_unsigned()) << 32) | u64::from(luid.LowPart))
}

#[cfg(not(target_family = "wasm"))]
fn parse_pci_id(id: &str) -> anyhow::Result<u32> {
    let mut id = id.trim();

    if id.starts_with("0x") || id.starts_with("0X") {
        id = &id[2..];
    }
    let is_hex_string = id.chars().all(|c| c.is_ascii_hexdigit());
    let is_4_chars = id.len() == 4;
    anyhow::ensure!(
        is_4_chars && is_hex_string,
        "Expected a 4 digit PCI ID in hexadecimal format"
    );

    u32::from_str_radix(id, 16).context("parsing PCI ID as hex")
}

/// Verdict of the initial surface configuration during adapter selection
/// (`try_adapter_with_surface`). Rejects an adapter if an error scope fired, the device was lost
/// during `surface.configure`, or the surface has no swapchain.
#[cfg(not(target_family = "wasm"))]
fn verify_surface_configuration(
    scope_error: Option<&str>,
    device_lost: Option<&str>,
    has_swapchain: bool,
) -> anyhow::Result<()> {
    if let Some(error) = scope_error {
        anyhow::bail!("surface configuration failed: {error}");
    }
    if let Some(reason) = device_lost {
        anyhow::bail!("surface configuration lost the GPU device ({reason})");
    }
    if !has_swapchain {
        anyhow::bail!("surface configuration did not create a swapchain");
    }
    Ok(())
}

/// BUBBLE: vrai si l'adaptateur est un rendu logiciel, y compris lorsque wgpu-hal GLES (ANGLE sur
/// Windows) annonce un pilote logiciel hors `DeviceType::Cpu` (wgpu-hal 28.0.1 ne classe en `Cpu`
/// que « mesa offscreen », « swiftshader » et « llvmpipe », laissant passer ANGLE sur
/// « Microsoft Basic Render Driver » pour une vraie carte).
pub fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
    info.device_type == wgpu::DeviceType::Cpu || is_software_adapter_name(&info.name)
}

/// BUBBLE: noms connus de pilotes de rendu logiciel (insensible à la casse, sans allocation).
pub fn is_software_adapter_name(name: &str) -> bool {
    const NAMES: &[&[u8]] = &[
        b"microsoft basic render",
        b"llvmpipe",
        b"software rasterizer",
        b"swiftshader",
        b"mesa offscreen",
    ];
    let bytes = name.as_bytes();
    NAMES.iter().any(|needle| {
        bytes
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        BackendForce, CandidateAction, DX12_HARDWARE, DX12_PREFERRED, DX12_SECONDARY,
        DX12_SOFTWARE, DeviceErrorState, GL_HARDWARE, InfoPreferredRule, PassFailure,
        UnattributedLog, VULKAN_PREFERRED, VULKAN_SECONDARY, WgpuContext, adapter_rank,
        dx12_twin_of, is_software_adapter, is_software_adapter_name, parse_pci_id,
        run_native_passes,
    };

    fn adapter(name: &str, device: u32, device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: String::from(name),
            vendor: 0x10de,
            device,
            device_type,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Dx12,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: None,
            limit_bucket: None,
        }
    }

    /// BUBBLE: les entrées gardées d'une énumération (`distinct_adapters`), dans leur ordre.
    fn distinct(entries: &[(wgpu::AdapterInfo, Option<u64>)]) -> Vec<&wgpu::AdapterInfo> {
        (0..entries.len())
            .filter(|&index| dx12_twin_of(entries, index).is_none())
            .map(|index| &entries[index].0)
            .collect()
    }

    fn rtx_4070_super() -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            driver: String::from("32.0.15.6124"),
            ..adapter(
                "NVIDIA GeForce RTX 4070 SUPER",
                0x2783,
                wgpu::DeviceType::DiscreteGpu,
            )
        }
    }

    /// DXGI may report the same RTX 4070 SUPER under two LUIDs (`14efc`, `23f2f`),
    /// puis WARP : le jumeau renvoie à la première entrée, rendue sous un même LUID comme sous un
    /// autre ; WARP et l'entrée Vulkan de la même carte (sans LUID) restent.
    #[test]
    fn dxgi_twins_point_to_the_first_entry_of_their_card() {
        let warp = adapter(
            "Microsoft Basic Render Driver",
            0x008c,
            wgpu::DeviceType::Cpu,
        );
        let vulkan = wgpu::AdapterInfo {
            backend: wgpu::Backend::Vulkan,
            ..rtx_4070_super()
        };
        let entries = [
            (rtx_4070_super(), Some(0x14efc)),
            (rtx_4070_super(), Some(0x23f2f)),
            (warp, Some(0x179bd)),
            (rtx_4070_super(), Some(0x14efc)),
            (vulkan, None),
        ];
        let twins: Vec<_> = (0..entries.len())
            .map(|index| dx12_twin_of(&entries, index))
            .collect();
        assert_eq!(twins, [None, Some(0), None, Some(0), None]);
    }

    /// BUBBLE: une seconde carte du même fabricant (autre modèle) ou sur un autre pilote reste,
    /// et la sélection range les entrées gardées dans l'ordre de DXGI : cartes dédiées, iGPU,
    /// puis WARP ; le jumeau n'est jamais essayé.
    #[test]
    fn selection_keeps_other_cards_and_dxgi_order_without_twins() {
        let integrated = wgpu::AdapterInfo {
            vendor: 0x8086,
            ..adapter("Intel UHD", 0x4680, wgpu::DeviceType::IntegratedGpu)
        };
        let rtx_4090 = wgpu::AdapterInfo {
            driver: String::from("32.0.15.6124"),
            ..adapter(
                "NVIDIA GeForce RTX 4090",
                0x2684,
                wgpu::DeviceType::DiscreteGpu,
            )
        };
        let older_driver = wgpu::AdapterInfo {
            driver: String::from("31.0.15.5222"),
            ..rtx_4070_super()
        };
        let warp = adapter(
            "Microsoft Basic Render Driver",
            0x008c,
            wgpu::DeviceType::Cpu,
        );
        let entries = [
            (integrated, Some(1_u64)),
            (rtx_4070_super(), Some(2)),
            (rtx_4070_super(), Some(3)),
            (rtx_4090, Some(4)),
            (older_driver, Some(5)),
            (warp, Some(6)),
        ];
        let mut kept = distinct(&entries);
        kept.sort_by_key(|info| adapter_rank(info, None, None));
        let order: Vec<_> = kept
            .iter()
            .map(|info| (info.device, info.driver.as_str()))
            .collect();
        assert_eq!(
            order,
            [
                (0x2783, "32.0.15.6124"),
                (0x2684, "32.0.15.6124"),
                (0x2783, "31.0.15.5222"),
                (0x4680, ""),
                (0x008c, ""),
            ]
        );
    }

    /// Preferred hardware (discrete / `GPUI_DEVICE_ID`) is tried across DX12, Vulkan and GL/ANGLE
    /// before secondary hardware (iGPU) and WARP. `dx12` never falls back to another API.
    #[test]
    fn windows_passes_try_preferred_then_secondary_then_warp() {
        assert_eq!(
            BackendForce::Auto.passes(),
            [
                DX12_PREFERRED,
                VULKAN_PREFERRED,
                GL_HARDWARE,
                DX12_SECONDARY,
                VULKAN_SECONDARY,
                DX12_SOFTWARE
            ]
        );
        assert_eq!(BackendForce::Dx12.passes(), [DX12_HARDWARE, DX12_SOFTWARE]);
        assert_eq!(
            BackendForce::Vulkan.passes(),
            [
                VULKAN_PREFERRED,
                DX12_PREFERRED,
                GL_HARDWARE,
                VULKAN_SECONDARY,
                DX12_SECONDARY,
                DX12_SOFTWARE
            ]
        );
        assert_eq!(
            BackendForce::Gl.passes(),
            [
                GL_HARDWARE,
                DX12_PREFERRED,
                VULKAN_PREFERRED,
                DX12_SECONDARY,
                VULKAN_SECONDARY,
                DX12_SOFTWARE
            ]
        );
        // Software rendering is only allowed in the final pass regardless of override.
        for force in [
            BackendForce::Auto,
            BackendForce::Dx12,
            BackendForce::Vulkan,
            BackendForce::Gl,
        ] {
            let passes = force.passes();
            let (last, before) = passes.split_last().expect("at least one pass");
            assert_eq!(*last, DX12_SOFTWARE, "{force:?}");
            assert!(
                before.iter().all(|pass| !pass.scope.software()),
                "{force:?}"
            );
        }
    }

    #[test]
    fn backend_force_reads_dx12_vulkan_gl_angle_and_auto_and_rejects_the_rest() {
        assert_eq!(BackendForce::parse(None), Ok(BackendForce::Auto));
        assert_eq!(BackendForce::parse(Some("")), Ok(BackendForce::Auto));
        assert_eq!(BackendForce::parse(Some(" AUTO ")), Ok(BackendForce::Auto));
        assert_eq!(BackendForce::parse(Some("Gl\n")), Ok(BackendForce::Gl));
        assert_eq!(BackendForce::parse(Some("AnGlE\n")), Ok(BackendForce::Gl));
        assert_eq!(BackendForce::parse(Some("Dx12")), Ok(BackendForce::Dx12));
        assert_eq!(
            BackendForce::parse(Some("Vulkan")),
            Ok(BackendForce::Vulkan)
        );
        assert_eq!(BackendForce::parse(Some(" metal ")), Err("metal"));
    }

    #[test]
    fn native_gl_uses_texture_when_storage_is_unavailable_or_limits_are_too_low() {
        use wgpu::{DownlevelFlags, Limits};

        let flags = DownlevelFlags::all();
        assert!(!WgpuContext::native_gl_texture_transport(
            flags,
            Limits::downlevel_defaults(),
        ));
        assert!(WgpuContext::native_gl_texture_transport(
            DownlevelFlags::empty(),
            Limits::downlevel_defaults(),
        ));
        assert!(WgpuContext::native_gl_texture_transport(
            flags,
            Limits::downlevel_webgl2_defaults(),
        ));
    }

    /// BUBBLE: une erreur répétée à chaque frame n'écrit qu'une ligne par intervalle, qui dit
    /// combien ont été tues.
    #[test]
    fn unattributed_errors_log_once_per_interval() {
        let mut log = UnattributedLog::default();
        let start = std::time::Instant::now();
        assert_eq!(log.admit(start), Some(0));
        assert_eq!(log.admit(start + UnattributedLog::INTERVAL / 2), None);
        assert_eq!(log.admit(start + UnattributedLog::INTERVAL / 2), None);
        assert_eq!(log.admit(start + UnattributedLog::INTERVAL), Some(2));
        assert_eq!(log.admit(start + UnattributedLog::INTERVAL), None);
    }

    #[test]
    fn device_errors_are_observed_independently() {
        let errors = DeviceErrorState::default();
        let mut first = 0;
        let mut second = 0;
        assert_eq!(errors.observe_error(&mut first), None);
        errors.record("first".into());
        assert_eq!(errors.observe_error(&mut first).as_deref(), Some("first"));
        assert_eq!(errors.observe_error(&mut first), None);
        assert_eq!(errors.observe_error(&mut second).as_deref(), Some("first"));
        assert_eq!(errors.observe_error(&mut second), None);

        errors.record("second".into());
        assert_eq!(errors.observe_error(&mut second).as_deref(), Some("second"));
        assert_eq!(errors.observe_error(&mut first).as_deref(), Some("second"));
        assert_eq!(errors.observe_error(&mut first), None);
        assert_eq!(errors.observe_error(&mut second), None);
    }

    #[test]
    fn device_errors_coalesce_and_new_observers_see_latest() {
        let errors = DeviceErrorState::default();
        errors.record("older".into());
        errors.record("latest".into());
        let mut generation = 0;
        assert_eq!(
            errors.observe_error(&mut generation).as_deref(),
            Some("latest")
        );
        assert_eq!(errors.observe_error(&mut generation), None);

        let replacement = DeviceErrorState::default();
        replacement.record("replacement".into());
        generation = 0;
        assert_eq!(
            replacement.observe_error(&mut generation).as_deref(),
            Some("replacement")
        );
        assert_eq!(replacement.observe_error(&mut generation), None);
    }

    #[test]
    fn test_parse_device_id() {
        assert!(parse_pci_id("0xABCD").is_ok());
        assert!(parse_pci_id("ABCD").is_ok());
        assert!(parse_pci_id("abcd").is_ok());
        assert!(parse_pci_id("1234").is_ok());
        assert!(parse_pci_id("123").is_err());
        assert_eq!(
            parse_pci_id(&format!("{:x}", 0x1234)).unwrap(),
            parse_pci_id(&format!("{:X}", 0x1234)).unwrap(),
        );

        assert_eq!(
            parse_pci_id(&format!("{:#x}", 0x1234)).unwrap(),
            parse_pci_id(&format!("{:#X}", 0x1234)).unwrap(),
        );
    }

    /// BUBBLE: classement commun des pilotes logiciels (ANGLE sur Microsoft Basic Render Driver).
    #[test]
    fn software_adapter_recognizes_angle_basic_render_driver() {
        assert!(is_software_adapter_name(
            "ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11 vs_5_0 ps_5_0, D3D11)"
        ));
        assert!(is_software_adapter_name("llvmpipe (LLVM 17.0.6, 256 bits)"));
        assert!(is_software_adapter_name("Mesa Offscreen"));
        assert!(!is_software_adapter_name("NVIDIA GeForce RTX 4080"));
        assert!(!is_software_adapter_name(
            "ANGLE (Intel, Intel(R) HD Graphics 4600 Direct3D11 vs_5_0 ps_5_0, D3D11)"
        ));

        let info = wgpu::AdapterInfo {
            name: String::from(
                "ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11, D3D11)",
            ),
            vendor: 0,
            device: 0,
            device_type: wgpu::DeviceType::Other,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Gl,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: None,
            limit_bucket: None,
        };
        assert!(is_software_adapter(&info));
    }

    /// Adapter selection must reject any adapter whose `surface.configure` lost the device or
    /// failed to create a swapchain so subsequent passes can be tried instead of panicking.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn surface_configuration_verification_rejects_lost_device_and_missing_swapchain() {
        assert!(super::verify_surface_configuration(None, None, true).is_ok());

        let scope_err =
            super::verify_surface_configuration(Some("InvalidSurface"), None, false).unwrap_err();
        assert!(scope_err.to_string().contains("InvalidSurface"));

        let lost_err =
            super::verify_surface_configuration(None, Some("Unknown: Device is lost"), false)
                .unwrap_err();
        assert!(lost_err.to_string().contains("lost the GPU device"));

        let lost_even_with_swapchain =
            super::verify_surface_configuration(None, Some("Unknown: Device is lost"), true)
                .unwrap_err();
        assert!(
            lost_even_with_swapchain
                .to_string()
                .contains("lost the GPU device")
        );

        let missing_swapchain = super::verify_surface_configuration(None, None, false).unwrap_err();
        assert!(
            missing_swapchain
                .to_string()
                .contains("did not create a swapchain")
        );
    }

    /// Replays multi-pass Windows selection with `dx12_selection`, `InfoPreferredRule`, and
    /// `AdapterScope`, returning `(selected, attempts)`.
    #[cfg(not(target_family = "wasm"))]
    fn simulate_windows_selection(
        force: BackendForce,
        device_id_filter: Option<u32>,
        dx12_cards: &[(&str, u32, usize, bool)],
        vulkan_cards: &[(&str, u32, wgpu::DeviceType)],
        gl_cards: &[(&str, u32, wgpu::DeviceType)],
        mut succeeds: impl FnMut(wgpu::Backend, &str) -> bool,
    ) -> (
        anyhow::Result<(wgpu::Backend, String)>,
        Vec<(wgpu::Backend, String)>,
    ) {
        let mut tried = Vec::new();
        let selected = run_native_passes(
            force.passes(),
            || false,
            || {},
            |pass, discrete_known| {
                let mut deferred_secondary = false;
                let saw_discrete;
                if pass.api == wgpu::Backend::Dx12 {
                    let mut candidates: Vec<crate::dx12_selection::Candidate> = dx12_cards
                        .iter()
                        .enumerate()
                        .map(|(i, &(name, device, vram, software))| {
                            crate::dx12_selection::Candidate {
                                luid: (i as u64) + 1,
                                name: name.to_owned(),
                                vendor: if software { 0x1414 } else { 0x1002 },
                                device,
                                subsystem: 0,
                                revision: 0,
                                dedicated_memory: vram,
                                software,
                            }
                        })
                        .collect();
                    crate::dx12_selection::order(&mut candidates, device_id_filter);
                    let (rule, pass_saw_discrete) =
                        crate::dx12_selection::PreferredRule::from_candidates(
                            &candidates,
                            device_id_filter,
                            discrete_known,
                        );
                    saw_discrete = pass_saw_discrete;
                    for candidate in &candidates {
                        match pass
                            .scope
                            .decision(candidate.software, rule.matches(candidate))
                        {
                            CandidateAction::Try => {
                                tried.push((wgpu::Backend::Dx12, candidate.name.clone()));
                                if succeeds(wgpu::Backend::Dx12, &candidate.name) {
                                    return Ok((wgpu::Backend::Dx12, candidate.name.clone()));
                                }
                            }
                            CandidateAction::DeferSecondary => deferred_secondary = true,
                            CandidateAction::SkipSoftware | CandidateAction::SkipAlreadyTried => {}
                        }
                    }
                } else {
                    let raw = if pass.api == wgpu::Backend::Vulkan {
                        vulkan_cards
                    } else {
                        gl_cards
                    };
                    let mut infos: Vec<wgpu::AdapterInfo> = raw
                        .iter()
                        .map(|&(name, device, device_type)| wgpu::AdapterInfo {
                            backend: pass.api,
                            vendor: 0x1002,
                            ..adapter(name, device, device_type)
                        })
                        .collect();
                    infos.sort_by_key(|info| adapter_rank(info, device_id_filter, None));
                    let (rule, pass_saw_discrete) = InfoPreferredRule::from_infos(
                        infos.iter(),
                        device_id_filter,
                        discrete_known,
                    );
                    saw_discrete = pass_saw_discrete;
                    for info in &infos {
                        let software = is_software_adapter(info);
                        match pass.scope.decision(software, rule.matches(info)) {
                            CandidateAction::Try => {
                                tried.push((pass.api, info.name.clone()));
                                if succeeds(pass.api, &info.name) {
                                    return Ok((pass.api, info.name.clone()));
                                }
                            }
                            CandidateAction::DeferSecondary => deferred_secondary = true,
                            CandidateAction::SkipSoftware | CandidateAction::SkipAlreadyTried => {}
                        }
                    }
                }
                Err(PassFailure {
                    error: anyhow::anyhow!("no adapter"),
                    deferred_secondary,
                    saw_discrete,
                })
            },
        );
        (selected, tried)
    }

    /// Hybrid desktop (RX 7900 XT 20 GB + Ryzen iGPU 485 MiB, `GPUI_DEVICE_ID=0x744c`).
    /// Quand DX12 échoue sur la RX 7900 XT, la sélection doit passer à `RX 7900 XT (Vulkan)` et
    /// ne JAMAIS basculer silencieusement sur l'iGPU 485 Mio en DX12.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn f11_1079_discrete_dx12_failure_tries_discrete_vulkan_before_igpu_dx12() {
        let dx12 = [
            ("AMD Radeon RX 7900 XT", 0x744c, 20_420 << 20, false),
            ("AMD Radeon(TM) Graphics", 0x164e, 485 << 20, false),
            ("Microsoft Basic Render Driver", 0x008c, 0, true),
        ];
        let vulkan = [
            (
                "AMD Radeon RX 7900 XT",
                0x744c,
                wgpu::DeviceType::DiscreteGpu,
            ),
            (
                "AMD Radeon(TM) Graphics",
                0x164e,
                wgpu::DeviceType::IntegratedGpu,
            ),
        ];
        let gl = [("AMD Radeon RX 7900 XT", 0, wgpu::DeviceType::Other)];

        // With explicit `GPUI_DEVICE_ID=0x744c`.
        let (selected, tried) = simulate_windows_selection(
            BackendForce::Auto,
            Some(0x744c),
            &dx12,
            &vulkan,
            &gl,
            |api, name| api == wgpu::Backend::Vulkan && name == "AMD Radeon RX 7900 XT",
        );
        assert_eq!(
            selected.unwrap(),
            (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried,
            vec![
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned()),
            ]
        );

        // Sans `GPUI_DEVICE_ID` (`None`, même PC hybride).
        let (selected_no_id, tried_no_id) = simulate_windows_selection(
            BackendForce::Auto,
            None,
            &dx12,
            &vulkan,
            &gl,
            |api, name| api == wgpu::Backend::Vulkan && name == "AMD Radeon RX 7900 XT",
        );
        assert_eq!(
            selected_no_id.unwrap(),
            (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried_no_id,
            vec![
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned()),
            ]
        );
    }

    /// Hybrid desktop (`BUBBLE_GPU_BACKEND=vulkan`, discrete RX 7900 XT fails on Vulkan and
    /// DX12). Ne pas descendre sur l'iGPU 485 Mio avant d'avoir tenté toutes les API sur la carte
    /// dédiée ; si tout échoue sur la dédiée, l'iGPU secondaire est tenté sans retester la dédiée.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn f11_1089_vulkan_failure_on_discrete_tries_other_apis_before_igpu_and_never_retries_discrete()
    {
        let dx12 = [
            ("AMD Radeon RX 7900 XT", 0x744c, 20_420 << 20, false),
            ("AMD Radeon(TM) Graphics", 0x164e, 485 << 20, false),
            ("Microsoft Basic Render Driver", 0x008c, 0, true),
        ];
        let vulkan = [
            (
                "AMD Radeon RX 7900 XT",
                0x744c,
                wgpu::DeviceType::DiscreteGpu,
            ),
            (
                "AMD Radeon(TM) Graphics",
                0x164e,
                wgpu::DeviceType::IntegratedGpu,
            ),
        ];
        let gl = [("AMD Radeon RX 7900 XT", 0, wgpu::DeviceType::Other)];

        // Si OpenGL sur la RX 7900 XT réussit, l'iGPU n'est jamais touché.
        let (selected_gl, tried_gl) = simulate_windows_selection(
            BackendForce::Vulkan,
            None,
            &dx12,
            &vulkan,
            &gl,
            |api, _| api == wgpu::Backend::Gl,
        );
        assert_eq!(
            selected_gl.unwrap(),
            (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried_gl,
            vec![
                (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned()),
            ]
        );

        // Si toutes les API échouent sur la RX 7900 XT, le repli essaie l'iGPU sans retester la 7900 XT.
        let (selected_igpu, tried_igpu) = simulate_windows_selection(
            BackendForce::Vulkan,
            None,
            &dx12,
            &vulkan,
            &gl,
            |api, name| api == wgpu::Backend::Dx12 && name == "AMD Radeon(TM) Graphics",
        );
        assert_eq!(
            selected_igpu.unwrap(),
            (wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned())
        );
        assert_eq!(
            tried_igpu,
            vec![
                (wgpu::Backend::Vulkan, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Vulkan, "AMD Radeon(TM) Graphics".to_owned()),
                (wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned()),
            ]
        );
    }

    /// BUBBLE: sur un PC à iGPU seul ou avec `GPUI_DEVICE_ID` visant l'iGPU, l'iGPU reste choisi
    /// dès la première passe DX12, sans jamais charger Vulkan ni OpenGL.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn igpu_only_and_explicit_igpu_filter_stay_on_first_dx12_pass() {
        let igpu_only_dx12 = [
            ("Intel(R) Iris(R) Xe Graphics", 0x9a49, 128 << 20, false),
            ("Microsoft Basic Render Driver", 0x008c, 0, true),
        ];
        let (selected, tried) = simulate_windows_selection(
            BackendForce::Auto,
            None,
            &igpu_only_dx12,
            &[],
            &[],
            |api, _| api == wgpu::Backend::Dx12,
        );
        assert_eq!(
            selected.unwrap(),
            (
                wgpu::Backend::Dx12,
                "Intel(R) Iris(R) Xe Graphics".to_owned()
            )
        );
        assert_eq!(
            tried,
            vec![(
                wgpu::Backend::Dx12,
                "Intel(R) Iris(R) Xe Graphics".to_owned()
            )]
        );

        let hybrid_dx12 = [
            ("AMD Radeon RX 7900 XT", 0x744c, 20_420 << 20, false),
            ("AMD Radeon(TM) Graphics", 0x164e, 485 << 20, false),
        ];
        let (forced, tried_forced) = simulate_windows_selection(
            BackendForce::Auto,
            Some(0x164e),
            &hybrid_dx12,
            &[],
            &[],
            |api, name| api == wgpu::Backend::Dx12 && name == "AMD Radeon(TM) Graphics",
        );
        assert_eq!(
            forced.unwrap(),
            (wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned())
        );
        assert_eq!(
            tried_forced,
            vec![(wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned())]
        );
    }

    /// BUBBLE: quand Vulkan ne liste que l'iGPU (`0x164e`) alors que `GPUI_DEVICE_ID=0x744c` cible
    /// la RX 7900 XT (ou qu'un GPU dédié a déjà été vu sur une passe précédente), l'iGPU reste
    /// reporté en `PreferredHardware` au lieu de basculer en `AllHardware` :
    /// - en mode `Vulkan` : passe à `DX12_PREFERRED` sur la RX 7900 XT ;
    /// - en mode `Auto` après échec DX12 sur la RX : passe à `GL_HARDWARE` sur la RX ;
    /// - en mode `Auto` sans `GPUI_DEVICE_ID` : `discrete_known` propagé depuis DX12 reporte aussi
    ///   l'iGPU dans Vulkan avant `GL_HARDWARE` ;
    /// - si `GPUI_DEVICE_ID` vise une carte absente partout, les passes secondaires prennent le relais.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn vulkan_listing_only_igpu_defers_igpu_until_preferred_gpu_tried_on_other_apis() {
        let dx12 = [
            ("AMD Radeon RX 7900 XT", 0x744c, 20_420 << 20, false),
            ("AMD Radeon(TM) Graphics", 0x164e, 485 << 20, false),
            ("Microsoft Basic Render Driver", 0x008c, 0, true),
        ];
        let vulkan_igpu_only = [(
            "AMD Radeon(TM) Graphics",
            0x164e,
            wgpu::DeviceType::IntegratedGpu,
        )];
        let gl = [("AMD Radeon RX 7900 XT", 0, wgpu::DeviceType::Other)];

        // 1. Mode Vulkan + GPUI_DEVICE_ID=0x744c : Vulkan ne voit que l'iGPU -> DX12 sur RX 7900 XT.
        let (selected_vk, tried_vk) = simulate_windows_selection(
            BackendForce::Vulkan,
            Some(0x744c),
            &dx12,
            &vulkan_igpu_only,
            &gl,
            |api, name| api == wgpu::Backend::Dx12 && name == "AMD Radeon RX 7900 XT",
        );
        assert_eq!(
            selected_vk.unwrap(),
            (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried_vk,
            vec![(wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned())]
        );

        // 2. Mode Auto + GPUI_DEVICE_ID=0x744c : DX12 échoue sur RX, Vulkan ne voit que l'iGPU -> GL sur RX.
        let (selected_auto, tried_auto) = simulate_windows_selection(
            BackendForce::Auto,
            Some(0x744c),
            &dx12,
            &vulkan_igpu_only,
            &gl,
            |api, name| api == wgpu::Backend::Gl && name == "AMD Radeon RX 7900 XT",
        );
        assert_eq!(
            selected_auto.unwrap(),
            (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried_auto,
            vec![
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned()),
            ]
        );

        // 3. Mode Auto sans GPUI_DEVICE_ID : DX12 voit le discret (échoue), Vulkan ne voit que
        // l'iGPU -> `discrete_known` reporte l'iGPU dans Vulkan et passe à GL sur la RX.
        let (selected_auto_noid, tried_auto_noid) = simulate_windows_selection(
            BackendForce::Auto,
            None,
            &dx12,
            &vulkan_igpu_only,
            &gl,
            |api, name| api == wgpu::Backend::Gl && name == "AMD Radeon RX 7900 XT",
        );
        assert_eq!(
            selected_auto_noid.unwrap(),
            (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned())
        );
        assert_eq!(
            tried_auto_noid,
            vec![
                (wgpu::Backend::Dx12, "AMD Radeon RX 7900 XT".to_owned()),
                (wgpu::Backend::Gl, "AMD Radeon RX 7900 XT".to_owned()),
            ]
        );

        // 4. Si `GPUI_DEVICE_ID` vise une carte retirée du PC et GL échoue, la passe secondaire
        // retombe bien sur l'iGPU plutôt que d'échouer sans fenêtre.
        let igpu_only_dx12 = [("AMD Radeon(TM) Graphics", 0x164e, 485 << 20, false)];
        let (selected_stale, tried_stale) = simulate_windows_selection(
            BackendForce::Auto,
            Some(0xdead),
            &igpu_only_dx12,
            &vulkan_igpu_only,
            &[],
            |api, name| api == wgpu::Backend::Dx12 && name == "AMD Radeon(TM) Graphics",
        );
        assert_eq!(
            selected_stale.unwrap(),
            (wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned())
        );
        assert_eq!(
            tried_stale,
            vec![(wgpu::Backend::Dx12, "AMD Radeon(TM) Graphics".to_owned())]
        );
    }
}
