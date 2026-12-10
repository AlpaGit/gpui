// BUBBLE: portées d'erreur de la frame et santé de la surface de la fenêtre.
use crate::error_scopes::ErrorScopes;
use crate::opacity_layer::{
    LayerRect, OpacityLayerParams, clipped_layer_rect, scaled_parent_bounds, shift_scene_into,
};
use crate::surface_health::{self, Repair, SurfaceHealth, SurfaceIncident};
use crate::surface_target::PresentationSurface;
#[cfg(not(target_family = "wasm"))]
use crate::surface_target::SurfaceTarget;
use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use collections::FxHashMap;
use gpui::{
    AtlasTextureId, Background, Bounds, DevicePixels, ExternalTextureId, GpuSpecs, Path, Point,
    PolychromeSprite, PrimitiveBatch, ScaledPixels, Scene, Size, get_gamma_correction_ratios,
};
// BUBBLE: table des clips arrondis hérités.
use gpui::RoundedClip;
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// BUBBLE: taille d'une entrée de la table des clips arrondis (`RoundedClip` de
/// `shaders.wgsl`), écrite telle quelle depuis `Scene::rounded_clips`.
const ROUNDED_CLIP_SIZE: u64 = std::mem::size_of::<RoundedClip>() as u64;

/// BUBBLE: entrées du tableau uniforme de la transmission WebGL2 (`WEBGL_ROUNDED_CLIPS` de
/// `shaders_webgl.wgsl`) : 256 x 48 = 12 288 octets, sous les 16 Kio qu'un tampon uniforme
/// garantit (`max_uniform_buffer_binding_size` de `downlevel_webgl2_defaults`).
const WEBGL_ROUNDED_CLIPS: u64 = 256;

/// BUBBLE: capacité de départ du tampon de stockage de la table, en entrées ; il double
/// ensuite (`grow_rounded_clips`).
const INITIAL_ROUNDED_CLIPS: u64 = 256;

/// Shader variant for backends with storage buffer support: the shared shader
/// logic plus the storage-buffer instance transport.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for WebGL2, which has no storage buffers: the shared shader
/// logic plus the texture-based instance transport.
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, which WebGL2 lacks, so
/// this variant only ever runs with the storage-buffer transport. The `enable`
/// directive must precede all declarations.
const SUBPIXEL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

/// BUBBLE: les shaders que compilent les pipelines, pour la clé du cache disque
/// (`pipeline_cache`) : un shader changé invalide le cache.
#[cfg(not(target_family = "wasm"))]
pub(crate) const SHADER_SOURCES: [&str; 3] =
    [STORAGE_BUFFER_SHADERS, WEBGL_SHADERS, SUBPIXEL_SHADERS];

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathSprite {
    bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathRasterizationVertex {
    xy_position: Point<ScaledPixels>,
    st_position: Point<f32>,
    color: Background,
    bounds: Bounds<ScaledPixels>,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

/// BUBBLE: corps de la fermeture `create_pipeline` de `create_pipelines`, sorti pour que les fils
/// de préchauffage l'appellent (`PipelineFactory`). `cache` : cache des pipelines du device
/// gardé sur le disque (Vulkan seulement, `pipeline_cache`).
#[allow(clippy::too_many_arguments)]
fn create_render_pipeline(
    device: &wgpu::Device,
    name: &str,
    vs_entry: &str,
    fs_entry: &str,
    globals_layout: &wgpu::BindGroupLayout,
    data_layout: &wgpu::BindGroupLayout,
    texture_layout: Option<&wgpu::BindGroupLayout>,
    topology: wgpu::PrimitiveTopology,
    color_targets: &[Option<wgpu::ColorTargetState>],
    sample_count: u32,
    module: &wgpu::ShaderModule,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
    bind_group_layouts.extend(texture_layout.map(Some));
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{name}_layout")),
        bind_group_layouts: &bind_group_layouts,
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: color_targets,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

/// BUBBLE: les pipelines de rendu d'une fenêtre ; la valeur est l'indice de sa case
/// (`LazySet`). Le pipeline `surfaces` de l'amont (images CoreVideo de macOS) n'est plus créé :
/// rien ne le dessinait, les textures du jeu passent par `poly_sprites` (`external.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipelineKind {
    Quads,
    Shadows,
    PathRasterization,
    Paths,
    Underlines,
    MonoSprites,
    SubpixelSprites,
    PolySprites,
    /// Images teintées ou transformées, à part pour que `poly_sprites` reste celui de l'amont.
    PolyEffectSprites,
    /// Composition d'un calque d'opacité de groupe.
    OpacityLayer,
}

impl PipelineKind {
    /// Dans l'ordre des valeurs : `ALL[kind as usize] == kind`.
    const ALL: [Self; 10] = [
        Self::Quads,
        Self::Shadows,
        Self::PathRasterization,
        Self::Paths,
        Self::Underlines,
        Self::MonoSprites,
        Self::SubpixelSprites,
        Self::PolySprites,
        Self::PolyEffectSprites,
        Self::OpacityLayer,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Quads => "quads",
            Self::Shadows => "shadows",
            Self::PathRasterization => "path_rasterization",
            Self::Paths => "paths",
            Self::Underlines => "underlines",
            Self::MonoSprites => "mono_sprites",
            Self::SubpixelSprites => "subpixel_sprites",
            Self::PolySprites => "poly_sprites",
            Self::PolyEffectSprites => "poly_effect_sprites",
            Self::OpacityLayer => "opacity_layer",
        }
    }
}

/// BUBBLE: ordre du préchauffage : ce que dessine presque chaque première image (fonds et
/// bordures, texte, images), puis le reste. Sans mélange à deux sources, pas de texte
/// sous-pixel : sa case reste vide.
const PREWARM: [usize; 9] = [
    PipelineKind::Quads as usize,
    PipelineKind::MonoSprites as usize,
    PipelineKind::PolySprites as usize,
    PipelineKind::Shadows as usize,
    PipelineKind::Underlines as usize,
    PipelineKind::PolyEffectSprites as usize,
    PipelineKind::OpacityLayer as usize,
    PipelineKind::Paths as usize,
    PipelineKind::PathRasterization as usize,
];
const PREWARM_SUBPIXEL: [usize; 10] = [
    PipelineKind::Quads as usize,
    PipelineKind::SubpixelSprites as usize,
    PipelineKind::MonoSprites as usize,
    PipelineKind::PolySprites as usize,
    PipelineKind::Shadows as usize,
    PipelineKind::Underlines as usize,
    PipelineKind::PolyEffectSprites as usize,
    PipelineKind::OpacityLayer as usize,
    PipelineKind::Paths as usize,
    PipelineKind::PathRasterization as usize,
];

/// BUBBLE: au plus ce nombre de fils de préchauffage par fenêtre, en plus du fil de l'UI qui
/// compile lui-même ce qu'il demande avant eux. Avec trois fils sur une RTX 4070 Ti SUPER (28/11),
/// les dix pipelines sont prêts en 110 à 270 ms en lancement seul, avant la première image, sans
/// rien attendre ni compiler sur le fil de l'UI ; huit comptes lancés ensemble : 430 ms au plus,
/// le fil de l'UI en compilant parfois un lui-même (50 à 70 ms), sans jamais attendre.
#[cfg(not(target_family = "wasm"))]
const PREWARM_THREADS: usize = 3;

/// BUBBLE: de quoi créer chaque pipeline d'une fenêtre, sur n'importe quel fil (`LazySet`). Les
/// poignées wgpu sont des compteurs partagés : les garder ici ne copie aucun objet du GPU.
struct PipelineFactory {
    device: wgpu::Device,
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    opacity_layer: wgpu::BindGroupLayout,
    shader_source: &'static str,
    /// Créé par le premier pipeline qui le demande, sur son fil : l'analyse et la validation
    /// du WGSL ne passent plus sur le fil de l'UI.
    module: std::sync::OnceLock<wgpu::ShaderModule>,
    /// Le device a le mélange à deux sources : texte sous-pixel.
    subpixel: bool,
    subpixel_module: std::sync::OnceLock<wgpu::ShaderModule>,
    surface_format: wgpu::TextureFormat,
    blend_mode: wgpu::BlendState,
    path_sample_count: u32,
    disk_cache: crate::wgpu_context::DiskPipelineCacheHandle,
}

impl PipelineFactory {
    #[cfg(not(target_family = "wasm"))]
    fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.disk_cache
            .as_deref()
            .map(crate::pipeline_cache::DiskPipelineCache::cache)
    }

    #[cfg(target_family = "wasm")]
    fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.disk_cache.map(|never| match never {})
    }

    fn module(&self) -> &wgpu::ShaderModule {
        self.module.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpui_shaders"),
                    source: wgpu::ShaderSource::Wgsl(self.shader_source.into()),
                })
        })
    }

    fn subpixel_module(&self) -> &wgpu::ShaderModule {
        self.subpixel_module.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpui_subpixel_shaders"),
                    source: wgpu::ShaderSource::Wgsl(SUBPIXEL_SHADERS.into()),
                })
        })
    }

    /// Cible de couleur au mélange de la fenêtre, ou à `blend` (prémultiplié des chemins et
    /// des calques).
    fn target(&self, blend: Option<wgpu::BlendState>) -> [Option<wgpu::ColorTargetState>; 1] {
        [Some(wgpu::ColorTargetState {
            format: self.surface_format,
            blend: Some(blend.unwrap_or(self.blend_mode)),
            write_mask: wgpu::ColorWrites::ALL,
        })]
    }

    fn create(&self, kind: PipelineKind) -> wgpu::RenderPipeline {
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let premultiplied = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let texture = Some(&self.texture);
        let cache = self.cache();
        let instanced = |vs: &str, fs: &str, texture, targets: &[_], samples, module| {
            create_render_pipeline(
                &self.device,
                kind.name(),
                vs,
                fs,
                &self.globals,
                &self.instances,
                texture,
                strip,
                targets,
                samples,
                module,
                cache,
            )
        };
        match kind {
            PipelineKind::Quads => instanced(
                "vs_quad",
                "fs_quad",
                None,
                &self.target(None),
                1,
                self.module(),
            ),
            PipelineKind::Shadows => instanced(
                "vs_shadow",
                "fs_shadow",
                None,
                &self.target(None),
                1,
                self.module(),
            ),
            PipelineKind::PathRasterization => create_render_pipeline(
                &self.device,
                kind.name(),
                "vs_path_rasterization",
                "fs_path_rasterization",
                &self.globals,
                &self.instances,
                None,
                wgpu::PrimitiveTopology::TriangleList,
                &self.target(premultiplied),
                self.path_sample_count,
                self.module(),
                cache,
            ),
            PipelineKind::Paths => instanced(
                "vs_path",
                "fs_path",
                texture,
                &self.target(premultiplied),
                1,
                self.module(),
            ),
            PipelineKind::Underlines => instanced(
                "vs_underline",
                "fs_underline",
                None,
                &self.target(None),
                1,
                self.module(),
            ),
            PipelineKind::MonoSprites => instanced(
                "vs_mono_sprite",
                "fs_mono_sprite",
                texture,
                &self.target(None),
                1,
                self.module(),
            ),
            PipelineKind::SubpixelSprites => {
                let subpixel_blend = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Src1,
                        dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                instanced(
                    "vs_subpixel_sprite",
                    "fs_subpixel_sprite",
                    texture,
                    &[Some(wgpu::ColorTargetState {
                        format: self.surface_format,
                        blend: Some(subpixel_blend),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                    1,
                    self.subpixel_module(),
                )
            }
            PipelineKind::PolySprites => instanced(
                "vs_poly_sprite",
                "fs_poly_sprite",
                texture,
                &self.target(None),
                1,
                self.module(),
            ),
            PipelineKind::PolyEffectSprites => instanced(
                "vs_poly_effect_sprite",
                "fs_poly_effect_sprite",
                texture,
                &self.target(None),
                1,
                self.module(),
            ),
            // Toujours en alpha prémultiplié : la texture du calque porte des pixels
            // prémultipliés, quels que soient le mode alpha de la fenêtre et l'imbrication.
            PipelineKind::OpacityLayer => create_render_pipeline(
                &self.device,
                kind.name(),
                "vs_opacity_layer",
                "fs_opacity_layer",
                &self.globals,
                &self.opacity_layer,
                texture,
                strip,
                &self.target(premultiplied),
                1,
                self.module(),
                cache,
            ),
        }
    }
}

impl crate::lazy_pipelines::Compile for PipelineFactory {
    type Output = wgpu::RenderPipeline;

    fn name(&self, index: usize) -> &'static str {
        PipelineKind::ALL[index].name()
    }

    /// Ses erreurs restent les siennes : sur un fil de préchauffage, rien ne les attendrait ;
    /// dans une frame, elles ne sont pas celles de la frame.
    fn compile(&self, index: usize) -> wgpu::RenderPipeline {
        let kind = PipelineKind::ALL[index];
        let scopes = ErrorScopes::push(&self.device);
        let pipeline = self.create(kind);
        if let Some(error) = scopes.pop() {
            log::error!("pipeline GPU {} refusé : {error}", kind.name());
        }
        pipeline
    }
}

/// BUBBLE: les pipelines d'une fenêtre, créés à la demande et préchauffés hors du fil de l'UI
/// (`lazy_pipelines`).
struct WgpuPipelines {
    set: crate::lazy_pipelines::LazySet<PipelineFactory>,
}

impl WgpuPipelines {
    fn get(&self, kind: PipelineKind) -> &wgpu::RenderPipeline {
        self.set.get(kind as usize)
    }

    /// Texte sous-pixel, ou monochrome sans mélange à deux sources.
    fn subpixel_sprites(&self) -> &wgpu::RenderPipeline {
        if self.set.source().subpixel {
            self.get(PipelineKind::SubpixelSprites)
        } else {
            self.get(PipelineKind::MonoSprites)
        }
    }

    fn disk_cache(&self) -> crate::wgpu_context::DiskPipelineCacheHandle {
        #[cfg(not(target_family = "wasm"))]
        return self.set.source().disk_cache.as_ref().map(Arc::clone);
        #[cfg(target_family = "wasm")]
        self.set.source().disk_cache
    }

    fn order(&self) -> &'static [usize] {
        if self.set.source().subpixel {
            &PREWARM_SUBPIXEL
        } else {
            &PREWARM
        }
    }

    /// Compile ici tout ce que le préchauffage compilerait.
    fn compile_all(&self) {
        self.set.compile_all(self.order());
    }

    /// Préchauffe sur des fils à part ; en OpenGL (un seul contexte sous verrou dans wgpu-hal,
    /// KNOWLEDGE « Repli OpenGL : un seul contexte ») et dans le navigateur, compile tout ici,
    /// comme l'amont. Une fois tout prêt, enregistre le cache des pipelines du device.
    fn prewarm(&self) {
        #[cfg(target_family = "wasm")]
        self.compile_all();
        #[cfg(not(target_family = "wasm"))]
        {
            let device = &self.set.source().device;
            if crate::pipelines_on_context_thread(device.adapter_info().backend) {
                self.compile_all();
                return;
            }
            let threads = std::thread::available_parallelism()
                .map_or(1, |cores| cores.get().saturating_sub(1))
                .clamp(1, PREWARM_THREADS);
            // `Arc` : le dernier fil de préchauffage l'enregistre, hors du fil de l'UI ; sans
            // fil lancé, `prewarm` compile tout ici et l'enregistre aussi.
            let disk_cache = self.disk_cache();
            let order = self.order();
            self.set.prewarm(order, threads, move |report| {
                log::info!(
                    "pipelines GPU : {} prêts en {:.1} ms sur {} fils ; fil de l'UI : {} \
                     compilés ({:.1} ms), {:.1} ms d'attente",
                    order.len(),
                    report.elapsed.as_secs_f64() * 1000.,
                    report.threads,
                    report.caller_compiled,
                    report.caller_compile_ms,
                    report.caller_wait_ms,
                );
                if let Some(disk_cache) = disk_cache {
                    disk_cache.save_if_grown();
                }
            });
        }
    }
}

/// One frame allocation of instance data, ready to bind.
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the WebGL texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    /// BUBBLE: écrit seulement quand la scène a des images teintées ou transformées : une
    /// scène sans elles ne paie ni groupe de liaison ni place dans le tampon des instances.
    polychrome_effect_sprites: Option<InstanceBinding>,
    /// BUBBLE: une instance de sprite polychrome par surface (textures du moteur de jeu).
    external_surfaces: InstanceBinding,
}

/// BUBBLE: ce que la dernière scène rendue a laissé au GPU, pour la rendre de nouveau sans rien
/// renvoyer. Une présentation seule (`Window::request_present` : la carte du jeu 60 fois par
/// seconde, un portrait animé 25 fois) rend la même scène, donc les mêmes octets aux mêmes
/// places : les réécrire et refaire un groupe de liaison par sorte de primitive ne changeait rien
/// à l'image.
struct KeptScene {
    /// `Scene::generation` de la scène écrite, jamais 0.
    generation: u64,
    bindings: InstanceBindings,
    /// Fin de ses instances dans le tampon : les chemins, réécrits à chaque rendu, vont après.
    instances_end: u64,
    // BUBBLE: ces liaisons et les clips restent valides tant que les ressources de calque
    // et les globales de rendu ne changent pas.
    layers: Vec<Option<PreparedOpacityLayer>>,
    opacity_revision: u64,
    /// BUBBLE: les instances de surface contiennent des tailles de tuiles calculées.
    surface_geometry_revision: u64,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    /// BUBBLE: uniforme dynamique `OpacityLayerParams` pour les calques d'opacité.
    opacity_layer: wgpu::BindGroupLayout,
}

/// BUBBLE: texture hors écran et globales d'une profondeur de calque d'opacité. Réutilisée
/// pendant tout un fondu, puis lâchée dès qu'une frame n'a plus de calque d'opacité.
struct OpacityScratch {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    texture_bind_group: wgpu::BindGroup,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    path_globals_bind_group: wgpu::BindGroup,
    rounded_clips_generation: u64,
    written_globals: Option<(GlobalParams, GlobalParams, GammaParams)>,
    path_intermediate: Option<(wgpu::Texture, wgpu::TextureView)>,
    path_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
}

/// BUBBLE: tampon uniforme à décalage dynamique portant les `OpacityLayerParams` d'une frame.
struct OpacityParamsPool {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: usize,
}

/// BUBBLE: sous-scène d'un calque d'opacité préparée avant l'encodage de la frame.
struct PreparedOpacityLayer {
    parent_bounds: [f32; 4],
    width: u32,
    height: u32,
    opacity: f32,
    params_offset: u32,
    bindings: InstanceBindings,
    shifted_paths: Vec<Path<ScaledPixels>>,
    children: Vec<Option<PreparedOpacityLayer>>,
}

/// BUBBLE: cible d'une passe de rendu : la texture finale ou une texture de calque d'opacité.
/// `Copy` : une référence ou un indice, pour ouvrir et fermer les passes sans emprunter `self`.
#[derive(Clone, Copy)]
enum RenderTarget<'a> {
    Main(&'a wgpu::TextureView),
    Scratch(usize),
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // WebGL2 has no storage buffers. A uint texture keeps the records available to both shader
    // stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    /// BUBBLE: cache des groupes de liaison des surfaces externes (carte du jeu, aperçus),
    /// invalidé par `view_generation` et recréé à neuf avec `WgpuResources` à chaque perte du
    /// device : évite un `create_bind_group` à chaque image.
    external_surface_bind_groups: FxHashMap<ExternalTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    /// BUBBLE: table des clips arrondis hérités, liée dans les deux groupes des globales.
    rounded_clips_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    path_globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    path_intermediate_texture: Option<wgpu::Texture>,
    path_intermediate_view: Option<wgpu::TextureView>,
    path_msaa_texture: Option<wgpu::Texture>,
    path_msaa_view: Option<wgpu::TextureView>,
    /// BUBBLE: textures hors écran des calques d'opacité, indexées par profondeur ; vides au repos.
    opacity_scratches: Vec<OpacityScratch>,
    /// BUBBLE: tampon uniforme dynamique des `OpacityLayerParams` ; `None` au repos.
    opacity_params: Option<OpacityParamsPool>,
    // BUBBLE: change quand la surface ou une frame sans calque libère ces ressources.
    opacity_revision: u64,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

impl WgpuResources {
    fn invalidate_intermediate_textures(&mut self) {
        self.clear_path_resources();
        self.clear_opacity_resources();
    }

    /// BUBBLE: libère les textures intermédiaires des chemins (et leur MSAA 4x : 41,5 Mio en
    /// 1080p, 166 Mio en 4K) dès qu'une frame n'en dessine plus. Recréées à la demande par
    /// `ensure_intermediate_textures` dès qu'un chemin revient.
    fn clear_path_resources(&mut self) {
        if let Some(texture) = self.path_intermediate_texture.take() {
            texture.destroy();
        }
        self.path_intermediate_view = None;
        if let Some(texture) = self.path_msaa_texture.take() {
            texture.destroy();
        }
        self.path_msaa_view = None;
    }

    /// BUBBLE: libère les textures et le tampon uniforme des calques d'opacité dès que la scène
    /// n'en dessine plus (0 octet de VRAM au repos).
    fn clear_opacity_resources(&mut self) {
        if !self.opacity_scratches.is_empty() || self.opacity_params.is_some() {
            self.opacity_revision = self.opacity_revision.wrapping_add(1);
        }
        for scratch in self.opacity_scratches.drain(..) {
            scratch.texture.destroy();
            scratch.globals_buffer.destroy();
            if let Some((texture, _)) = scratch.path_intermediate {
                texture.destroy();
            }
            if let Some((texture, _)) = scratch.path_msaa {
                texture.destroy();
            }
        }
        if let Some(pool) = self.opacity_params.take() {
            pool.buffer.destroy();
        }
    }
}

// BUBBLE: visible du crate, pour `RendererState` et l'autorité de récupération (`recovery.rs`).
pub(crate) struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Arc<WgpuAtlas>,
    uniform_alignment: u64,
    path_globals_offset: u64,
    gamma_offset: u64,
    /// BUBBLE: capacité de `rounded_clips_buffer`, en entrées.
    rounded_clips_capacity: u64,
    /// BUBBLE: génération de `rounded_clips_buffer`, incrémentée à chaque agrandissement pour
    /// refaire les groupes de liaison des `OpacityScratch`.
    rounded_clips_generation: u64,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    uses_webgl_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    adapter_info: wgpu::AdapterInfo,
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    /// BUBBLE: sprites des textures du jeu, réécrits à chaque frame dans ce tableau gardé
    /// d'une frame à l'autre, pour ne pas allouer à chaque frame.
    external_sprites: Vec<PolychromeSprite>,
    /// BUBBLE: scène temporaire réutilisée pour décaler les primitives d'un calque d'opacité
    /// avant l'écriture de ses instances (évite toute allocation par frame).
    scratch_scene: Scene,
    /// BUBBLE: table des clips arrondis concaténée entre la scène principale et ses calques
    /// d'opacité, gardée d'une frame à l'autre pour éviter toute allocation.
    combined_rounded_clips: Vec<RoundedClip>,
    /// BUBBLE: identifiants de pages d'atlas et de surfaces externes actifs pour la frame
    /// courante, vidés avec `clear()` et réutilisés d'une frame à l'autre sans allocation.
    active_atlas_textures: Vec<AtlasTextureId>,
    active_external_textures: Vec<ExternalTextureId>,
    /// BUBBLE: la dernière scène rendue, tant que ses instances sont au GPU (`KeptScene`).
    kept_scene: Option<KeptScene>,
    /// BUBBLE: les derniers paramètres écrits dans `globals_buffer`, pour ne les renvoyer que
    /// s'ils changent (taille de la cible, alpha, gamma) : ils sont les mêmes d'une image à
    /// l'autre tant que la fenêtre garde sa taille.
    written_globals: Option<(GlobalParams, GlobalParams, GammaParams)>,
    /// BUBBLE: temps GPU de l'interface pour le relevé de scène ; aucun sans horodatage.
    gpu_clock: Option<crate::GpuClock>,
}

/// BUBBLE: vrai si la surface wgpu-hal du `backend` essayé ou actif porte une swapchain après
/// `Surface::configure` (Direct3D 12 par `Surface::swap_chain`, Vulkan natif par
/// `Surface::raw_native_swapchain`). Borné à `backend` : une instance à plusieurs backends
/// configurée en OpenGL n'interroge pas sa surface Vulkan restée vide. OpenGL (ANGLE), Metal et le
/// web n'ont pas d'accesseur équivalent : vrai, et la garde repose sur le seul drapeau de perte
/// loss. Prevents panicking with `Surface is not configured for
/// presentation` après un refus Direct3D 12 puis Vulkan sur Radeon RX 7600).
pub(crate) fn surface_has_swapchain(surface: &wgpu::Surface<'_>, backend: wgpu::Backend) -> bool {
    match backend {
        #[cfg(target_os = "windows")]
        wgpu::Backend::Dx12 => {
            // SAFETY: lecture de la surface de wgpu-hal sur le fil qui vient de la configurer ;
            // la poignée de swapchain rendue est lâchée aussitôt.
            unsafe { surface.as_hal::<wgpu::hal::api::Dx12>() }
                .is_some_and(|surface| surface.swap_chain().is_some())
        }
        #[cfg(any(target_os = "windows", target_os = "linux", target_os = "freebsd"))]
        wgpu::Backend::Vulkan => {
            // SAFETY: lecture de la surface de wgpu-hal sur le fil qui vient de la configurer ;
            // `raw_native_swapchain` ne rend qu'une poignée copiée.
            unsafe { surface.as_hal::<wgpu::hal::api::Vulkan>() }
                .is_some_and(|surface| surface.raw_native_swapchain().is_some())
        }
        _ => {
            let _ = surface;
            true
        }
    }
}

/// BUBBLE: `Surface::configure` de wgpu ne dit pas s'il a réussi (lu à la révision `cddb2f5`).
/// Une erreur de device perdu n'atteint aucune portée (`wgpu-core/src/error.rs`, « will be
/// surfaced via callback ») et laisse une surface neuve sans configuration, sur laquelle
/// `get_current_texture` panique (`handle_error_fatal`, `wgpu/src/backend/wgpu_core.rs`).
///
/// Deux gardes. Sur tout backend, le drapeau de perte du device : il couvre une perte vue par
/// ce fil et ne panique jamais. Il laisse une course étroite quand un autre fil voit la perte
/// (le jeu envoie ses cartes au GPU hors du fil de l'UI) : wgpu invalide le device, puis
/// appelle le rappel qui pose le drapeau. Sous Direct3D 12 et Vulkan natif, la swapchain de
/// wgpu-hal ferme cette course ([`surface_has_swapchain`], borné au backend actif) : `configure`
/// la pose en dernier, donc sans elle la surface n'est pas configurée.
///
/// OpenGL, Metal et le web n'ont que le drapeau : la course y reste ouverte. À fermer au portage
/// de chaque backend avec l'état de sa surface wgpu-hal, et à relire à chaque changement de
/// wgpu revision.
fn surface_took_configuration(
    surface: &wgpu::Surface<'_>,
    backend: wgpu::Backend,
    errors: &DeviceErrorState,
) -> bool {
    !errors.device_lost() && surface_has_swapchain(surface, backend)
}

/// BUBBLE: le mode de présentation d'une surface : celui demandé s'il est offert. Sous OpenGL,
/// qui n'offre que `Fifo` et `Immediate`, et sous Vulkan pour Windows quand le pilote n'offre
/// pas `Mailbox`, `Mailbox` devient `Immediate`, qui présente sans attendre le vblank comme lui
/// (le fil vsync de la plateforme cadence déjà les frames ; la composition de Windows ne laisse
/// pas déchirer une fenêtre) : sous `Fifo`, chaque fenêtre attendrait son vblank à la
/// présentation, et neuf fenêtres dessinées l'une après l'autre en attendraient neuf par image.
/// `Fifo` sinon.
fn present_mode(
    preferred: Option<wgpu::PresentMode>,
    offered: &[wgpu::PresentMode],
    backend: wgpu::Backend,
) -> wgpu::PresentMode {
    match preferred {
        Some(mode) if offered.contains(&mode) => mode,
        Some(wgpu::PresentMode::Mailbox)
            if (backend == wgpu::Backend::Gl
                || (cfg!(target_os = "windows") && backend == wgpu::Backend::Vulkan))
                && offered.contains(&wgpu::PresentMode::Immediate) =>
        {
            wgpu::PresentMode::Immediate
        }
        _ => wgpu::PresentMode::Fifo,
    }
}

/// BUBBLE: le contexte de la première fenêtre et sa surface (une surface appartient à son
/// instance : chaque essai a les deux siennes). Sous Windows, les passes de
/// `WgpuContext::native_passes` dans l'ordre (Direct3D 12 matériel, Vulkan matériel, ANGLE
/// sur Direct3D 11, WARP). Un poste dont Direct3D 12 marche ne crée qu'une instance.
/// Ailleurs, la sélection de l'amont. Une fois par processus, à l'ouverture
/// de la première fenêtre.
#[cfg(not(target_family = "wasm"))]
fn first_context<W>(
    window: &W,
    target: &SurfaceTarget,
    config: &WgpuSurfaceConfig,
    compositor_gpu: Option<CompositorGpuHint>,
) -> anyhow::Result<(WgpuContext, PresentationSurface)>
where
    W: HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
{
    #[cfg(target_os = "windows")]
    {
        crate::wgpu_context::run_native_passes(
            WgpuContext::native_passes(),
            WgpuContext::uses_dxc,
            WgpuContext::fall_back_to_fxc,
            |pass, discrete_known| {
                // Le descripteur wgpu possède l'affichage pendant toute la vie de l'instance.
                let instance = WgpuContext::instance_for(pass.api, Box::new(window.clone()))
                    .map_err(|error| crate::wgpu_context::PassFailure {
                        error,
                        deferred_secondary: false,
                        saw_discrete: false,
                    })?;
                let surface =
                    target
                        .create(&instance)
                        .map_err(|error| crate::wgpu_context::PassFailure {
                            error,
                            deferred_secondary: false,
                            saw_discrete: false,
                        })?;
                let context = WgpuContext::new_for_pass(
                    instance,
                    &surface,
                    config,
                    compositor_gpu,
                    pass,
                    discrete_known,
                )?;
                Ok((context, surface))
            },
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let instance = WgpuContext::instance(Some(Box::new(window.clone())));
        let surface = target.create(&instance)?;
        let context = WgpuContext::new(instance, &surface, config, compositor_gpu)?;
        Ok((context, surface))
    }
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
// BUBBLE: visible du crate : l'autorité de récupération le vide à la perte du device.
pub(crate) enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: PresentationSurface,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

/// BUBBLE: ce qu'un renderer partage avec l'autorité de récupération (`recovery`). Elle vide
/// `state` à la perte du device, que la fenêtre dessine ou non : une fenêtre minimisée ou
/// cachée, qui ne passe jamais par `draw`, retenait sinon l'ancien device, et sous Direct3D 12
/// la carte ne rend alors aucun device. `Rc` et cellules : tout se passe sur le fil de l'UI.
/// Dans le navigateur, sans récupération, personne ne lit les compteurs.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) struct RendererShare {
    pub(crate) state: RefCell<RendererState>,
    /// Génération du device des ressources de `state` ; zéro sans ressources.
    pub(crate) generation: Cell<u64>,
    /// Frames présentées depuis que `state` a ces ressources.
    pub(crate) presented: Cell<u64>,
}

/// BUBBLE: où en est un renderer par rapport au device en service.
#[cfg(not(target_family = "wasm"))]
enum DeviceSync {
    /// Ses ressources sont à la génération en service : la frame se dessine.
    Current,
    /// Ses ressources viennent d'être refaites, atlas vide compris : la frame en main, peinte
    /// avec les anciennes tuiles, est à redessiner en entier.
    Rebuilt,
    /// Pas de device en service, ou ses ressources ne sont pas prêtes : pas de frame.
    Waiting,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    /// BUBBLE: l'état de l'amont (`state`), partagé avec l'autorité de récupération.
    share: Rc<RendererShare>,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Arc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    device_errors: Arc<DeviceErrorState>,
    needs_redraw: bool,
    /// BUBBLE: `destroy` est passé (fenêtre fermée) : les ressources ne se refont plus
    /// (unused on WASM).
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    destroyed: bool,
    /// BUBBLE: incidents de la surface de cette fenêtre, à la place du compteur d'erreurs du
    /// device partagé de l'amont (`failed_frame_count`, panique à dix) : `surface_health.rs`.
    health: SurfaceHealth,
    /// BUBBLE: la surface a été lâchée pour être recréée et sa création a échoué : nouvel
    /// essai au prochain dessin.
    surface_missing: bool,
    /// BUBBLE: fenêtre de la surface, pour la recréer (surface perdue, reconstruction). `None`
    /// dans le navigateur, où la surface vient d'un canvas : elle s'y reconfigure seulement
    /// (unused on WASM).
    #[cfg(not(target_family = "wasm"))]
    target: Option<SurfaceTarget>,
}

impl WgpuRenderer {
    // BUBBLE: l'état est partagé (`RendererShare`) : ces accès rendent des gardes.
    fn core(&self) -> Option<Ref<'_, WgpuRendererCore>> {
        Ref::filter_map(self.share.state.borrow(), |state| match state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        })
        .ok()
    }

    fn core_mut(&self) -> Option<RefMut<'_, WgpuRendererCore>> {
        RefMut::filter_map(self.share.state.borrow_mut(), |state| match state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        })
        .ok()
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let target = SurfaceTarget::Window(window.window_handle()?.as_raw());
        Self::new_with_target(gpu_context, window, config, compositor_gpu, target)
    }

    /// BUBBLE: creates a transparent composition surface for a Win32 window. The native window must
    /// remain valid until the renderer is destroyed, as for `new`.
    #[cfg(windows)]
    pub fn new_composition<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let target = SurfaceTarget::composition(window.window_handle()?.as_raw())?;
        Self::new_with_target(gpu_context, window, config, None, target)
    }

    /// BUBBLE: creates a renderer that presents into the `CAMetalLayer` of a macOS view.
    /// `display` only provides the AppKit display handle, also to the recovery thread.
    ///
    /// # Safety
    /// `layer` must point to a `CAMetalLayer` that stays alive until the renderer is destroyed.
    #[cfg(target_os = "macos")]
    pub unsafe fn new_from_layer<W>(
        gpu_context: GpuContext,
        display: &W,
        layer: std::ptr::NonNull<std::ffi::c_void>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self>
    where
        W: HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let target = SurfaceTarget::CoreAnimationLayer(layer);
        Self::new_with_target(gpu_context, display, config, None, target)
    }

    #[cfg(not(target_family = "wasm"))]
    fn new_with_target<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        target: SurfaceTarget,
    ) -> anyhow::Result<Self>
    where
        W: HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        // BUBBLE: pendant une récupération, le contexte partagé est vide : en créer un ici
        // doublerait le device que cherche le fil de récupération. La fenêtre se rouvre après.
        crate::recovery::pump();
        anyhow::ensure!(
            !crate::recovery::recovering(),
            "GPU device is being recovered, open the window again in a moment"
        );

        // The surface must be created with the same instance that will be used for
        // adapter selection, otherwise wgpu will panic. BUBBLE: la première fenêtre choisit
        // l'instance avec le device (`first_context`) ; les suivantes prennent celle du contexte.
        // Une surface de composition n'existe qu'en Direct3D 12 : sous Vulkan ou OpenGL, sa
        // création échoue (`BackendNotEnabled`) et l'appelant passe aux alertes du système.
        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = ctx_ref.is_none();
        let (context, surface) = match ctx_ref.as_mut() {
            Some(context) => {
                let surface = target.create(&context.instance)?;
                context.check_compatible_with_surface(&surface)?;
                (context, surface)
            }
            None => {
                let (created, surface) = first_context(window, &target, &config, compositor_gpu)?;
                (ctx_ref.insert(created), surface)
            }
        };

        let atlas = Arc::new(WgpuAtlas::from_context(context));
        // BUBBLE: le premier device de ce contexte s'annonce au jeu plus bas, hors de l'emprunt
        // du contexte partagé. Une poignée de plus sur les mêmes objets.
        let first_device = surface_configured.then(|| context.clone());

        #[cfg(windows)]
        let composition = matches!(target, SurfaceTarget::Composition(_));
        let renderer = Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
            Some(target),
        )?;
        drop(ctx_ref);
        #[cfg(windows)]
        let mut renderer = renderer;
        #[cfg(windows)]
        if composition {
            let configured = renderer.configure_composition();
            if configured.is_err() && surface_configured {
                // Le premier renderer a échoué avant l'annonce du device. Un autre
                // ouvrant doit recréer le contexte et l'annoncer à son tour.
                gpu_context.borrow_mut().take();
            }
            configured?;
        }
        // BUBBLE: inscription auprès de l'autorité de récupération, qui videra ce renderer et
        // son atlas à la perte du device. La fenêtre lui sert aussi de poignée d'affichage pour
        // les instances du fil de récupération : une copie de la poignée par essai.
        let display = window.clone();
        crate::recovery::attach(
            &gpu_context,
            Arc::new(move || -> Box<dyn wgpu::wgt::WgpuHasDisplayHandle> {
                Box::new(display.clone())
            }),
            &renderer.share,
            &renderer.atlas,
            PipelineRecipe {
                format: renderer.surface_config.format,
                alpha_mode: renderer.surface_config.alpha_mode,
            },
        );
        // BUBBLE: annonce du premier device au jeu, une fois le contexte relâché et le renderer
        // inscrit. `WgpuContext::new` l'annonçait sous l'emprunt, et deux fois quand FXC
        // remplace DXC.
        if let Some(context) = first_device {
            context.publish();
        }
        Ok(renderer)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(
            None,
            context,
            surface,
            config,
            false,
            None,
            atlas,
            #[cfg(not(target_family = "wasm"))]
            None,
        )
    }

    #[cfg(windows)]
    fn configure_composition(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.surface_config.alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied,
            "DirectComposition requires a premultiplied surface"
        );
        // Un échec avant l'affichage permet à l'appelant de passer aux alertes système.
        self.configure_surface()
            .map_err(|error| anyhow::anyhow!("configuring the composition surface: {error}"))
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let preferred_formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let surface_format = preferred_formats
            .iter()
            .find(|f| surface_caps.formats.contains(f))
            .copied()
            .or_else(|| {
                surface_caps
                    .formats
                    .iter()
                    .find(|format| !format.has_srgb_suffix())
                    .copied()
            })
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: present_mode(
                config.preferred_present_mode,
                &surface_caps.present_modes,
                adapter.get_info().backend,
            ),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: PresentationSurface,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Arc<WgpuAtlas>,
        #[cfg(not(target_family = "wasm"))] target: Option<SurfaceTarget>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context. BUBBLE: sinon la surface se configure au premier dessin, comme
        // à chaque changement de taille (`configure_surface`) : un refus y est un incident de
        // cette fenêtre, pas une erreur du device partagé.
        let health = SurfaceHealth::new(!surface_configured);

        let surface_format = surface_config.format;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            share: Rc::new(RendererShare {
                state: RefCell::new(RendererState::Ready { surface, core }),
                generation: Cell::new(context.generation()),
                presented: Cell::new(0),
            }),
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            device_errors: Arc::clone(context.errors()),
            needs_redraw: false,
            destroyed: false,
            health,
            surface_missing: false,
            #[cfg(not(target_family = "wasm"))]
            target,
        })
    }
}

/// BUBBLE: ce qui décide des pipelines d'une fenêtre, pour les préchauffer.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy)]
pub(crate) struct PipelineRecipe {
    format: wgpu::TextureFormat,
    alpha_mode: wgpu::CompositeAlphaMode,
}

/// BUBBLE: compile une fois les pipelines d'une fenêtre sur le device de `context`, puis les
/// lâche : le cache de shaders du device (wgpu-hal) est alors chaud. Appelé par le fil de
/// récupération avant de rendre un device au fil de l'UI. Mesuré avec la sonde de perte du
/// device : la première fenêtre refaite sur un device neuf tenait le fil de l'UI 340 à 460 ms
/// à compiler ses huit pipelines, la suivante 19 ms.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn warm_pipelines(context: &WgpuContext, recipe: PipelineRecipe) {
    let uses_webgl_instance_data = context.uses_webgl_instance_data();
    let dual_source_blending = context.supports_dual_source_blending() && !uses_webgl_instance_data;
    let rendering_params = RenderingParameters::new(&context.adapter, recipe.format);
    // Les erreurs de ce préchauffage restent ici : une fenêtre les reverra en créant les siens.
    let scopes = ErrorScopes::push(&context.device);
    let bind_group_layouts =
        WgpuRendererCore::create_bind_group_layouts(&context.device, uses_webgl_instance_data);
    let pipelines = WgpuRendererCore::create_pipelines(
        &context.device,
        context.pipeline_cache(),
        &bind_group_layouts,
        recipe.format,
        recipe.alpha_mode,
        rendering_params.path_sample_count,
        dual_source_blending,
        uses_webgl_instance_data,
    );
    // Tous ici : le cache est complet et aucun fil ne tient le device ensuite.
    pipelines.compile_all();
    if let Some(error) = scopes.pop() {
        log::warn!("GPU pipelines could not be warmed for the recovered device: {error}");
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_webgl_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    // BUBBLE: table des clips arrondis hérités (`Scene::rounded_clips`), lue par
                    // les fragments : tampon de stockage, ou tableau uniforme borné en WebGL2
                    // qui n'a pas de tampon de stockage.
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: if uses_webgl_instance_data {
                                wgpu::BufferBindingType::Uniform
                            } else {
                                wgpu::BufferBindingType::Storage { read_only: true }
                            },
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(if uses_webgl_instance_data {
                                WEBGL_ROUNDED_CLIPS * ROUNDED_CLIP_SIZE
                            } else {
                                ROUNDED_CLIP_SIZE
                            }),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_webgl_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // BUBBLE: paramètres uniformes à décalage dynamique des calques d'opacité.
        let opacity_layer = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("opacity_layer_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<OpacityLayerParams>() as u64
                    ),
                },
                count: None,
            }],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            texture,
            opacity_layer,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    /// BUBBLE: les pipelines d'une fenêtre, aucun compilé : `WgpuPipelines::prewarm` les
    /// lance, et une frame compile sur place celui qu'elle demande avant eux.
    fn create_pipelines(
        device: &wgpu::Device,
        disk_cache: crate::wgpu_context::DiskPipelineCacheHandle,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        path_sample_count: u32,
        dual_source_blending: bool,
        uses_webgl_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/zed/issues",
                device.features(),
            );
        }
        let dual_source_blending =
            dual_source_blending && device_has_feature && !uses_webgl_instance_data;

        let shader_source = if uses_webgl_instance_data {
            WEBGL_SHADERS
        } else {
            STORAGE_BUFFER_SHADERS
        };

        let blend_mode = match alpha_mode {
            wgpu::CompositeAlphaMode::PreMultiplied => {
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
            }
            _ => wgpu::BlendState::ALPHA_BLENDING,
        };

        // Les poignées wgpu clonées sont des compteurs partagés : la fabrique part sur les fils
        // de préchauffage, les mises en page restent aussi au renderer.
        let factory = PipelineFactory {
            device: wgpu::Device::clone(device),
            globals: layouts.globals.clone(),
            instances: layouts.instances.clone(),
            texture: layouts.texture.clone(),
            opacity_layer: layouts.opacity_layer.clone(),
            shader_source,
            module: std::sync::OnceLock::new(),
            subpixel: dual_source_blending,
            subpixel_module: std::sync::OnceLock::new(),
            surface_format,
            blend_mode,
            path_sample_count,
            disk_cache,
        };
        WgpuPipelines {
            set: crate::lazy_pipelines::LazySet::new(factory, PipelineKind::ALL.len()),
        }
    }

    fn create_path_intermediate(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_intermediate"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_msaa_if_needed(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> Option<(wgpu::Texture, wgpu::TextureView)> {
        if sample_count <= 1 {
            return None;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_msaa"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Some((texture, view))
    }
}

impl WgpuRenderer {
    /// Records the new drawable size. The size is kept even without GPU resources so that
    /// recovery restores it.
    ///
    /// BUBBLE: la surface ne se reconfigure plus ici mais au prochain dessin
    /// (`configure_surface`). À la révision de wgpu du fork, chaque `Surface::configure` attend
    /// que la file partagée soit vide puis recrée la swapchain (4 à 6 ms mesurées sous
    /// Direct3D 12): the platform invokes this on every resize message,
    /// plus souvent qu'elle ne dessine pendant un geste, et son fil ne doit pas y attendre le
    /// GPU. Une taille jamais dessinée ne coûte donc rien.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);
        self.health.mark_stale();
    }

    /// BUBBLE: applique `surface_config` à la surface, au début de la frame qui en a besoin
    /// (taille, alpha, surface neuve, configuration périmée). Un refus de wgpu est capturé ici :
    /// c'est un incident de cette fenêtre, et l'image n'est pas demandée (sur une surface jamais
    /// configurée, wgpu paniquerait).
    ///
    /// Plus d'attente du GPU avant (`poll(Wait)` de l'amont) : `Surface::configure` attend déjà
    /// la file, et `destroy` sur une texture encore utilisée par une soumission est différé par
    /// wgpu.
    fn configure_surface(&mut self) -> Result<(), SurfaceIncident> {
        let mut state = self.share.state.borrow_mut();
        let RendererState::Ready { surface, core } = &mut *state else {
            return Err(SurfaceIncident::Unavailable);
        };
        let backend = core.adapter_info.backend;
        let resources = &mut core.resources;

        // Invalidate intermediate textures (calls `destroy()` inside `clear_path_resources`
        // and `clear_opacity_resources`) - they will be lazily recreated in draw() after we
        // confirm the surface is healthy. This avoids panics when the device/surface is in an
        // invalid state during resize.
        resources.invalidate_intermediate_textures();

        let scopes = ErrorScopes::push(&resources.device);
        surface.configure(&resources.device, &self.surface_config);
        match scopes.pop() {
            None if surface_took_configuration(surface, backend, &self.device_errors) => {
                #[cfg(windows)]
                surface.commit().map_err(|error| {
                    SurfaceIncident::Failed(format!("committing the composition surface: {error}"))
                })?;
                self.health.configured();
                Ok(())
            }
            // Device perdu : l'autorité de récupération s'en charge, la frame est sautée.
            None if self.device_errors.device_lost() => Err(SurfaceIncident::Unavailable),
            // Surface sans swapchain malgré des portées vides : jamais `get_current_texture`
            // (wgpu paniquerait dans `handle_error_fatal`).
            None => Err(SurfaceIncident::Failed(
                "surface configuration did not create a swapchain".to_owned(),
            )),
            Some(error) => Err(SurfaceIncident::Failed(format!(
                "surface configuration refused: {error}"
            ))),
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(mut core) = self.core_mut() {
            core.is_bgr = is_bgr;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = self.surface_config.format;
        // BUBBLE: reconfiguration au prochain dessin, comme pour la taille.
        self.health.mark_stale();

        let Some(mut core) = self.core_mut() else {
            return;
        };
        let core = &mut *core;
        let resources = &mut core.resources;
        // BUBBLE: les nouveaux pipelines se compilent comme ceux d'une fenêtre neuve.
        let disk_cache = resources.pipelines.disk_cache();
        resources.pipelines = WgpuRendererCore::create_pipelines(
            &resources.device,
            disk_cache,
            &resources.bind_group_layouts,
            format,
            new_alpha_mode,
            core.rendering_params.path_sample_count,
            core.dual_source_blending,
            core.uses_webgl_instance_data,
        );
        resources.pipelines.prewarm();
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let core = self.core()?;
        let adapter_info = &core.adapter_info;
        Some(GpuSpecs {
            // BUBBLE: reconnaît aussi ANGLE sur « Microsoft Basic Render Driver » et les autres
            // pilotes logiciels que wgpu-hal GLES ne classe pas en `DeviceType::Cpu`.
            is_software_emulated: crate::is_software_adapter(adapter_info),
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(*self.share.state.borrow(), RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        // BUBBLE: pas de frame sans device en service ni tant que les ressources de cette
        // fenêtre ne sont pas à sa génération : rien n'est dessiné ni écrit au journal pendant
        // une récupération. Des ressources refaites à l'instant demandent un redessin complet.
        #[cfg(not(target_family = "wasm"))]
        match self.sync_device() {
            DeviceSync::Current => {}
            DeviceSync::Rebuilt => {
                self.needs_redraw = true;
                return false;
            }
            DeviceSync::Waiting => return false,
        }

        // BUBBLE: après des échecs répétés de cette fenêtre, ses essais s'espacent.
        if self.health.paused(surface_health::now) {
            return false;
        }
        match self.draw_frame(scene) {
            Ok(()) => {
                if let Some(streak) = self.health.presented() {
                    log::info!("window frames resumed after {streak} failed attempts");
                }
                true
            }
            Err(incident) => {
                self.repair_after(&incident);
                false
            }
        }
    }

    /// BUBBLE: une frame, de la reconfiguration de la surface à la présentation. Ce qui
    /// l'empêche est un incident de surface (`SurfaceIncident`), traité par cette fenêtre seule
    /// (`repair_after`). L'amont lisait ici les erreurs du device partagé : une erreur du jeu ou
    /// d'une autre fenêtre comptait comme une frame ratée de celle-ci, et dix de suite
    /// paniquaient. Les erreurs de cette frame sont maintenant capturées par ses propres
    /// portées, et une frame en erreur n'est pas présentée (la fenêtre garde la précédente).
    fn draw_frame(&mut self, scene: &Scene) -> Result<(), SurfaceIncident> {
        if self.surface_missing {
            self.recreate_surface()
                .map_err(|error| SurfaceIncident::Failed(format!("{error:#}")))?;
        }
        if self.health.is_stale() {
            self.configure_surface()?;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let mut state = self.share.state.borrow_mut();
        let RendererState::Ready { surface, core } = &mut *state else {
            return Err(SurfaceIncident::Unavailable);
        };

        // Lâchées dans le bon ordre à chaque retour anticipé (`ErrorScopes`).
        let scopes = ErrorScopes::push(&core.resources.device);
        // BUBBLE: attente de l'image d'écran, encodage et présentation, pour le relevé de scène.
        #[cfg(not(target_family = "wasm"))]
        let acquire_started = std::time::Instant::now();
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                return Err(SurfaceIncident::Stale);
            }
            wgpu::CurrentSurfaceTexture::Outdated => return Err(SurfaceIncident::Stale),
            wgpu::CurrentSurfaceTexture::Lost => return Err(SurfaceIncident::Lost),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Err(SurfaceIncident::Unavailable);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(SurfaceIncident::Failed(
                    scopes
                        .pop()
                        .unwrap_or_else(|| "surface texture validation error".to_owned()),
                ));
            }
        };

        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let premultiplied_alpha =
            self.surface_config.alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        #[cfg(not(target_family = "wasm"))]
        let encode_started = std::time::Instant::now();
        let rendered = core.render_frame(
            scene,
            &frame_view,
            size,
            premultiplied_alpha,
            wgpu::Color::TRANSPARENT,
        );
        // L'image non présentée est rendue à la surface en fin de portée.
        match (rendered, scopes.pop()) {
            (Ok(_), None) => {}
            (_, Some(error)) => return Err(SurfaceIncident::Failed(error)),
            (Err(error), None) => return Err(SurfaceIncident::Failed(format!("{error:#}"))),
        }

        // BUBBLE: la présentation a ses propres portées. Son erreur partait au journal du
        // device : la frame comptait comme présentée, et la fenêtre restait figée sans que
        // l'échelle de réparation ne s'en mêle.
        let scopes = ErrorScopes::push(&core.resources.device);
        #[cfg(not(target_family = "wasm"))]
        let present_started = std::time::Instant::now();
        core.resources.queue.present(frame);
        #[cfg(not(target_family = "wasm"))]
        gpui::frame_costs::record_present(
            encode_started.saturating_duration_since(acquire_started),
            present_started.saturating_duration_since(encode_started),
            present_started.elapsed(),
        );
        if let Some(error) = scopes.pop() {
            return Err(SurfaceIncident::Failed(format!(
                "presentation refused: {error}"
            )));
        }
        self.share.presented.set(self.share.presented.get() + 1);
        Ok(())
    }

    /// BUBBLE: ce que la fenêtre fait d'un incident de sa surface, palier par palier
    /// (`SurfaceHealth`). Le journal n'en garde que le premier d'une série et les paliers.
    fn repair_after(&mut self, incident: &SurfaceIncident) {
        let response = self.health.record(incident, surface_health::now());
        if response.report {
            match (response.repair, response.pause_seconds) {
                (Repair::ResetCaches, _) => log::error!(
                    "window frame failed {} times in a row, clearing its caches: {incident}",
                    response.streak
                ),
                (Repair::Rebuild, _) => log::error!(
                    "window frame failed {} times in a row, rebuilding its surface and \
                     pipelines: {incident}",
                    response.streak
                ),
                (Repair::None, 0) => log::warn!("window frame dropped: {incident}"),
                (Repair::None, seconds) => log::error!(
                    "window frame failed {} times in a row, next attempt in {seconds} s: \
                     {incident}",
                    response.streak
                ),
            }
        }
        match response.repair {
            Repair::None => {}
            Repair::ResetCaches => {
                if let Some(mut core) = self.core_mut() {
                    core.resources.invalidate_intermediate_textures();
                }
                self.atlas.clear();
                self.needs_redraw = true;
            }
            Repair::Rebuild => self.rebuild_core(),
        }
        if response.recreate_surface {
            self.surface_missing = true;
        }
    }

    /// BUBBLE: une frame sautée par un incident attend d'être présentée de nouveau. La
    /// plateforme le lit à chaque signal de frame et redemande alors la présentation, sans
    /// redessiner l'interface.
    pub fn present_due(&self) -> bool {
        self.health.present_due(surface_health::now)
    }

    /// BUBBLE: pipelines et ressources de cette fenêtre refaits sur le même device. Sans
    /// contexte partagé (navigateur), il n'y a rien pour les refaire : la surface se
    /// reconfigure seulement.
    fn rebuild_core(&mut self) {
        let Some(gpu_context) = &self.context else {
            self.health.mark_stale();
            return;
        };
        let context = gpu_context.borrow();
        let Some(context) = context.as_ref() else {
            return;
        };
        let mut rebuilt = WgpuRendererCore::new(
            context,
            // L'atlas de la fenêtre, partagé avec le nouveau cœur comme avec l'ancien.
            Arc::clone(&self.atlas),
            self.surface_config.format,
            self.surface_config.alpha_mode,
        );
        rebuilt.is_bgr = self.is_bgr;
        match &mut *self.share.state.borrow_mut() {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => {
                *core = rebuilt;
            }
            RendererState::Released => {}
        }
    }

    /// BUBBLE: lâche la surface de la fenêtre et en crée une neuve sur le même device (surface
    /// perdue, reconstruction). L'ancienne part d'abord : une fenêtre n'a qu'une swapchain. La
    /// neuve se configure au dessin qui suit. Sans fenêtre connue (navigateur), la surface se
    /// reconfigure seulement.
    fn recreate_surface(&mut self) -> anyhow::Result<()> {
        self.health.mark_stale();
        #[cfg(not(target_family = "wasm"))]
        if let (Some(target), Some(gpu_context)) = (self.target.as_ref(), &self.context) {
            let core = match self.share.state.replace(RendererState::Released) {
                RendererState::Ready { surface, core } => {
                    drop(surface);
                    core
                }
                RendererState::Unconfigured { core } => core,
                RendererState::Released => {
                    self.surface_missing = false;
                    return Ok(());
                }
            };
            let created = gpu_context
                .borrow()
                .as_ref()
                .context("GPU context released")
                .and_then(|context| target.create(&context.instance));
            return match created {
                Ok(surface) => {
                    self.share
                        .state
                        .replace(RendererState::Ready { surface, core });
                    self.surface_missing = false;
                    Ok(())
                }
                Err(error) => {
                    self.share
                        .state
                        .replace(RendererState::Unconfigured { core });
                    Err(error.context("recreating the window surface"))
                }
            };
        }
        self.surface_missing = false;
        Ok(())
    }

    /// BUBBLE: capture de la fenêtre (banc de parité de l'UI, futur `Bubble --ui-capture`) :
    /// `scene` rendue par ce renderer, donc avec son atlas, ses pipelines et son format, dans
    /// une texture hors écran de la taille de la fenêtre, puis relue en RGBA. Rien n'est
    /// présenté. Le renderer sans fenêtre de l'amont ne convient pas : son atlas n'a pas les
    /// tuiles de la fenêtre. Bloque jusqu'à la fin du rendu : un outil, jamais la boucle de
    /// rendering; the texture is created per call for the same reason.
    /// erreurs GPU de la capture restent dans ses portées d'erreur (propres à ce fil) : elles
    /// ne comptent pas comme des frames ratées des fenêtres, et le travail du jeu sur un autre
    /// fil ne lui est pas attribué. L'image rendue est en alpha droit.
    #[cfg(not(target_family = "wasm"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<image::RgbaImage> {
        anyhow::ensure!(!self.device_lost(), "GPU device lost, nothing to capture");
        let size = Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        };
        // Même mélange que `draw`, pour les mêmes pixels.
        let premultiplied_alpha =
            self.surface_config.alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        // Une fenêtre opaque montre la couleur sans son alpha : la capture fait de même.
        let opaque = self.surface_config.alpha_mode == wgpu::CompositeAlphaMode::Opaque;
        let mut core = self
            .core_mut()
            .context("GPU resources released, nothing to capture")?;
        let core = &mut *core;
        anyhow::ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width.0 as u32 <= core.max_texture_size
                && size.height.0 as u32 <= core.max_texture_size,
            "window size {size:?} cannot be captured"
        );
        // Les gardes des portées n'empruntent rien : elles tiennent leur propre poignée du device.
        let scopes = ErrorScopes::push(&core.resources.device);
        let captured = (|| {
            let texture = core
                .resources
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("window_capture_target"),
                    size: wgpu::Extent3d {
                        width: size.width.0 as u32,
                        height: size.height.0 as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: core.target_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            core.render_frame(
                scene,
                &view,
                size,
                premultiplied_alpha,
                wgpu::Color::TRANSPARENT,
            )?;
            core.read_rgba(&texture, &self.device_errors)
        })();
        // Une portée non résolue compte comme une erreur : on ne saurait pas si la capture est
        // juste (`ErrorScopes::pop`).
        if let Some(error) = scopes.pop() {
            anyhow::bail!("GPU error during window capture: {error}")
        }
        let mut image = captured?;
        if opaque {
            for pixel in image.pixels_mut() {
                pixel.0[3] = u8::MAX;
            }
        } else {
            // Sur le fond transparent de la cible, le mélange laisse des couleurs
            // prémultipliées, que le shader prémultiplie ou non (`Inherit` compris).
            for pixel in image.pixels_mut() {
                let [red, green, blue, alpha] = pixel.0;
                if alpha > 0 {
                    let straight = |value: u8| {
                        ((u32::from(value) * 255 + u32::from(alpha) / 2) / u32::from(alpha))
                            .min(255) as u8
                    };
                    pixel.0 = [straight(red), straight(green), straight(blue), alpha];
                }
            }
        }
        Ok(image)
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Arc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        // BUBBLE: début de la création, pour son coût sur le fil de l'UI (journal plus bas).
        #[cfg(not(target_family = "wasm"))]
        let begin = std::time::Instant::now();
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new(&context.adapter, target_format);
        let uses_webgl_instance_data = context.uses_webgl_instance_data();
        let dual_source_blending =
            context.supports_dual_source_blending() && !uses_webgl_instance_data;
        let bind_group_layouts = Self::create_bind_group_layouts(&device, uses_webgl_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            context.pipeline_cache(),
            &bind_group_layouts,
            target_format,
            alpha_mode,
            rendering_params.path_sample_count,
            dual_source_blending,
            uses_webgl_instance_data,
        );
        pipelines.prewarm();
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let path_globals_offset = globals_size.next_multiple_of(uniform_alignment);
        let gamma_offset = (path_globals_offset + globals_size).next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_webgl_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        // BUBBLE: la table des clips arrondis hérités, puis les deux groupes des globales,
        // qui la lient (`create_globals_bind_groups`, rappelée quand la table grandit).
        let rounded_clips_capacity = if uses_webgl_instance_data {
            WEBGL_ROUNDED_CLIPS
        } else {
            INITIAL_ROUNDED_CLIPS
        };
        // La scène n'inscrit pas plus de clips que le rendu n'en lit : le tableau uniforme en
        // WebGL2, sinon le plus grand tampon de stockage que le device lie. Un conteneur en
        // trop garde l'indice de son parent (`Scene::push_rounded_clip`). Posé pour le
        // processus à chaque renderer : ils partagent le même device.
        let most_rounded_clips = if uses_webgl_instance_data {
            WEBGL_ROUNDED_CLIPS
        } else {
            Self::most_rounded_clips(&device)
        };
        gpui::set_rounded_clip_capacity(u32::try_from(most_rounded_clips).unwrap_or(u32::MAX));
        let rounded_clips_buffer = Self::create_rounded_clips_buffer(
            &device,
            rounded_clips_capacity,
            uses_webgl_instance_data,
        );
        let gpu_clock =
            crate::GpuClock::new(&device, &queue, gpui::frame_costs::GpuWork::Interface);
        let (globals_bind_group, path_globals_bind_group) = Self::create_globals_bind_groups(
            &device,
            &bind_group_layouts.globals,
            &globals_buffer,
            &rounded_clips_buffer,
            path_globals_offset,
            gamma_offset,
        );
        let max_texture_size = device.limits().max_texture_dimension_2d;
        // BUBBLE: coût de la création sur le fil de l'UI, dans le journal du joueur.
        #[cfg(not(target_family = "wasm"))]
        log::info!(
            "renderer GPU prêt en {:.1} ms",
            begin.elapsed().as_secs_f64() * 1000.
        );

        Self {
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                external_surface_bind_groups: FxHashMap::default(),
                globals_buffer,
                rounded_clips_buffer,
                globals_bind_group,
                path_globals_bind_group,
                instance_data,
                path_intermediate_texture: None,
                path_intermediate_view: None,
                path_msaa_texture: None,
                path_msaa_view: None,
                opacity_scratches: Vec::new(),
                opacity_params: None,
                opacity_revision: 0,
            },
            atlas,
            uniform_alignment,
            path_globals_offset,
            gamma_offset,
            rounded_clips_capacity,
            rounded_clips_generation: 0,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            uses_webgl_instance_data,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            adapter_info: context.adapter.get_info(),
            target_format,
            max_texture_size,
            external_sprites: Vec::new(),
            scratch_scene: Scene::default(),
            combined_rounded_clips: Vec::new(),
            active_atlas_textures: Vec::new(),
            active_external_textures: Vec::new(),
            kept_scene: None,
            written_globals: None,
            gpu_clock,
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    /// Path rendering goes through an intermediate texture that must match the frame
    /// target's dimensions, so the textures are keyed by size and rebuilt on mismatch.
    fn ensure_intermediate_textures(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if self
            .resources
            .path_intermediate_texture
            .as_ref()
            .is_some_and(|texture| texture.width() == width && texture.height() == height)
        {
            return;
        }

        let format = self.target_format;
        let path_sample_count = self.rendering_params.path_sample_count;
        let resources = &mut self.resources;

        let (texture, view) =
            Self::create_path_intermediate(&resources.device, format, width, height);
        resources.path_intermediate_texture = Some(texture);
        resources.path_intermediate_view = Some(view);

        let (path_msaa_texture, path_msaa_view) = Self::create_msaa_if_needed(
            &resources.device,
            format,
            width,
            height,
            path_sample_count,
        )
        .map(|(texture, view)| (Some(texture), Some(view)))
        .unwrap_or((None, None));
        resources.path_msaa_texture = path_msaa_texture;
        resources.path_msaa_view = path_msaa_view;
    }

    /// BUBBLE: tampon de la table des clips arrondis, pour `capacity` entrées.
    fn create_rounded_clips_buffer(
        device: &wgpu::Device,
        capacity: u64,
        uniform: bool,
    ) -> wgpu::Buffer {
        let usage = if uniform {
            wgpu::BufferUsages::UNIFORM
        } else {
            wgpu::BufferUsages::STORAGE
        };
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rounded_clips_buffer"),
            size: capacity * ROUNDED_CLIP_SIZE,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// BUBBLE: les deux groupes de liaison des globales, celui de la frame et celui de la
    /// rastérisation des chemins : mêmes liaisons, seul le décalage des globales change. Refaits
    /// quand la table des clips arrondis change de tampon.
    fn create_globals_bind_groups(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        globals_buffer: &wgpu::Buffer,
        rounded_clips_buffer: &wgpu::Buffer,
        path_globals_offset: u64,
        gamma_offset: u64,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let bind_group = |label: &str, globals_offset: u64| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: globals_buffer,
                            offset: globals_offset,
                            size: NonZeroU64::new(std::mem::size_of::<GlobalParams>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: globals_buffer,
                            offset: gamma_offset,
                            size: NonZeroU64::new(std::mem::size_of::<GammaParams>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: rounded_clips_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        (
            bind_group("globals_bind_group", 0),
            bind_group("path_globals_bind_group", path_globals_offset),
        )
    }

    /// BUBBLE: envoie la table des clips arrondis de la scène. Rien à envoyer si aucune
    /// primitive n'en porte : la table est alors vide, et ce qui reste dans le tampon n'est
    /// pas lu. En tampon de stockage la table n'a pas de plafond : le tampon grandit. En
    /// WebGL2 la scène s'arrête d'elle-même à la taille du tableau uniforme
    /// (`gpui::set_rounded_clip_capacity`).
    fn write_rounded_clips(&mut self, scene: &Scene) {
        self.write_rounded_clips_slice(&scene.rounded_clips);
    }

    /// BUBBLE: écrit une table de clips arrondis (scène principale ou table fusionnée avec les
    /// sous-scènes d'opacité).
    fn write_rounded_clips_slice(&mut self, clips: &[RoundedClip]) {
        if clips.len() <= 1 {
            return;
        }
        let mut count = clips.len() as u64;
        if count > self.rounded_clips_capacity && !self.uses_webgl_instance_data {
            self.grow_rounded_clips(count);
        }
        // La scène ne dépasse pas ce que le rendu lit (`set_rounded_clip_capacity`) : cette
        // borne ne garde que l'écriture, pour un tampon que le device aurait refusé d'agrandir.
        count = count.min(self.rounded_clips_capacity);
        // SAFETY: `RoundedClip` est `repr(C)`, fait de `f32` et de `u32` sans bourrage implicite
        // (48 octets, vérifié par `rounded_clip_layout_matches_shader`), comme les instances
        // que `instance_bytes` relit de la même façon.
        let data = unsafe { Self::instance_bytes(&clips[..count as usize]) };
        self.resources
            .queue
            .write_buffer(&self.resources.rounded_clips_buffer, 0, data);
    }

    /// BUBBLE: nombre d'entrées du plus grand tampon de stockage de la table que le device
    /// accepte de lier.
    fn most_rounded_clips(device: &wgpu::Device) -> u64 {
        let limits = device.limits();
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
            / ROUNDED_CLIP_SIZE
    }

    /// BUBBLE: agrandit le tampon de stockage de la table pour `needed` entrées, par
    /// doublement comme les instances, et refait les groupes qui le lient. Une création de
    /// tampon pendant la frame, donc rare : seulement quand une frame dépasse toutes les
    /// précédentes. Borné par la taille de tampon du device ; la capacité reste alors en deçà.
    fn grow_rounded_clips(&mut self, needed: u64) {
        let most = Self::most_rounded_clips(&self.resources.device);
        let capacity = needed.next_power_of_two().min(most);
        if capacity <= self.rounded_clips_capacity {
            return;
        }
        let buffer = Self::create_rounded_clips_buffer(&self.resources.device, capacity, false);
        let (globals_bind_group, path_globals_bind_group) = Self::create_globals_bind_groups(
            &self.resources.device,
            &self.resources.bind_group_layouts.globals,
            &self.resources.globals_buffer,
            &buffer,
            self.path_globals_offset,
            self.gamma_offset,
        );
        self.resources.rounded_clips_buffer = buffer;
        self.resources.globals_bind_group = globals_bind_group;
        self.resources.path_globals_bind_group = path_globals_bind_group;
        self.rounded_clips_capacity = capacity;
        self.rounded_clips_generation += 1;
    }

    /// BUBBLE: pas d'alignement entre deux entrées `OpacityLayerParams` dans le tampon uniforme.
    fn opacity_params_stride(&self) -> u64 {
        (std::mem::size_of::<OpacityLayerParams>() as u64)
            .next_multiple_of(self.uniform_alignment.max(1))
    }

    /// BUBBLE: plafond d'entrées de la table des clips arrondis pour ce device.
    fn max_rounded_clips_count(&self) -> usize {
        if self.uses_webgl_instance_data {
            WEBGL_ROUNDED_CLIPS as usize
        } else {
            Self::most_rounded_clips(&self.resources.device).min(usize::MAX as u64) as usize
        }
    }

    /// BUBBLE: prépare récursivement les sous-scènes des calques d'opacité avant l'encodage :
    /// décale leurs primitives dans `self.scratch_scene`, écrit leurs instances, concatène leurs
    /// clips arrondis et relève les dimensions maximales nécessaires par profondeur.
    #[allow(clippy::too_many_arguments)]
    fn prepare_opacity_layers(
        &mut self,
        scene: &Scene,
        parent: LayerRect,
        depth: usize,
        max_clips: usize,
        instance_offset: &mut u64,
        combined_clips: &mut Vec<RoundedClip>,
        max_dims_by_depth: &mut SmallVec<[(u32, u32); 4]>,
        has_paths_by_depth: &mut SmallVec<[bool; 4]>,
        params_count: &mut usize,
    ) -> Result<Vec<Option<PreparedOpacityLayer>>> {
        if scene.opacity_layers.is_empty() {
            return Ok(Vec::new());
        }
        let stride = self.opacity_params_stride();
        // Vecteur dimensionné une fois au nombre de calques de cette scène (quelques entrées au
        // plus pendant un fondu) ; absent quand la scène n'a aucun calque d'opacité.
        let mut prepared = Vec::with_capacity(scene.opacity_layers.len());
        for layer in &scene.opacity_layers {
            let Some(rect) = clipped_layer_rect(layer.bounds, layer.content_mask.bounds, parent)
            else {
                prepared.push(None);
                continue;
            };
            let Some(child_scene) = scene.opacity_layer_scenes.get(layer.scene_index) else {
                log::error!("opacity layer references missing child scene");
                prepared.push(None);
                continue;
            };
            let mut shifted_paths = Vec::new();
            // Sortie de `self.scratch_scene` le temps de la copie et de l'écriture des instances
            // (emprunt de `self`), remise juste après pour garder sa capacité d'une frame à l'autre.
            let mut scratch_scene = std::mem::take(&mut self.scratch_scene);
            shift_scene_into(
                child_scene,
                &mut scratch_scene,
                rect.x as f32,
                rect.y as f32,
                max_clips,
                combined_clips,
                &mut shifted_paths,
            );
            let bindings = self.write_instances(&scratch_scene, instance_offset);
            self.scratch_scene = scratch_scene;
            let bindings = bindings?;

            let params_offset = u32::try_from((*params_count as u64) * stride)
                .context("opacity layer params offset exceeds u32 range")?;
            *params_count += 1;

            if max_dims_by_depth.len() <= depth {
                max_dims_by_depth.resize(depth + 1, (0, 0));
                has_paths_by_depth.resize(depth + 1, false);
            }
            let (max_w, max_h) = &mut max_dims_by_depth[depth];
            *max_w = (*max_w).max(rect.width);
            *max_h = (*max_h).max(rect.height);
            if !shifted_paths.is_empty() {
                has_paths_by_depth[depth] = true;
            }

            let children = self.prepare_opacity_layers(
                child_scene,
                rect,
                depth + 1,
                max_clips,
                instance_offset,
                combined_clips,
                max_dims_by_depth,
                has_paths_by_depth,
                params_count,
            )?;

            prepared.push(Some(PreparedOpacityLayer {
                parent_bounds: scaled_parent_bounds(rect, parent, layer.scale),
                width: rect.width,
                height: rect.height,
                opacity: layer.opacity,
                params_offset,
                bindings,
                shifted_paths,
                children,
            }));
        }
        Ok(prepared)
    }

    /// BUBBLE: crée ou agrandit les textures hors écran des calques d'opacité (une par
    /// profondeur active) et met à jour leurs tampons uniformes de globales si nécessaire.
    fn ensure_opacity_scratches(
        &mut self,
        max_dims: &[(u32, u32)],
        has_paths: &[bool],
        premultiplied_alpha: bool,
        gamma_params: GammaParams,
    ) {
        if self.resources.opacity_scratches.len() > max_dims.len() {
            for scratch in self.resources.opacity_scratches.drain(max_dims.len()..) {
                scratch.texture.destroy();
                scratch.globals_buffer.destroy();
                if let Some((texture, _)) = scratch.path_intermediate {
                    texture.destroy();
                }
                if let Some((texture, _)) = scratch.path_msaa {
                    texture.destroy();
                }
            }
        }

        let format = self.target_format;
        let path_sample_count = self.rendering_params.path_sample_count;
        let path_globals_offset = self.path_globals_offset;
        let gamma_offset = self.gamma_offset;
        let globals_buffer_size = gamma_offset + std::mem::size_of::<GammaParams>() as u64;
        let rounded_clips_generation = self.rounded_clips_generation;
        let max_texture_size = self.max_texture_size;

        for (depth, &(req_w, req_h)) in max_dims.iter().enumerate() {
            let needs_paths = has_paths.get(depth).copied().unwrap_or(false);
            let target_w = req_w.clamp(1, max_texture_size);
            let target_h = req_h.clamp(1, max_texture_size);

            if depth == self.resources.opacity_scratches.len() {
                let texture = self
                    .resources
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("opacity_layer_scratch"),
                        size: wgpu::Extent3d {
                            width: target_w,
                            height: target_h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let texture_bind_group =
                    self.create_texture_bind_group("opacity_layer_scratch_bind_group", &view);
                let globals_buffer = self
                    .resources
                    .device
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("opacity_layer_globals_buffer"),
                        size: globals_buffer_size,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                let (globals_bind_group, path_globals_bind_group) =
                    Self::create_globals_bind_groups(
                        &self.resources.device,
                        &self.resources.bind_group_layouts.globals,
                        &globals_buffer,
                        &self.resources.rounded_clips_buffer,
                        path_globals_offset,
                        gamma_offset,
                    );
                self.resources.opacity_scratches.push(OpacityScratch {
                    width: target_w,
                    height: target_h,
                    texture,
                    view,
                    texture_bind_group,
                    globals_buffer,
                    globals_bind_group,
                    path_globals_bind_group,
                    rounded_clips_generation,
                    written_globals: None,
                    path_intermediate: None,
                    path_msaa: None,
                });
            } else {
                let needs_grow = {
                    let scratch = &self.resources.opacity_scratches[depth];
                    scratch.width < target_w || scratch.height < target_h
                };
                if needs_grow {
                    let new_w = self.resources.opacity_scratches[depth]
                        .width
                        .max(target_w)
                        .min(max_texture_size);
                    let new_h = self.resources.opacity_scratches[depth]
                        .height
                        .max(target_h)
                        .min(max_texture_size);
                    let texture = self
                        .resources
                        .device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: Some("opacity_layer_scratch"),
                            size: wgpu::Extent3d {
                                width: new_w,
                                height: new_h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let texture_bind_group =
                        self.create_texture_bind_group("opacity_layer_scratch_bind_group", &view);
                    let scratch = &mut self.resources.opacity_scratches[depth];
                    scratch.texture.destroy();
                    if let Some((old, _)) = scratch.path_intermediate.take() {
                        old.destroy();
                    }
                    if let Some((old, _)) = scratch.path_msaa.take() {
                        old.destroy();
                    }
                    scratch.width = new_w;
                    scratch.height = new_h;
                    scratch.texture = texture;
                    scratch.view = view;
                    scratch.texture_bind_group = texture_bind_group;
                    scratch.written_globals = None;
                }
            }

            let scratch = &mut self.resources.opacity_scratches[depth];
            if scratch.rounded_clips_generation != rounded_clips_generation {
                let (globals_bind_group, path_globals_bind_group) =
                    Self::create_globals_bind_groups(
                        &self.resources.device,
                        &self.resources.bind_group_layouts.globals,
                        &scratch.globals_buffer,
                        &self.resources.rounded_clips_buffer,
                        path_globals_offset,
                        gamma_offset,
                    );
                scratch.globals_bind_group = globals_bind_group;
                scratch.path_globals_bind_group = path_globals_bind_group;
                scratch.rounded_clips_generation = rounded_clips_generation;
            }

            let globals = GlobalParams {
                viewport_size: [scratch.width as f32, scratch.height as f32],
                premultiplied_alpha: premultiplied_alpha as u32,
                pad: 0,
            };
            let path_globals = GlobalParams {
                premultiplied_alpha: 0,
                ..globals
            };
            let globals_written = scratch.written_globals.is_some_and(|(main, path, gamma)| {
                bytemuck::bytes_of(&main) == bytemuck::bytes_of(&globals)
                    && bytemuck::bytes_of(&path) == bytemuck::bytes_of(&path_globals)
                    && bytemuck::bytes_of(&gamma) == bytemuck::bytes_of(&gamma_params)
            });
            if !globals_written {
                self.resources.queue.write_buffer(
                    &scratch.globals_buffer,
                    0,
                    bytemuck::bytes_of(&globals),
                );
                self.resources.queue.write_buffer(
                    &scratch.globals_buffer,
                    path_globals_offset,
                    bytemuck::bytes_of(&path_globals),
                );
                self.resources.queue.write_buffer(
                    &scratch.globals_buffer,
                    gamma_offset,
                    bytemuck::bytes_of(&gamma_params),
                );
                scratch.written_globals = Some((globals, path_globals, gamma_params));
            }

            if needs_paths && scratch.path_intermediate.is_none() {
                scratch.path_intermediate = Some(Self::create_path_intermediate(
                    &self.resources.device,
                    format,
                    scratch.width,
                    scratch.height,
                ));
                scratch.path_msaa = Self::create_msaa_if_needed(
                    &self.resources.device,
                    format,
                    scratch.width,
                    scratch.height,
                    path_sample_count,
                );
            }
        }
    }

    /// BUBBLE: prépare le tampon uniforme dynamique des `OpacityLayerParams` pour `count` calques.
    fn ensure_opacity_params(&mut self, count: usize) {
        if count == 0 {
            if let Some(pool) = self.resources.opacity_params.take() {
                pool.buffer.destroy();
            }
            return;
        }
        if self
            .resources
            .opacity_params
            .as_ref()
            .is_some_and(|pool| pool.capacity >= count)
        {
            return;
        }
        if let Some(pool) = self.resources.opacity_params.take() {
            pool.buffer.destroy();
        }
        let capacity = count.next_power_of_two().max(4);
        let stride = self.opacity_params_stride();
        let buffer = self
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("opacity_layer_params_buffer"),
                size: (capacity as u64) * stride,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let bind_group = self
            .resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("opacity_layer_params_bind_group"),
                layout: &self.resources.bind_group_layouts.opacity_layer,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<OpacityLayerParams>() as u64),
                    }),
                }],
            });
        self.resources.opacity_params = Some(OpacityParamsPool {
            buffer,
            bind_group,
            capacity,
        });
    }

    /// BUBBLE: écrit les `OpacityLayerParams` de chaque calque préparé dans le tampon dynamique.
    fn write_opacity_params(&self, layers: &[Option<PreparedOpacityLayer>], depth: usize) {
        let Some(pool) = self.resources.opacity_params.as_ref() else {
            return;
        };
        let Some(scratch) = self.resources.opacity_scratches.get(depth) else {
            return;
        };
        for prepared in layers.iter().flatten() {
            let params = OpacityLayerParams {
                bounds: prepared.parent_bounds,
                uv_max: [
                    prepared.width as f32 / scratch.width as f32,
                    prepared.height as f32 / scratch.height as f32,
                ],
                opacity: prepared.opacity,
                pad: 0.,
            };
            self.resources.queue.write_buffer(
                &pool.buffer,
                u64::from(prepared.params_offset),
                bytemuck::bytes_of(&params),
            );
            if !prepared.children.is_empty() {
                self.write_opacity_params(&prepared.children, depth + 1);
            }
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        premultiplied_alpha: bool,
        clear_color: wgpu::Color,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        self.atlas.before_frame();
        // BUBBLE: les textures intermédiaires ne servent qu'aux chemins (`PrimitiveBatch::Paths`,
        // seul lecteur : `draw_paths_to_intermediate` et `draw_paths_from_intermediate`). L'amont
        // les créait à chaque frame d'une nouvelle taille, chemins ou non : une texture de la
        // taille de la cible et sa version MSAA. Pour une interface sans chemin, c'était 2,7 ms
        // allocations per resized frame instead of 0.46, and
        // environ 40 Mio de mémoire vidéo par fenêtre en 1080p. Elles se créent maintenant à la
        // première scène qui a un chemin, à la taille de la cible, et se refont à chaque taille
        // tant que des chemins sont dessinés.
        if !scene.paths.is_empty() {
            self.ensure_intermediate_textures(size);
        }

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            premultiplied_alpha: premultiplied_alpha as u32,
            pad: 0,
        };
        let path_globals = GlobalParams {
            premultiplied_alpha: 0,
            ..globals
        };
        // BUBBLE: écrits seulement s'ils changent. Comparés octet à octet : ce sont les octets
        // que le shader lit.
        let globals_written = self.written_globals.is_some_and(|(main, path, gamma)| {
            bytemuck::bytes_of(&main) == bytemuck::bytes_of(&globals)
                && bytemuck::bytes_of(&path) == bytemuck::bytes_of(&path_globals)
                && bytemuck::bytes_of(&gamma) == bytemuck::bytes_of(&gamma_params)
        });
        if !globals_written {
            // BUBBLE: la taille, le mode alpha ou le gamma changent la préparation des calques.
            if !scene.opacity_layers.is_empty() {
                self.kept_scene = None;
            }
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                0,
                bytemuck::bytes_of(&globals),
            );
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.path_globals_offset,
                bytemuck::bytes_of(&path_globals),
            );
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.gamma_offset,
                bytemuck::bytes_of(&gamma_params),
            );
            self.written_globals = Some((globals, path_globals, gamma_params));
        }
        // BUBBLE: sans chemin dans la scène principale, les textures intermédiaires (et leur MSAA)
        // sont libérées aussitôt, comme les calques d'opacité ci-dessous.
        if scene.paths.is_empty() {
            self.resources.clear_path_resources();
        }
        // BUBBLE: sans calque d'opacité, les ressources hors écran sont libérées aussitôt et la
        // table des clips arrondis suit le chemin direct. Avec des calques, la table concaténée
        // est écrite dans `record_frame` après préparation des sous-scènes.
        if scene.opacity_layers.is_empty() {
            self.resources.clear_opacity_resources();
            if !self.keeps(scene) {
                self.write_rounded_clips(scene);
            }
        }

        self.record_frame(
            scene,
            target_view,
            size,
            premultiplied_alpha,
            gamma_params,
            clear_color,
        )
        .inspect_err(|_| {
            // Queue writes are staged before encoding; flush them even if the frame fails.
            self.resources.queue.submit(std::iter::empty());
        })
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        premultiplied_alpha: bool,
        gamma_params: GammaParams,
        clear_color: wgpu::Color,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        // BUBBLE: la scène d'avant rendue de nouveau garde ses instances et leurs liaisons
        // (`KeptScene`). Sortie de `self` le temps du rendu : toute autre scène la remplace, et
        // un rendu qui échoue ne la remet pas. Si le tampon des instances grandit pendant ce
        // rendu (chemins), ses liaisons tiennent l'ancien tampon et son contenu : elles restent
        // justes. Les calques gardent aussi leur préparation pendant une simple présentation.
        let kept = if self.keeps(scene) {
            self.kept_scene.take()
        } else {
            self.kept_scene = None;
            None
        };
        let kept = match kept {
            Some(kept) => kept,
            None => {
                let mut instances_end = 0;
                let bindings = self
                    .write_instances(scene, &mut instances_end)
                    .with_context(|| {
                        format!(
                            // BUBBLE: + les images teintées ou transformées.
                            "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites, {} polychrome effect sprites",
                            scene.paths.len(),
                            scene.shadows.len(),
                            scene.quads.len(),
                            scene.underlines.len(),
                            scene.monochrome_sprites.len(),
                            scene.subpixel_sprites.len(),
                            scene.polychrome_sprites.len(),
                            scene.polychrome_effect_sprites.len(),
                        )
                    })?;
                let layers = self.prepare_frame_opacity(
                    scene,
                    size,
                    premultiplied_alpha,
                    gamma_params,
                    &mut instances_end,
                )?;
                KeptScene {
                    generation: scene.generation(),
                    bindings,
                    instances_end,
                    layers,
                    opacity_revision: self.resources.opacity_revision,
                    surface_geometry_revision: crate::external::surface_geometry_revision(),
                }
            }
        };
        let mut instance_offset = kept.instances_end;

        let prepared_layers = &kept.layers;

        self.prepare_texture_bind_groups(scene);

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });
        let gpu_span = self
            .gpu_clock
            .as_ref()
            .and_then(|clock| clock.begin(&mut encoder));

        self.draw_scene_batches(
            &mut encoder,
            RenderTarget::Main(frame_view),
            scene,
            &kept.bindings,
            None,
            prepared_layers,
            0,
            &mut instance_offset,
            wgpu::LoadOp::Clear(clear_color),
            None,
        )?;

        if let (Some(clock), Some(span)) = (&self.gpu_clock, gpu_span) {
            clock.end(&mut encoder, span);
        }
        let submission = self
            .resources()
            .queue
            .submit(std::iter::once(encoder.finish()));
        if let (Some(clock), Some(span)) = (&self.gpu_clock, gpu_span) {
            clock.submitted(span);
        }
        // BUBBLE: gardée pour un rendu de la même scène close (numéro différent de 0).
        self.kept_scene = (kept.generation != 0).then_some(kept);
        Ok(submission)
    }

    // BUBBLE: les sous-scènes, leurs clips, leurs instances et leurs uniformes vont ensemble.
    fn prepare_frame_opacity(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        premultiplied_alpha: bool,
        gamma_params: GammaParams,
        instance_offset: &mut u64,
    ) -> Result<Vec<Option<PreparedOpacityLayer>>> {
        if scene.opacity_layers.is_empty() {
            return Ok(Vec::new());
        }
        let max_clips = self.max_rounded_clips_count();
        let mut combined_clips = std::mem::take(&mut self.combined_rounded_clips);
        combined_clips.clear();
        combined_clips.extend_from_slice(&scene.rounded_clips);
        let mut max_dims_by_depth = SmallVec::<[(u32, u32); 4]>::new();
        let mut has_paths_by_depth = SmallVec::<[bool; 4]>::new();
        let mut params_count = 0usize;
        let frame_rect = LayerRect {
            x: 0,
            y: 0,
            width: size.width.0 as u32,
            height: size.height.0 as u32,
        };
        let prepared = self.prepare_opacity_layers(
            scene,
            frame_rect,
            0,
            max_clips,
            instance_offset,
            &mut combined_clips,
            &mut max_dims_by_depth,
            &mut has_paths_by_depth,
            &mut params_count,
        );
        // Toujours remis dans `self` pour conserver la capacité même en cas d'erreur.
        self.write_rounded_clips_slice(&combined_clips);
        self.combined_rounded_clips = combined_clips;
        let prepared = prepared?;
        self.ensure_opacity_scratches(
            &max_dims_by_depth,
            &has_paths_by_depth,
            premultiplied_alpha,
            gamma_params,
        );
        self.ensure_opacity_params(params_count);
        self.write_opacity_params(&prepared, 0);
        Ok(prepared)
    }

    /// BUBBLE: ouvre une passe de rendu sur `view` et applique la découpe matérielle si le
    /// calque occupe une sous-région d'une texture hors écran plus grande.
    fn begin_target_pass<'a>(
        encoder: &'a mut wgpu::CommandEncoder,
        view: &'a wgpu::TextureView,
        label: &'static str,
        load: wgpu::LoadOp<wgpu::Color>,
        scissor: Option<(u32, u32)>,
    ) -> wgpu::RenderPass<'a> {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        if let Some((width, height)) = scissor {
            pass.set_scissor_rect(0, 0, width, height);
        }
        pass
    }

    /// BUBBLE: groupe de globales de `target` (surface principale ou texture hors écran d'un
    /// calque d'opacité).
    fn target_globals(&self, target: RenderTarget<'_>) -> &wgpu::BindGroup {
        match target {
            RenderTarget::Main(_) => &self.resources.globals_bind_group,
            RenderTarget::Scratch(depth) => {
                &self.resources.opacity_scratches[depth].globals_bind_group
            }
        }
    }

    /// BUBBLE: groupe de globales des chemins de `target`.
    fn target_path_globals(&self, target: RenderTarget<'_>) -> &wgpu::BindGroup {
        match target {
            RenderTarget::Main(_) => &self.resources.path_globals_bind_group,
            RenderTarget::Scratch(depth) => {
                &self.resources.opacity_scratches[depth].path_globals_bind_group
            }
        }
    }

    /// BUBBLE: vues intermédiaire et MSAA des chemins de `target`.
    fn target_path_views(
        &self,
        target: RenderTarget<'_>,
    ) -> (Option<&wgpu::TextureView>, Option<&wgpu::TextureView>) {
        match target {
            RenderTarget::Main(_) => (
                self.resources.path_intermediate_view.as_ref(),
                self.resources.path_msaa_view.as_ref(),
            ),
            RenderTarget::Scratch(depth) => {
                let scratch = &self.resources.opacity_scratches[depth];
                (
                    scratch.path_intermediate.as_ref().map(|(_, view)| view),
                    scratch.path_msaa.as_ref().map(|(_, view)| view),
                )
            }
        }
    }

    /// BUBBLE: encode tous les lots d'une scène (principale ou sous-scène de calque d'opacité)
    /// dans `target`. Les chemins et les calques d'opacité imbriqués ferment temporairement la
    /// passe courante avant de la rouvrir avec `LoadOp::Load` et le même `scissor`.
    #[allow(clippy::too_many_arguments)]
    fn draw_scene_batches(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: RenderTarget<'_>,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        paths_override: Option<&[Path<ScaledPixels>]>,
        prepared_layers: &[Option<PreparedOpacityLayer>],
        depth: usize,
        instance_offset: &mut u64,
        load: wgpu::LoadOp<wgpu::Color>,
        scissor: Option<(u32, u32)>,
    ) -> Result<()> {
        // Poignée `wgpu::TextureView` (comptage de références interne) : évite d'emprunter `self`
        // pendant la passe, pour laisser `draw_paths_from_intermediate` écrire des instances.
        let owned_scratch_view = match target {
            RenderTarget::Main(_) => None,
            RenderTarget::Scratch(scratch_depth) => {
                Some(self.resources.opacity_scratches[scratch_depth].view.clone())
            }
        };
        let pass_view: &wgpu::TextureView = match target {
            RenderTarget::Main(view) => view,
            RenderTarget::Scratch(_) => owned_scratch_view
                .as_ref()
                // INVARIANT: `owned_scratch_view` est posé juste au-dessus pour `Scratch`.
                .expect("scratch view cloned above"),
        };
        let paths_slice = paths_override.unwrap_or(&scene.paths);
        let pass_label = match target {
            RenderTarget::Main(_) => "main_pass",
            RenderTarget::Scratch(_) => "opacity_layer_pass",
        };
        let continued_label = match target {
            RenderTarget::Main(_) => "main_pass_continued",
            RenderTarget::Scratch(_) => "opacity_layer_pass_continued",
        };

        let mut pass = Self::begin_target_pass(encoder, pass_view, pass_label, load, scissor);

        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Quads(range) => self.draw_instances(
                    &instance_bindings.quads,
                    self.resources().pipelines.get(PipelineKind::Quads),
                    instance_range(range),
                    target,
                    &mut pass,
                ),
                PrimitiveBatch::Shadows(range) => self.draw_instances(
                    &instance_bindings.shadows,
                    self.resources().pipelines.get(PipelineKind::Shadows),
                    instance_range(range),
                    target,
                    &mut pass,
                ),
                PrimitiveBatch::Paths(range) => {
                    let paths = &paths_slice[range];
                    if paths.is_empty() {
                        continue;
                    }

                    drop(pass);
                    let rasterized =
                        self.draw_paths_to_intermediate(encoder, target, paths, instance_offset)?;

                    pass = Self::begin_target_pass(
                        encoder,
                        pass_view,
                        continued_label,
                        wgpu::LoadOp::Load,
                        scissor,
                    );

                    if rasterized {
                        self.draw_paths_from_intermediate(
                            target,
                            paths,
                            instance_offset,
                            &mut pass,
                        )?;
                    }
                }
                PrimitiveBatch::Underlines(range) => self.draw_instances(
                    &instance_bindings.underlines,
                    self.resources().pipelines.get(PipelineKind::Underlines),
                    instance_range(range),
                    target,
                    &mut pass,
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_sprites(
                        &instance_bindings.monochrome_sprites,
                        texture_id,
                        self.resources().pipelines.get(PipelineKind::MonoSprites),
                        instance_range(range),
                        target,
                        &mut pass,
                    )?;
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    self.draw_sprites(
                        &instance_bindings.subpixel_sprites,
                        texture_id,
                        self.resources().pipelines.subpixel_sprites(),
                        instance_range(range),
                        target,
                        &mut pass,
                    )?;
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_sprites(
                        &instance_bindings.polychrome_sprites,
                        texture_id,
                        self.resources().pipelines.get(PipelineKind::PolySprites),
                        instance_range(range),
                        target,
                        &mut pass,
                    )?;
                }
                // BUBBLE: images teintées ou transformées.
                PrimitiveBatch::PolychromeEffectSprites { texture_id, range } => {
                    // Un lot existe seulement si la scène a de ces sprites, donc si leur
                    // liaison a été écrite : l'autre cas serait un bug, signalé.
                    let Some(instances) = &instance_bindings.polychrome_effect_sprites else {
                        log::error!("effect sprite batch without instance binding");
                        continue;
                    };
                    self.draw_sprites(
                        instances,
                        texture_id,
                        self.resources()
                            .pipelines
                            .get(PipelineKind::PolyEffectSprites),
                        instance_range(range),
                        target,
                        &mut pass,
                    )?;
                }
                // BUBBLE: les textures du moteur de jeu, dessinées comme des sprites
                // polychromes (découpage, opacité, coins) ; les images CoreVideo de
                // macOS ne sont pas prises en charge par ce moteur.
                PrimitiveBatch::Surfaces(range) => self.draw_external_surfaces(
                    scene,
                    &instance_bindings.external_surfaces,
                    range,
                    target,
                    &mut pass,
                ),
                // BUBBLE: calques d'opacité de groupe. Chaque sous-scène est rendue dans la
                // texture hors écran de sa profondeur puis composée d'un seul bloc sur `target`.
                PrimitiveBatch::OpacityLayers(range) => {
                    for layer_index in range {
                        let Some(prepared) =
                            prepared_layers.get(layer_index).and_then(Option::as_ref)
                        else {
                            continue;
                        };
                        let child_scene_index = scene.opacity_layers[layer_index].scene_index;
                        let Some(child_scene) = scene.opacity_layer_scenes.get(child_scene_index)
                        else {
                            log::error!("opacity layer batch references missing child scene");
                            continue;
                        };

                        drop(pass);
                        self.draw_scene_batches(
                            encoder,
                            RenderTarget::Scratch(depth),
                            child_scene,
                            &prepared.bindings,
                            Some(&prepared.shifted_paths),
                            &prepared.children,
                            depth + 1,
                            instance_offset,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            Some((prepared.width, prepared.height)),
                        )?;

                        pass = Self::begin_target_pass(
                            encoder,
                            pass_view,
                            continued_label,
                            wgpu::LoadOp::Load,
                            scissor,
                        );
                        self.draw_opacity_layer_composite(
                            target,
                            depth,
                            prepared.params_offset,
                            &mut pass,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// BUBBLE: compose la texture hors écran de `scratch_depth` sur `target` à son opacité.
    fn draw_opacity_layer_composite(
        &self,
        target: RenderTarget<'_>,
        scratch_depth: usize,
        params_offset: u32,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let resources = self.resources();
        let Some(params_pool) = resources.opacity_params.as_ref() else {
            log::error!("opacity layer composite without params buffer");
            return;
        };
        let Some(scratch) = resources.opacity_scratches.get(scratch_depth) else {
            log::error!("opacity layer composite without scratch texture");
            return;
        };
        pass.set_pipeline(resources.pipelines.get(PipelineKind::OpacityLayer));
        pass.set_bind_group(0, self.target_globals(target), &[]);
        pass.set_bind_group(1, &params_pool.bind_group, &[params_offset]);
        pass.set_bind_group(2, &scratch.texture_bind_group, &[]);
        pass.draw(0..4, 0..1);
    }

    /// BUBBLE: vrai si `scene` est celle dont les instances sont encore au GPU (`KeptScene`).
    fn keeps(&self, scene: &Scene) -> bool {
        let generation = scene.generation();
        generation != 0
            && self.kept_scene.as_ref().is_some_and(|kept| {
                kept.generation == generation
                    && kept.opacity_revision == self.resources.opacity_revision
                    && kept.surface_geometry_revision
                        == crate::external::surface_geometry_revision()
            })
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        Ok(InstanceBindings {
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
            // BUBBLE: écrite seulement si la scène a des images à effets.
            polychrome_effect_sprites: if scene.polychrome_effect_sprites.is_empty() {
                None
            } else {
                Some(self.write_instance_binding(
                    "polychrome_effect_sprites_bind_group",
                    instance_offset,
                    &scene.polychrome_effect_sprites,
                )?)
            },
            external_surfaces: {
                // Sorti du renderer le temps de l'écriture (emprunt de `self`), sa capacité
                // reste acquise.
                let mut sprites = std::mem::take(&mut self.external_sprites);
                crate::external::write_surface_sprites(&scene.surfaces, &mut sprites);
                let binding = self.write_instance_binding(
                    "external_surfaces_bind_group",
                    instance_offset,
                    &sprites,
                );
                self.external_sprites = sprites;
                binding?
            },
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    /// BUBBLE: recueille toutes les textures d'atlas et surfaces externes utilisées par `scene` et
    /// ses calques d'opacité imbriqués, afin que `retain` ne lâche pas une ressource lue seulement
    /// dans un calque.
    fn collect_texture_ids(
        scene: &Scene,
        texture_ids: &mut Vec<AtlasTextureId>,
        external_ids: &mut Vec<ExternalTextureId>,
    ) {
        for batch in scene.batches() {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. }
                // BUBBLE: les images teintées ou transformées lisent le même atlas.
                | PrimitiveBatch::PolychromeEffectSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }
        for surface in &scene.surfaces {
            if let Some(id) = crate::external::surface_texture_id(surface)
                && !external_ids.contains(&id)
            {
                external_ids.push(id);
            }
        }
        for child in &scene.opacity_layer_scenes {
            Self::collect_texture_ids(child, texture_ids, external_ids);
        }
    }

    fn prepare_texture_bind_groups(&mut self, scene: &Scene) {
        self.active_atlas_textures.clear();
        self.active_external_textures.clear();
        Self::collect_texture_ids(
            scene,
            &mut self.active_atlas_textures,
            &mut self.active_external_textures,
        );

        self.resources
            .atlas_texture_bind_groups
            .retain(|texture_id, _| self.active_atlas_textures.contains(texture_id));

        for index in 0..self.active_atlas_textures.len() {
            let texture_id = self.active_atlas_textures[index];
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }

        // BUBBLE: même mise en cache par génération pour les surfaces externes du jeu.
        self.resources
            .external_surface_bind_groups
            .retain(|id, _| self.active_external_textures.contains(id));
        for index in 0..self.active_external_textures.len() {
            let id = self.active_external_textures[index];
            let Some(generation) = crate::external::surface_texture_generation(id) else {
                self.resources_mut()
                    .external_surface_bind_groups
                    .remove(&id);
                continue;
            };
            let is_current = self
                .resources()
                .external_surface_bind_groups
                .get(&id)
                .is_some_and(|cached| cached.texture_generation == generation);
            if is_current {
                continue;
            }
            let Some((bind_group, generation)) =
                crate::external::with_surface_texture_by_id(id, |view, generation| {
                    (
                        self.create_texture_bind_group("external_surface", view),
                        generation,
                    )
                })
            else {
                self.resources_mut()
                    .external_surface_bind_groups
                    .remove(&id);
                continue;
            };
            self.resources_mut().external_surface_bind_groups.insert(
                id,
                CachedTextureBindGroup {
                    texture_generation: generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        target: RenderTarget<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.target_globals(target), &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        target: RenderTarget<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.target_globals(target), &[]);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    /// BUBBLE: une surface par appel, chacune avec sa propre texture.
    fn draw_external_surfaces(
        &self,
        scene: &Scene,
        instances: &InstanceBinding,
        range: Range<usize>,
        target: RenderTarget<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let resources = self.resources();
        pass.set_pipeline(resources.pipelines.get(PipelineKind::PolySprites));
        pass.set_bind_group(0, self.target_globals(target), &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        for index in range {
            let Some(id) = crate::external::surface_texture_id(&scene.surfaces[index]) else {
                continue;
            };
            let Some(texture) = resources.external_surface_bind_groups.get(&id) else {
                continue;
            };
            let instance = instances.first_instance + index as u32;
            pass.set_bind_group(2, &texture.bind_group, &[]);
            pass.draw(0..4, instance..instance + 1);
        }
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    fn draw_paths_from_intermediate(
        &mut self,
        target: RenderTarget<'_>,
        paths: &[Path<ScaledPixels>],
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let first_path = &paths[0];
        let sprites: Vec<PathSprite> = if paths.last().map(|p| &p.order) == Some(&first_path.order)
        {
            paths
                .iter()
                .map(|p| PathSprite {
                    bounds: p.clipped_bounds(),
                })
                .collect()
        } else {
            let mut bounds = first_path.clipped_bounds();
            for path in paths.iter().skip(1) {
                bounds = bounds.union(&path.clipped_bounds());
            }
            vec![PathSprite { bounds }]
        };

        let Some(path_intermediate_view) = self.target_path_views(target).0.cloned() else {
            return Ok(());
        };
        let instances =
            self.write_instance_binding("path_sprites_bind_group", instance_offset, &sprites)?;
        let texture = self.create_texture_bind_group(
            "path_intermediate_texture_bind_group",
            &path_intermediate_view,
        );
        let resources = self.resources();
        pass.set_pipeline(resources.pipelines.get(PipelineKind::Paths));
        pass.set_bind_group(0, self.target_globals(target), &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        pass.draw(
            0..4,
            instances.first_instance..instances.first_instance + sprites.len() as u32,
        );
        Ok(())
    }

    fn draw_paths_to_intermediate(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: RenderTarget<'_>,
        paths: &[Path<ScaledPixels>],
        instance_offset: &mut u64,
    ) -> Result<bool> {
        let mut vertices = Vec::new();
        for path in paths {
            let bounds = path.clipped_bounds();
            vertices.extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                xy_position: v.xy_position,
                st_position: v.st_position,
                color: path.color,
                bounds,
            }));
        }

        if vertices.is_empty() {
            return Ok(false);
        }

        let vertex_binding = self.write_instance_binding(
            "path_rasterization_bind_group",
            instance_offset,
            &vertices,
        )?;

        let (Some(path_intermediate_view), msaa_view) = self.target_path_views(target) else {
            return Ok(false);
        };

        let (target_view, resolve_target) = if let Some(msaa_view) = msaa_view {
            (msaa_view, Some(path_intermediate_view))
        } else {
            (path_intermediate_view, None)
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("path_rasterization_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            pass.set_pipeline(
                self.resources()
                    .pipelines
                    .get(PipelineKind::PathRasterization),
            );
            pass.set_bind_group(0, self.target_path_globals(target), &[]);
            pass.set_bind_group(1, &vertex_binding.bind_group, &[]);
            // The path rasterization shader loads records by vertex index
            // rather than instance index, so the allocation's base shifts the
            // vertex range here.
            pass.draw(
                vertex_binding.first_instance
                    ..vertex_binding.first_instance + vertices.len() as u32,
                0..1,
            );
        }

        Ok(true)
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let data = unsafe { Self::instance_bytes(instances) };
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = (data.len() as u64).max(16);
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) = if self.uses_webgl_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        };
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_webgl_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => resources.queue.write_buffer(buffer, offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: match &resources.instance_data {
                        InstanceData::Storage(buffer) => {
                            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer,
                                offset,
                                size: NonZeroU64::new(size),
                            })
                        }
                        InstanceData::Texture { view, .. } => {
                            wgpu::BindingResource::TextureView(view)
                        }
                    },
                }],
            });
        Ok(InstanceBinding {
            bind_group,
            first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        let uses_webgl_instance_data = self.uses_webgl_instance_data;
        let resources = self.resources_mut();
        if uses_webgl_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
        Ok(())
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        // BUBBLE: l'état vit dans `share`, que l'autorité de récupération tient aussi ; même
        // effet que l'amont.
        let unconfigured = match self.share.state.replace(RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
        self.share.state.replace(unconfigured);
        // Drop intermediate textures since they reference the old surface size.
        if let Some(mut core) = self.core_mut() {
            core.resources.invalidate_intermediate_textures();
        }
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let target = SurfaceTarget::Window(window_handle.as_raw());
        let surface = target.create(instance)?;

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match self.share.state.replace(RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        // BUBBLE: la nouvelle surface se configure au prochain dessin (`configure_surface`), et
        // c'est sa fenêtre qui sert désormais à la recréer.
        self.health.mark_stale();
        self.surface_missing = false;
        self.target = Some(target);
        core.resources.invalidate_intermediate_textures();
        self.share
            .state
            .replace(RendererState::Ready { surface, core });

        Ok(())
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.share.state.replace(RendererState::Released);
        // BUBBLE: une fenêtre fermée ne refait plus ses ressources.
        self.share.generation.set(0);
        self.destroyed = true;
        #[cfg(not(target_family = "wasm"))]
        {
            self.target = None;
        }
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    ///
    /// BUBBLE: le device des ressources de ce renderer. Vrai de la perte jusqu'à ce que ce
    /// renderer ait refait ses ressources sur le device suivant (`follow_device`).
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// BUBBLE: fait avancer la récupération puis aligne ce renderer sur le device en service.
    /// Rend `true` quand il vient de refaire ses ressources : son atlas est vide, la frame que
    /// la plateforme s'apprête à demander doit être redessinée en entier. Coût quand il n'y a
    /// rien à faire : une lecture atomique et deux lectures locales au fil. La plateforme
    /// l'appelle à chaque signal de frame, avant de demander la frame ; `draw` le refait pour
    /// celles qui ne l'appellent pas.
    #[cfg(not(target_family = "wasm"))]
    pub fn follow_device(&mut self) -> bool {
        matches!(self.sync_device(), DeviceSync::Rebuilt)
    }

    #[cfg(not(target_family = "wasm"))]
    fn sync_device(&mut self) -> DeviceSync {
        crate::recovery::pump();
        let Some(generation) = crate::recovery::ready_generation() else {
            return DeviceSync::Waiting;
        };
        if self.share.generation.get() == generation {
            return DeviceSync::Current;
        }
        if self.destroyed || self.health.paused(surface_health::now) {
            return DeviceSync::Waiting;
        }
        let begun = std::time::Instant::now();
        match self.rebuild_for_device() {
            Ok(()) => {
                // Une ligne par fenêtre et par device : ce que la reprise coûte au fil de l'UI.
                log::info!(
                    "window resources rebuilt for GPU device {generation} in {:.0} ms",
                    begun.elapsed().as_secs_f64() * 1000.0
                );
                DeviceSync::Rebuilt
            }
            // Un échec ici ne concerne que cette fenêtre : mêmes paliers qu'un incident de sa
            // surface, les autres fenêtres ne l'attendent pas.
            Err(error) => {
                self.repair_after(&SurfaceIncident::Failed(format!(
                    "rebuilding the window for the new GPU device: {error:#}"
                )));
                DeviceSync::Waiting
            }
        }
    }

    /// BUBBLE: refait les ressources de cette fenêtre sur le device en service : surface sur la
    /// nouvelle instance, atlas, pipelines. Chaque fenêtre le fait à son tour, quand elle
    /// dessine : une fenêtre minimisée ou cachée le fera en redevenant visible.
    #[cfg(not(target_family = "wasm"))]
    fn rebuild_for_device(&mut self) -> anyhow::Result<()> {
        let gpu_context = self
            .context
            .as_ref()
            .context("renderer without a shared GPU context")?;
        let context = gpu_context.borrow();
        let context = context.as_ref().context("GPU context released")?;
        let target = self
            .target
            .as_ref()
            .context("renderer without a window to create a surface for")?;

        // L'ancienne surface d'abord (déjà lâchée après une perte ; encore là pour un retour à
        // la carte d'origine) : une fenêtre n'a qu'une swapchain.
        self.share.state.replace(RendererState::Released);
        self.share.generation.set(0);
        let surface = target.create(&context.instance)?;
        context.check_compatible_with_surface(&surface)?;
        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;

        self.atlas.handle_device_lost(context);
        let mut core = WgpuRendererCore::new(
            context,
            // L'atlas de la fenêtre, que GPUI tient aussi : le même avant et après.
            Arc::clone(&self.atlas),
            surface_config.format,
            surface_config.alpha_mode,
        );
        core.is_bgr = self.is_bgr;

        self.surface_config = surface_config;
        self.transparent_alpha_mode = transparent_alpha_mode;
        self.opaque_alpha_mode = opaque_alpha_mode;
        self.max_texture_size = context.device.limits().max_texture_dimension_2d;
        self.device_errors = Arc::clone(context.errors());
        self.share
            .state
            .replace(RendererState::Ready { surface, core });
        self.share.generation.set(context.generation());
        self.share.presented.set(0);
        // Surface neuve : configurée au dessin qui suit.
        self.health = SurfaceHealth::new(true);
        self.surface_missing = false;
        Ok(())
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true, then request another frame.
    ///
    /// BUBBLE: la récupération n'appartient plus à la fenêtre qui dessine la première. L'amont
    /// recréait ici le contexte sur le fil de l'UI (énumération et création du device, 300 ms
    /// par essai), fenêtre par fenêtre, et une fenêtre qui ne dessinait pas gardait l'ancien
    /// device. L'autorité (`recovery`) le fait hors de ce fil ; cet appel ne fait que suivre
    /// (`follow_device`) et rend `Ok` tant que le device suivant n'est pas là, sans rien
    /// écrire au journal. `window` ne sert plus : le renderer garde la sienne.
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, _window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        if self.follow_device() {
            self.needs_redraw = true;
        }
        Ok(())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
struct HeadlessRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl HeadlessRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<HeadlessRenderTarget>,
    observed_error_generation: u64,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        let atlas = Arc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            wgpu::CompositeAlphaMode::Opaque,
        );

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        let texture = self
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_target = Some(HeadlessRenderTarget { texture, view });
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let view = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?
            .view
            .clone();
        self.core
            .render_frame(scene, &view, size, false, wgpu::Color::BLACK)?;
        Ok(())
    }

    /// Copies the current render target back to the CPU.
    /// BUBBLE: la relecture vit dans `WgpuRendererCore::read_rgba`, partagée avec la capture
    /// des fenêtres.
    fn read_image(&mut self) -> anyhow::Result<image::RgbaImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let image = self
            .core
            .read_rgba(&target.texture, self.context.errors())?;
        self.check_gpu_errors()?;
        Ok(image)
    }
}

/// BUBBLE: relecture d'une cible de rendu, sortie de `WgpuHeadlessRenderer` pour servir aussi
/// à la capture des fenêtres (`WgpuRenderer::render_to_image`). Pas sur le web : l'attente
/// bloquante du GPU n'y existe pas.
#[cfg(not(target_family = "wasm"))]
impl WgpuRendererCore {
    /// Copies `texture` back to the CPU as RGBA, blocking until the GPU has finished. Dimensions
    /// come from the texture itself, so the copy can never disagree with what was rendered.
    fn read_rgba(
        &self,
        texture: &wgpu::Texture,
        errors: &DeviceErrorState,
    ) -> anyhow::Result<image::RgbaImage> {
        // Quatre octets par pixel, en BGRA ou RGBA : tout autre format donnerait une image
        // fausse sans erreur.
        let format = texture.format();
        anyhow::ensure!(
            matches!(
                format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
            ),
            "readback of {format:?} is not supported"
        );
        let width = texture.width();
        let height = texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Readback row size overflowed"))?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| anyhow::anyhow!("Readback padded row size overflowed"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| anyhow::anyhow!("Readback buffer size overflowed"))?;
        anyhow::ensure!(
            buffer_size <= self.resources.device.limits().max_buffer_size,
            "Readback buffer size {buffer_size} exceeds maximum buffer size {}",
            self.resources.device.limits().max_buffer_size
        );
        let readback_buffer = self
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                // BUBBLE: après une perte ou une expiration, la capture a déjà rendu l'erreur.
                let _ = sender.send(result);
            });
        // BUBBLE: éviter l'attente si la soumission a déjà vu la perte. Si poll la découvre,
        // le patch wgpu rend DeviceLost et conserve le rappel de récupération.
        anyhow::ensure!(!errors.device_lost(), "GPU device lost before the readback");
        self.resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| {
                anyhow::anyhow!("Failed to wait for rendering before readback: {error}")
            })?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| anyhow::anyhow!("Failed to receive readback mapping result: {error}"))?
            .map_err(|error| anyhow::anyhow!("Failed to map readback buffer: {error}"))?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .map_err(|_| anyhow::anyhow!("Readback image size exceeds addressable memory"))?;
        // Les pixels de l'image rendue à l'appelant, sans le bourrage des rangées : une
        // allocation par capture (comme le tampon de relecture), jamais dans la boucle de frame.
        let mut pixels = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            pixels.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if format == wgpu::TextureFormat::Bgra8Unorm {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }

        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("Failed to create image from readback pixel data"))
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.render(scene, size)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

/// BUBBLE: réglages de texte que la plateforme lit sur le système (DirectWrite sous Windows),
/// comme le faisait le moteur Direct3D 11 de Zed. Sans eux, ceux par défaut de Zed. `Copy` :
/// quelques scalaires, recopiés dans les paramètres de rendu de chaque renderer.
#[derive(Clone, Copy, Debug)]
pub struct PlatformTextRendering {
    pub gamma_ratios: [f32; 4],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
}

static PLATFORM_TEXT_RENDERING: std::sync::OnceLock<PlatformTextRendering> =
    std::sync::OnceLock::new();

/// BUBBLE: à appeler avant la première fenêtre ; seul le premier appel compte.
pub fn set_platform_text_rendering(params: PlatformTextRendering) {
    PLATFORM_TEXT_RENDERING.get_or_init(|| params);
}

struct RenderingParameters {
    path_sample_count: u32,
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new(adapter: &wgpu::Adapter, surface_format: wgpu::TextureFormat) -> Self {
        use std::env;

        let format_features = adapter.get_texture_format_features(surface_format);
        let path_sample_count = [4, 2, 1]
            .into_iter()
            .find(|&n| format_features.flags.sample_count_supported(n))
            .unwrap_or(1);

        // BUBBLE: réglages de texte du système quand la plateforme les fournit.
        if let Some(platform) = PLATFORM_TEXT_RENDERING.get() {
            return Self {
                path_sample_count,
                gamma_ratios: platform.gamma_ratios,
                grayscale_enhanced_contrast: platform.grayscale_enhanced_contrast,
                subpixel_enhanced_contrast: platform.subpixel_enhanced_contrast,
            };
        }

        let gamma = env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            path_sample_count,
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite,
        PolychromeEffectSprite, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite, Underline,
        linear_color_stop, linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    /// BUBBLE: le mode demandé s'il est offert ; sous OpenGL, et sous Vulkan pour Windows,
    /// `Mailbox` devient `Immediate` (jamais d'attente du vblank par fenêtre) ; `Fifo` sinon.
    #[test]
    fn present_mode_keeps_the_request_or_maps_mailbox_to_immediate_under_gl() {
        use wgpu::{Backend, PresentMode};
        let dx12 = [
            PresentMode::Fifo,
            PresentMode::Mailbox,
            PresentMode::Immediate,
        ];
        let gl = [PresentMode::Fifo, PresentMode::Immediate];
        let mailbox = Some(PresentMode::Mailbox);
        assert_eq!(
            present_mode(mailbox, &dx12, Backend::Dx12),
            PresentMode::Mailbox
        );
        assert_eq!(
            present_mode(mailbox, &gl, Backend::Gl),
            PresentMode::Immediate
        );
        let vulkan_without_mailbox = if cfg!(target_os = "windows") {
            PresentMode::Immediate
        } else {
            PresentMode::Fifo
        };
        assert_eq!(
            present_mode(mailbox, &gl, Backend::Vulkan),
            vulkan_without_mailbox
        );
        assert_eq!(
            present_mode(mailbox, &gl, Backend::Metal),
            PresentMode::Fifo
        );
        assert_eq!(
            present_mode(mailbox, &[PresentMode::Fifo], Backend::Gl),
            PresentMode::Fifo
        );
        assert_eq!(present_mode(None, &gl, Backend::Gl), PresentMode::Fifo);
        assert_eq!(
            present_mode(Some(PresentMode::Fifo), &gl, Backend::Gl),
            PresentMode::Fifo
        );
    }

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(target_os = "linux")]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    #[cfg(target_os = "linux")]
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    #[cfg(target_os = "linux")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "linux")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    #[cfg(target_os = "linux")]
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_captures_each_requested_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, forcing readback to strip copy-row padding.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let too_large = renderer.core.max_texture_size as i32 + 1;

        for size in [
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    /// BUBBLE: les textures intermédiaires des chemins n'existent que pour les scènes qui en ont.
    /// Une scène sans chemin ne les crée pas ; un chemin qui arrive après coup les crée à la
    /// taille de la cible et se dessine comme sur un renderer qui l'a dessiné d'emblée ; une
    /// autre taille avec des chemins les refait.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn path_textures_exist_only_for_scenes_with_paths() -> anyhow::Result<()> {
        use gpui::{ContentMask, Path, Quad, Scene, point, px, size};

        fn target(width: i32, height: i32) -> Size<DevicePixels> {
            size(DevicePixels(width), DevicePixels(height))
        }
        fn scene(with_path: bool) -> Scene {
            let bounds = Bounds {
                origin: point(px(0.), px(0.)),
                size: size(px(96.), px(48.)),
            }
            .scale(1.);
            let mut scene = Scene::default();
            scene.insert_primitive(Quad {
                order: 0,
                border_style: gpui::BorderStyle::Solid,
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::blue().into(),
                border_color: gpui::blue(),
                corner_radii: gpui::Corners::default(),
                border_widths: gpui::Edges::default(),
            });
            if with_path {
                // Un carré de 4 à 28, en deux triangles.
                let mut path = Path::new(point(px(4.), px(4.)));
                path.line_to(point(px(28.), px(4.)));
                path.line_to(point(px(28.), px(28.)));
                path.line_to(point(px(4.), px(28.)));
                path.order = 1;
                path.content_mask = ContentMask {
                    bounds: Bounds {
                        origin: point(px(0.), px(0.)),
                        size: size(px(96.), px(48.)),
                    },
                };
                path.color = gpui::red().into();
                scene.insert_primitive(path.scale(1.));
            }
            scene.finish();
            scene
        }
        fn intermediate(renderer: &WgpuHeadlessRenderer) -> Option<(u32, u32)> {
            renderer
                .core
                .resources
                .path_intermediate_texture
                .as_ref()
                .map(|texture| (texture.width(), texture.height()))
        }
        fn is_red(image: &image::RgbaImage, x: u32, y: u32) -> bool {
            let [red, green, blue, _] = image.get_pixel(x, y).0;
            red > 250 && green < 5 && blue < 5
        }

        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.render(&scene(false), target(64, 32))?;
        assert_eq!(intermediate(&renderer), None);
        let plain = renderer.read_image()?;
        assert!(!is_red(&plain, 16, 16));

        renderer.render(&scene(true), target(64, 32))?;
        assert_eq!(intermediate(&renderer), Some((64, 32)));
        let late = renderer.read_image()?;
        assert!(is_red(&late, 16, 16) && !is_red(&late, 40, 16));
        let mut direct = WgpuHeadlessRenderer::new()?;
        direct.render(&scene(true), target(64, 32))?;
        assert_eq!(late.as_raw(), direct.read_image()?.as_raw());

        renderer.render(&scene(true), target(96, 48))?;
        assert_eq!(intermediate(&renderer), Some((96, 48)));
        let resized = renderer.read_image()?;
        assert_eq!(resized.dimensions(), (96, 48));
        assert!(is_red(&resized, 16, 16) && !is_red(&resized, 60, 40));

        // BUBBLE: une frame sans chemin libère les textures intermédiaires (et leur MSAA), et le
        // retour d'un chemin les recrée à l'identique.
        renderer.render(&scene(false), target(96, 48))?;
        assert_eq!(intermediate(&renderer), None);
        assert!(renderer.core.resources.path_msaa_texture.is_none());
        renderer.render(&scene(true), target(96, 48))?;
        assert_eq!(intermediate(&renderer), Some((96, 48)));
        assert_eq!(renderer.read_image()?.as_raw(), resized.as_raw());
        Ok(())
    }

    /// BUBBLE: découpe arrondie héritée, sur un vrai device. Un fond bleu dans un conteneur
    /// arrondi, un fond rouge dans un second conteneur emboîté : les coins du premier sont
    /// vides, son arc est anticrénelé, ses bords droits et son intérieur sont intacts, et le
    /// rouge est coupé par l'arc du second. Une scène rejouée (`Scene::replay`, vue en cache),
    /// dont les indices diffèrent, donne la même image ; de même une table plus grande que la
    /// capacité de départ du tampon.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn inherited_rounded_clips_cut_corners_only() -> anyhow::Result<()> {
        use gpui::{ContentMask, Corners, Quad, RoundedClipShape, Scene, point, size};

        const EMPTY: [u8; 4] = [0, 0, 0, 255];
        const BLUE: [u8; 4] = [0, 0, 255, 255];
        const RED: [u8; 4] = [255, 0, 0, 255];

        fn area(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
            Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(width), ScaledPixels(height)),
            }
        }
        fn shape(bounds: Bounds<ScaledPixels>, radius: f32) -> RoundedClipShape {
            let radius = ScaledPixels(radius);
            RoundedClipShape {
                bounds,
                corner_radii: Corners {
                    top_left: radius,
                    top_right: radius,
                    bottom_right: radius,
                    bottom_left: radius,
                },
            }
        }
        fn fill(bounds: Bounds<ScaledPixels>, color: gpui::Hsla, rounded_clip: u32) -> Quad {
            let mut quad = Quad {
                order: 0,
                border_style: gpui::BorderStyle::Solid,
                bounds,
                content_mask: ContentMask { bounds },
                background: color.into(),
                border_color: color,
                corner_radii: Corners::default(),
                border_widths: gpui::Edges::default(),
            };
            quad.set_rounded_clip(rounded_clip);
            quad
        }
        /// Un fond dans une fenêtre de rayon 24, avec ou sans un habillage de même boîte et
        /// de rayon 17 entre les deux.
        fn wrapped(with_wrapper: bool) -> Scene {
            // Au seuil de la règle : (24 - 17)² = 49 pour 2 x 24 = 48.
            let window = shape(area(0., 0., 64., 64.), 24.);
            let wrapper = shape(area(0., 0., 64., 64.), 17.);
            assert!(window.makes_redundant(&wrapper));
            let mut scene = Scene::default();
            let mut clip = scene.push_rounded_clip(window, 0);
            if with_wrapper {
                clip = scene.push_rounded_clip(wrapper, clip);
            }
            scene.insert_primitive(fill(area(0., 0., 64., 64.), gpui::blue(), clip));
            scene.finish();
            scene
        }
        /// `filler` clips sans rapport d'abord, pour décaler les indices.
        fn nested(filler: u64) -> Scene {
            let mut scene = Scene::default();
            for _ in 0..filler {
                scene.push_rounded_clip(shape(area(0., 0., 1., 1.), 0.5), 0);
            }
            let outer = scene.push_rounded_clip(shape(area(0., 0., 64., 64.), 16.), 0);
            let inner = scene.push_rounded_clip(shape(area(8., 8., 48., 48.), 24.), outer);
            scene.insert_primitive(fill(area(0., 0., 64., 64.), gpui::blue(), outer));
            scene.insert_primitive(fill(area(8., 8., 48., 48.), gpui::red(), inner));
            scene.finish();
            scene
        }
        fn close(actual: [u8; 4], expected: [u8; 4]) -> bool {
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3)
        }

        let target = size(DevicePixels(64), DevicePixels(64));
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let original = nested(0);
        renderer.render(&original, target)?;
        let image = renderer.read_image()?;
        let pixel = |x: u32, y: u32| image.get_pixel(x, y).0;

        // Coins du conteneur extérieur (rayon 16) : rien n'y est dessiné.
        for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63), (2, 2)] {
            assert!(
                close(pixel(x, y), EMPTY),
                "corner ({x}, {y}): {:?}",
                pixel(x, y)
            );
        }
        // Bords droits, et intérieur de l'arc dans le carré de coin : intacts.
        for (x, y) in [(32, 0), (0, 32), (63, 32), (32, 63), (16, 0), (4, 12)] {
            assert!(
                close(pixel(x, y), BLUE),
                "edge ({x}, {y}): {:?}",
                pixel(x, y)
            );
        }
        // Le pixel (4, 4) est à cheval sur l'arc (couverture 0,24) : ni vide ni plein.
        let [_, _, blue, _] = pixel(4, 4);
        assert!((20..=120).contains(&blue), "antialiased edge: {blue}");
        // Le rouge est coupé par le cercle du conteneur intérieur (rayon 24), pas par son
        // rectangle : son coin montre le bleu du dessous, son centre et son bord droit restent.
        assert!(close(pixel(9, 9), BLUE), "inner corner: {:?}", pixel(9, 9));
        assert!(
            close(pixel(32, 32), RED),
            "inner centre: {:?}",
            pixel(32, 32)
        );
        assert!(close(pixel(8, 32), RED), "inner edge: {:?}", pixel(8, 32));

        let mut replayed = Scene::default();
        replayed.push_rounded_clip(shape(area(0., 0., 1., 1.), 0.5), 0);
        replayed.replay(0..original.len(), &original);
        replayed.finish();
        assert_ne!(
            replayed.quads[0].rounded_clip(),
            original.quads[0].rounded_clip()
        );
        renderer.render(&replayed, target)?;
        assert_eq!(renderer.read_image()?.as_raw(), image.as_raw());

        renderer.render(&nested(INITIAL_ROUNDED_CLIPS), target)?;
        assert!(renderer.core.rounded_clips_capacity > INITIAL_ROUNDED_CLIPS);
        assert_eq!(renderer.read_image()?.as_raw(), image.as_raw());

        // `RoundedClipShape::makes_redundant` : l'habillage que la fenêtre rend superflu peut
        // quitter la chaîne sans qu'un pixel change, bord anticrénelé compris.
        renderer.render(&wrapped(true), target)?;
        let with_wrapper = renderer.read_image()?;
        renderer.render(&wrapped(false), target)?;
        assert_eq!(renderer.read_image()?.as_raw(), with_wrapper.as_raw());
        Ok(())
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathRasterizationVertex>(), 26 * 4);
        assert_eq!(std::mem::size_of::<PathSprite>(), 4 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
        // BUBBLE: `load_poly_effect_sprite` de `shaders_webgl.wgsl` lit 40 mots.
        assert_eq!(std::mem::size_of::<PolychromeEffectSprite>(), 40 * 4);
    }

    /// BUBBLE: la structure WGSL de la transmission par tampon de stockage a les mêmes
    /// positions que la structure Rust écrite telle quelle.
    #[test]
    fn storage_effect_sprite_layout_matches_rust() {
        use std::mem::offset_of;

        let module =
            naga::front::wgsl::parse_str(STORAGE_BUFFER_SHADERS).expect("shader should parse");
        let (span, offsets) = module
            .types
            .iter()
            .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                (Some(name), naga::TypeInner::Struct { members, span })
                    if name == "PolychromeEffectSprite" =>
                {
                    Some((
                        *span,
                        members
                            .iter()
                            .map(|member| member.offset)
                            .collect::<Vec<_>>(),
                    ))
                }
                _ => None,
            })
            .expect("PolychromeEffectSprite should be declared");
        let color = offset_of!(PolychromeEffectSprite, color) as u32;
        assert_eq!(
            offsets,
            [
                offset_of!(PolychromeEffectSprite, order) as u32,
                offset_of!(PolychromeEffectSprite, opacity) as u32,
                offset_of!(PolychromeEffectSprite, texture_id) as u32,
                offset_of!(PolychromeEffectSprite, tile_id) as u32,
                offset_of!(PolychromeEffectSprite, rounded_clip) as u32,
                offset_of!(PolychromeEffectSprite, tile_bounds) as u32,
                offset_of!(PolychromeEffectSprite, bounds) as u32,
                offset_of!(PolychromeEffectSprite, content_mask) as u32,
                offset_of!(PolychromeEffectSprite, corner_radii) as u32,
                color,
                color + 24,
                offset_of!(PolychromeEffectSprite, transformation) as u32,
            ]
        );
        assert_eq!(span as usize, std::mem::size_of::<PolychromeEffectSprite>());
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        // BUBBLE: `mut`, pour poser le clip arrondi hérité dans le mot de bourrage du fond.
        let mut quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };
        quad.set_rounded_clip(34);

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                // BUBBLE: le mot de bourrage du fond (`texel6.w` de `load_quad`) porte le clip.
                34,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }

    /// BUBBLE: l'entrée de la table des clips arrondis a les mêmes positions en WGSL (les deux
    /// transmissions) qu'en Rust, d'où elle est envoyée telle quelle ; les constantes écrites
    /// des deux côtés sont égales ; le quad lit son clip dans le mot de bourrage de son fond.
    /// Lu dans le module compilé par naga, pas dans le texte du shader.
    #[test]
    fn rounded_clip_layout_matches_shader() {
        use std::mem::offset_of;

        fn members(module: &naga::Module, wanted: &str) -> (u32, Vec<u32>) {
            module
                .types
                .iter()
                .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                    (Some(name), naga::TypeInner::Struct { members, span }) if name == wanted => {
                        Some((*span, members.iter().map(|member| member.offset).collect()))
                    }
                    _ => None,
                })
                .expect("struct should be declared")
        }
        fn constant(module: &naga::Module, wanted: &str) -> u32 {
            let (_, constant) = module
                .constants
                .iter()
                .find(|(_, constant)| constant.name.as_deref() == Some(wanted))
                .expect("constant should be declared");
            match module.global_expressions[constant.init] {
                naga::Expression::Literal(naga::Literal::U32(value)) => value,
                ref other => panic!("{wanted} is not a u32 literal: {other:?}"),
            }
        }

        let storage =
            naga::front::wgsl::parse_str(STORAGE_BUFFER_SHADERS).expect("shader should parse");
        let webgl = naga::front::wgsl::parse_str(WEBGL_SHADERS).expect("shader should parse");
        for module in [&storage, &webgl] {
            let (span, offsets) = members(module, "RoundedClip");
            assert_eq!(span as u64, ROUNDED_CLIP_SIZE);
            let shape = offset_of!(RoundedClip, shape) as u32;
            let parent = offset_of!(RoundedClip, parent) as u32;
            assert_eq!(
                offsets,
                [
                    shape + offset_of!(gpui::RoundedClipShape, bounds) as u32,
                    shape + offset_of!(gpui::RoundedClipShape, corner_radii) as u32,
                    parent,
                    parent + 4,
                    parent + 8,
                    parent + 12,
                ]
            );
            assert_eq!(
                constant(module, "MAX_ROUNDED_CLIP_DEPTH") as usize,
                gpui::MAX_ROUNDED_CLIP_DEPTH
            );
        }

        // Le tableau uniforme de WebGL2 : sa taille est celle que le renderer annonce à la
        // scène, et il tient dans ce qu'un tampon uniforme garantit (16 Kio).
        assert_eq!(
            u64::from(constant(&webgl, "WEBGL_ROUNDED_CLIPS")),
            WEBGL_ROUNDED_CLIPS
        );
        let table = webgl
            .global_variables
            .iter()
            .find(|(_, variable)| variable.name.as_deref() == Some("rounded_clips"))
            .map(|(_, variable)| &webgl.types[variable.ty].inner)
            .expect("the uniform table should be declared");
        match table {
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(length),
                stride,
            } => {
                assert!(matches!(
                    webgl.types[*base].inner,
                    naga::TypeInner::Vector {
                        size: naga::VectorSize::Quad,
                        scalar: naga::Scalar::U32,
                    }
                ));
                assert_eq!(*stride, 16);
                assert_eq!(
                    u64::from(length.get()) * u64::from(*stride),
                    WEBGL_ROUNDED_CLIPS * ROUNDED_CLIP_SIZE
                );
            }
            other => panic!("the uniform table is not a sized array: {other:?}"),
        }
        assert!(WEBGL_ROUNDED_CLIPS * ROUNDED_CLIP_SIZE <= 16 << 10);

        // Le clip du quad : le dernier mot de son fond, en Rust comme en WGSL.
        let mut quad = Quad::default();
        quad.set_rounded_clip(0x5A5A_5A5A);
        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        let (background_span, _) = members(&storage, "Background");
        let (_, quad_offsets) = members(&storage, "Quad");
        let pad_word = (quad_offsets[4] + background_span) as usize / 4 - 1;
        assert_eq!(
            words.iter().position(|word| *word == 0x5A5A_5A5A),
            Some(pad_word)
        );
    }

    /// BUBBLE: `OpacityLayerParams` a les mêmes positions en WGSL (stockage et WebGL2) qu'en Rust.
    #[test]
    fn opacity_layer_params_layout_matches_shader() {
        use std::mem::offset_of;

        for source in [STORAGE_BUFFER_SHADERS, WEBGL_SHADERS] {
            let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
            let (span, offsets) = module
                .types
                .iter()
                .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                    (Some(name), naga::TypeInner::Struct { members, span })
                        if name == "OpacityLayerParams" =>
                    {
                        Some((*span, members.iter().map(|m| m.offset).collect::<Vec<_>>()))
                    }
                    _ => None,
                })
                .expect("OpacityLayerParams should be declared");
            assert_eq!(span as usize, std::mem::size_of::<OpacityLayerParams>());
            assert_eq!(
                offsets,
                [
                    offset_of!(OpacityLayerParams, bounds) as u32,
                    offset_of!(OpacityLayerParams, uv_max) as u32,
                    offset_of!(OpacityLayerParams, opacity) as u32,
                    offset_of!(OpacityLayerParams, pad) as u32,
                ]
            );
        }
    }

    /// BUBBLE: deux primitives opaques superposées dans un calque d'opacité à 0,5 se composent
    /// d'un bloc (aucune transparence du fond rouge sous le carré vert), un calque imbriqué compose
    /// aussi sans fuite, et la frame suivante sans calque libère les textures hors écran.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn opacity_layer_composes_group_without_bleed_and_releases_at_rest() -> anyhow::Result<()> {
        use gpui::{ContentMask, Corners, Quad, Scene, point, size};

        fn area(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
            Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(width), ScaledPixels(height)),
            }
        }
        fn fill(bounds: Bounds<ScaledPixels>, color: gpui::Hsla) -> Quad {
            Quad {
                order: 0,
                border_style: gpui::BorderStyle::Solid,
                bounds,
                content_mask: ContentMask { bounds },
                background: color.into(),
                border_color: color,
                corner_radii: Corners::default(),
                border_widths: gpui::Edges::default(),
            }
        }
        fn close(actual: [u8; 4], expected: [u8; 4]) -> bool {
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3)
        }

        let target = size(DevicePixels(64), DevicePixels(64));
        let full_mask = ContentMask {
            bounds: area(0., 0., 64., 64.),
        };

        let mut scene = Scene::default();
        scene.insert_primitive(fill(area(0., 0., 64., 64.), gpui::blue()));

        // Sous-scène du calque d'opacité 0,5 : rouge en dessous, vert au-dessus.
        let mut child = scene.take_opacity_scene();
        child.insert_primitive(fill(area(16., 16., 32., 32.), gpui::red()));
        child.insert_primitive(fill(area(24., 24., 16., 16.), gpui::rgb(0x00ff00).into()));
        // Calque imbriqué (opacité 0,5 dans 0,5 = 0,25) en blanc dans un coin du carré rouge.
        let mut nested = child.take_opacity_scene();
        nested.insert_primitive(fill(area(18., 38., 6., 6.), gpui::white()));
        child.push_opacity_layer(nested, 0.5, full_mask);
        scene.push_opacity_layer(child, 0.5, full_mask);
        scene.finish();

        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.render(&scene, target)?;
        let image = renderer.read_image()?;
        let pixel = |x: u32, y: u32| image.get_pixel(x, y).0;

        // Hors calque : bleu pur.
        assert!(
            close(pixel(4, 4), [0, 0, 255, 255]),
            "outside: {:?}",
            pixel(4, 4)
        );
        // Rouge seul à 0,5 sur bleu : (128, 0, 128).
        assert!(
            close(pixel(18, 18), [128, 0, 128, 255]),
            "red only: {:?}",
            pixel(18, 18)
        );
        // Vert opaque sur rouge dans le même calque à 0,5 sur bleu : (0, 128, 128), ZÉRO rouge.
        assert!(
            close(pixel(32, 32), [0, 128, 128, 255]),
            "green over red without bleed: {:?}",
            pixel(32, 32)
        );
        // Blanc à 0,5 sur rouge dans le calque (1, 0.5, 0.5), puis à 0,5 sur bleu : (128, 64, 191).
        assert!(
            close(pixel(20, 40), [128, 64, 191, 255]),
            "nested white over red over blue: {:?}",
            pixel(20, 40)
        );
        assert_eq!(renderer.core.resources.opacity_scratches.len(), 2);
        assert!(renderer.core.resources.opacity_params.is_some());

        // BUBBLE: une autre présentation garde la préparation des deux calques.
        assert!(renderer.core.keeps(&scene));
        renderer.render(&scene, target)?;
        assert_eq!(renderer.read_image()?, image);

        let cropped_target = size(DevicePixels(40), DevicePixels(40));
        renderer.render(&scene, cropped_target)?;
        let cropped = renderer.read_image()?;
        assert_eq!(
            cropped,
            image::imageops::crop_imm(&image, 0, 0, 40, 40).to_image()
        );
        renderer.render(&scene, target)?;
        assert_eq!(renderer.read_image()?, image);

        // BUBBLE: une reconfiguration invalide la préparation de la même scène.
        renderer.core.resources.invalidate_intermediate_textures();
        assert!(!renderer.core.keeps(&scene));
        renderer.render(&scene, target)?;
        assert_eq!(renderer.read_image()?, image);

        // Frame suivante sans calque d'opacité : 0 octet conservé au repos.
        let mut plain = Scene::default();
        plain.insert_primitive(fill(area(0., 0., 64., 64.), gpui::blue()));
        plain.finish();
        renderer.render(&plain, target)?;
        assert!(renderer.core.resources.opacity_scratches.is_empty());
        assert!(renderer.core.resources.opacity_params.is_none());
        Ok(())
    }

    /// BUBBLE: le cache de `BindGroup` des surfaces externes évite de recréer un groupe à chaque
    /// frame, mais suit immédiatement un `replace` à taille constante (même si `KeptScene` est
    /// réutilisé) et retire l'entrée quand la texture est lâchée.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn external_surface_bind_group_cache_follows_replace_and_drop() -> anyhow::Result<()> {
        use gpui::{
            ContentMask, Corners, ExternalTexturePaint, PaintSurface, Quad, Scene, SurfaceContent,
            point, size,
        };

        fn solid_texture(gpu: &crate::ExternalGpu, pixel: [u8; 4]) -> wgpu::Texture {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("external_cache_test"),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let pixels = [pixel; 16].concat();
            gpu.queue.write_texture(
                texture.as_image_copy(),
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: Some(4),
                },
                wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
            );
            texture
        }

        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.context.publish();
        let gpu = crate::external_gpu().ok_or_else(|| anyhow::anyhow!("no published device"))?;
        let target = size(DevicePixels(32), DevicePixels(32));

        let mut ext =
            crate::ExternalTexture::register(&gpu, &solid_texture(&gpu, [255, 0, 0, 255]))?;
        let id = ext.id();
        let bounds = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: size(ScaledPixels(32.), ScaledPixels(32.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::black().into(),
            ..Default::default()
        });
        scene.insert_primitive(PaintSurface {
            order: 1,
            bounds,
            content_mask: ContentMask { bounds },
            content: SurfaceContent::ExternalTexture(ExternalTexturePaint {
                texture: id,
                source: Bounds {
                    origin: point(0., 0.),
                    size: size(1., 1.),
                },
                corner_radii: Corners::default(),
                opacity: 1.,
            }),
            rounded_clip: 0,
        });
        scene.finish();

        renderer.render(&scene, target)?;
        assert_eq!(
            renderer.core.resources.external_surface_bind_groups.len(),
            1
        );
        let red = renderer.read_image()?;
        assert_eq!(red.get_pixel(16, 16).0, [255, 0, 0, 255]);

        // Remplacement à taille constante : la même scène (`KeptScene`) doit afficher le bleu.
        ext.replace(&gpu, &solid_texture(&gpu, [0, 0, 255, 255]))?;
        assert!(renderer.core.keeps(&scene));
        renderer.render(&scene, target)?;
        assert_eq!(
            renderer.core.resources.external_surface_bind_groups.len(),
            1
        );
        let blue = renderer.read_image()?;
        assert_eq!(blue.get_pixel(16, 16).0, [0, 0, 255, 255]);

        // Après retrait de la texture externe, le cache se vide et le fond noir reparaît.
        drop(ext);
        renderer.render(&scene, target)?;
        assert!(
            renderer
                .core
                .resources
                .external_surface_bind_groups
                .is_empty()
        );
        let black = renderer.read_image()?;
        assert_eq!(black.get_pixel(16, 16).0, [0, 0, 0, 255]);
        crate::external::lose_gpu();
        Ok(())
    }
}
