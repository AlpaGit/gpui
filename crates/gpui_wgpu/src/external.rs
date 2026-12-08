//! BUBBLE: textures dessinées hors de GPUI (le moteur de jeu) et affichées par l'élément
//! `surface`, ordonnées, découpées, arrondies et fondues comme une image de l'UI.
//!
//! Le jeu dessine avec le device et la file de commandes de GPUI ([`external_gpu`]), dans
//! la même file : ses commandes, soumises avant le dessin de la frame, sont donc exécutées
//! avant elle. Tout se passe sur le fil de l'UI (le seul qui touche wgpu dans le navigateur),
//! d'où un état local au fil : hors de ce fil, [`external_gpu`] rend `None`.
//!
//! Contrat des textures : 2D, un échantillon, format filtrable non sRGB (la scène écrit en
//! `Rgba8Unorm`, comme l'UI), couleurs en alpha droit comme les images de GPUI.
//!
//! Une image n'utilise qu'une génération du device, de la scène du jeu à sa composition : le
//! registre ne contient que des textures de la génération en service (vidé à chaque
//! changement, inscription refusée sinon), une fenêtre ne compose que si ses propres ressources
//! sont à cette génération (`WgpuRenderer::follow_device`), et la génération ne change que sur
//! ce fil, entre deux frames (`recovery`).

use std::{cell::RefCell, marker::PhantomData, mem::ManuallyDrop, sync::Arc};

use anyhow::{Result, ensure};
use gpui::{
    AtlasTextureId, AtlasTextureKind, AtlasTile, Bounds, DevicePixels, ExternalTextureId,
    ExternalTexturePaint, PaintSurface, PolychromeSprite, Size, SurfaceContent, TileId, point,
    size,
};

const ADAPTER_TEXTURE_FORMATS: wgpu::Features =
    wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;

/// Les niveaux MSAA propres au matériel sont optionnels. Le repli GL utilise les
/// niveaux garantis par le contrat WebGPU, même si l’adaptateur annonce l’extension.
pub(crate) fn adapter_texture_formats(
    backend: wgpu::Backend,
    available: wgpu::Features,
) -> wgpu::Features {
    if backend == wgpu::Backend::Gl {
        wgpu::Features::empty()
    } else {
        available & ADAPTER_TEXTURE_FORMATS
    }
}

/// BUBBLE: vrai lorsque les pipelines doivent être créés sur le fil du contexte (WebGPU dans le
/// navigateur, ou repli OpenGL / ANGLE où wgpu-hal n'a qu'un contexte pris sous verrou ;
/// KNOWLEDGE « Repli OpenGL : un seul contexte »).
pub fn pipelines_on_context_thread(backend: wgpu::Backend) -> bool {
    cfg!(target_family = "wasm") || backend == wgpu::Backend::Gl
}

/// Le device et la file de commandes que GPUI dessine. `generation` change quand le device
/// est recréé : les ressources créées avec l'ancien sont à recréer, et le résultat d'un travail
/// de fond lancé avec l'ancien est à jeter (sa génération n'est plus celle d'[`external_gpu`]).
///
/// `Clone` : le jeu garde le device entre les frames pour créer et dessiner ses ressources ;
/// le registre, local au fil derrière un `RefCell`, ne peut pas le prêter au-delà d'un appel.
/// Un clone partage les poignées wgpu avec GPUI.
#[derive(Clone)]
pub struct ExternalGpu {
    pub(crate) adapter: wgpu::Adapter,
    /// `Arc` : partagé avec le contexte, l'atlas et le renderer de GPUI (types de
    /// `WgpuContext`), and safe to pass to a background thread creating pipelines.
    pub device: Arc<wgpu::Device>,
    /// `Arc` : même partage que `device`.
    pub queue: Arc<wgpu::Queue>,
    pub generation: u64,
}

impl ExternalGpu {
    /// BUBBLE: vrai lorsque les pipelines de ce device doivent être créés sur le fil du contexte
    /// (`pipelines_on_context_thread`).
    pub fn pipelines_on_context_thread(&self) -> bool {
        pipelines_on_context_thread(self.device.adapter_info().backend)
    }

    /// Capacités communes à l'adaptateur et au contrat du device. Sans l'extension
    /// des formats, on garde les niveaux garantis que l'adaptateur annonce aussi.
    pub fn texture_format_features(
        &self,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureFormatFeatures {
        let mut supported = self.adapter.get_texture_format_features(format);
        let features = self.device.features();
        if !features.contains(ADAPTER_TEXTURE_FORMATS) {
            let guaranteed = format.guaranteed_format_features(features);
            supported.flags &= guaranteed.flags;
            supported.allowed_usages &= guaranteed.allowed_usages;
        }
        supported
    }

    /// Fait `work`, un travail GPU du jeu, et lui rend ses propres erreurs GPU : une erreur de
    /// validation ou de mémoire levée par `work` sur ce fil devient son échec, au lieu d'aller
    /// au gestionnaire du device partagé, où personne ne saurait à qui elle revient. À poser
    /// autour de chaque travail du jeu sur ce device : un envoi sur un fil de fond, le dessin
    /// d'une image sur le fil de l'UI. Les portées de wgpu sont une pile par fil, à vider dans
    /// l'ordre : `work` ne garde rien d'ouvert après son retour, c'est cette fonction qui
    /// ouvre et ferme.
    ///
    /// Coût par appel : 140 à 160 ns mesurées (`ErrorScopes`).
    #[cfg(not(target_family = "wasm"))]
    pub fn checked<R>(&self, work: impl FnOnce() -> Result<R>) -> Result<R> {
        let scopes = crate::error_scopes::ErrorScopes::push(&self.device);
        let result = work();
        match (scopes.pop(), result) {
            (None, result) => result,
            (Some(error), Ok(_)) => Err(anyhow::anyhow!("erreur GPU : {error}")),
            (Some(error), Err(failure)) => Err(failure.context(format!("erreur GPU : {error}"))),
        }
    }

    /// BUBBLE: dans le navigateur, les portées d'erreur de WebGPU ne se lisent qu'en asynchrone :
    /// `work` tourne tel quel, et ses erreurs GPU vont au gestionnaire du device, journalisées.
    #[cfg(target_family = "wasm")]
    pub fn checked<R>(&self, work: impl FnOnce() -> Result<R>) -> Result<R> {
        work()
    }
}

/// Une texture du jeu affichable par l'élément `surface`. Elle quitte l'affichage quand la
/// poignée est lâchée, et à chaque changement de device (le jeu la remplace alors).
pub struct ExternalTexture {
    id: ExternalTextureId,
    size: Size<DevicePixels>,
    /// Liée au fil de l'UI, comme le registre.
    _ui_thread: PhantomData<*const ()>,
}

impl ExternalTexture {
    /// Enregistre une texture créée avec `gpu`. Le registre en crée la vue entière, gardée
    /// jusqu'au dessin : une vue fournie par le jeu pourrait viser un seul mip ou une couche,
    /// ce que wgpu ne laisse pas vérifier.
    pub fn register(gpu: &ExternalGpu, texture: &wgpu::Texture) -> Result<Self> {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let (view, size) = validate(&state, gpu, texture)?;
            state.next_id += 1;
            let id = ExternalTextureId(state.next_id);
            // Compteur sur 64 bits à incrément modulaire (2^64 renouvellements avant retour) :
            // distinct entre deux créations ou remplacements consécutifs.
            state.next_view_generation = state.next_view_generation.wrapping_add(1);
            let view_generation = state.next_view_generation;
            state.textures.push(Registered {
                id,
                view,
                size,
                view_generation,
            });
            Ok(Self {
                id,
                size,
                _ui_thread: PhantomData,
            })
        })
    }

    /// Remplace le contenu (nouvelle taille, nouveau device) en gardant l'identifiant.
    pub fn replace(&mut self, gpu: &ExternalGpu, texture: &wgpu::Texture) -> Result<()> {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let (view, size) = validate(&state, gpu, texture)?;
            // Compteur sur 64 bits à incrément modulaire (2^64 renouvellements avant retour) :
            // distinct entre deux créations ou remplacements consécutifs.
            state.next_view_generation = state.next_view_generation.wrapping_add(1);
            let view_generation = state.next_view_generation;
            // Le registre a pu être vidé par un changement de device : on réinscrit.
            let size_changed = match state
                .textures
                .iter_mut()
                .find(|texture| texture.id == self.id)
            {
                Some(texture) => {
                    let size_changed = texture.size != size;
                    texture.view = view;
                    texture.size = size;
                    texture.view_generation = view_generation;
                    size_changed
                }
                None => {
                    state.textures.push(Registered {
                        id: self.id,
                        view,
                        size,
                        view_generation,
                    });
                    true
                }
            };
            if size_changed {
                state.geometry_revision = state.geometry_revision.wrapping_add(1);
            }
            self.size = size;
            Ok(())
        })
    }

    pub fn id(&self) -> ExternalTextureId {
        self.id
    }

    /// Taille de la texture en pixels.
    pub fn size(&self) -> Size<DevicePixels> {
        self.size
    }
}

impl Drop for ExternalTexture {
    fn drop(&mut self) {
        STATE.with(|state| {
            state
                .borrow_mut()
                .textures
                .retain(|texture| texture.id != self.id);
        });
    }
}

struct Registered {
    id: ExternalTextureId,
    view: wgpu::TextureView,
    size: Size<DevicePixels>,
    /// BUBBLE: change à chaque `register` ou `replace` pour invalider le `BindGroup` mis en cache
    /// dans `WgpuResources`.
    view_generation: u64,
}

#[derive(Default)]
struct State {
    gpu: Option<ExternalGpu>,
    next_id: u64,
    /// BUBBLE: compteur de révision de vue sur 64 bits (incrément modulaire `wrapping_add`, 2^64
    /// renouvellements avant retour) pour invalider le cache des `BindGroup` de surfaces.
    next_view_generation: u64,
    /// BUBBLE: une tuile déjà écrite doit être recalculée si sa texture change de taille.
    geometry_revision: u64,
    /// Une poignée de textures (carte, aperçus) : un tableau parcouru bat une table de
    /// hachage, et ne s'agrandit qu'à l'enregistrement, jamais pendant le dessin.
    textures: Vec<Registered>,
    /// Rappels du jeu ([`watch_external_gpu`]) : un par application en pratique.
    watchers: Vec<Watcher>,
    next_watch: u64,
    /// Abonnements lâchés pendant qu'un changement était annoncé.
    unwatched: Vec<u64>,
}

struct Watcher {
    id: u64,
    /// En boîte : la fermeture du jeu, gardée tant que son abonnement vit.
    callback: Box<dyn FnMut(ExternalGpuEvent)>,
}

/// Ce qui arrive au device que le jeu partage avec GPUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalGpuEvent {
    /// Le device est perdu ou va être remplacé : [`external_gpu`] rend `None`. Le jeu lâche
    /// tout de suite ce qu'il a créé avec, device et file compris, qu'il soit en train de
    /// dessiner ou non : sous Direct3D 12, la carte ne rend un device qu'une fois l'ancien
    /// entièrement lâché.
    Lost,
    /// Un device est en service, à cette génération : le jeu recrée ses ressources.
    Ready { generation: u64 },
}

/// Abonnement aux changements du device ; le lâcher le retire.
pub struct ExternalGpuWatch {
    id: u64,
    /// Lié au fil de l'UI, comme le registre.
    _ui_thread: PhantomData<*const ()>,
}

impl Drop for ExternalGpuWatch {
    fn drop(&mut self) {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let before = state.watchers.len();
            state.watchers.retain(|watcher| watcher.id != self.id);
            if state.watchers.len() == before {
                // Le rappel est sorti du registre le temps d'une annonce (`announce`).
                state.unwatched.push(self.id);
            }
        });
    }
}

/// Appelle `callback` sur le fil de l'UI à chaque changement du device partagé. Le rappel
/// reçoit l'événement après que le registre l'a appliqué : il peut appeler [`external_gpu`]
/// et lâcher ou enregistrer des textures. Il part du passage de l'autorité de récupération,
/// donc parfois pendant que la plateforme prépare le dessin d'une fenêtre et tient son
/// renderer : il ne doit ni ouvrir, ni fermer, ni dessiner, ni capturer une fenêtre lui-même.
/// Il note et diffère (une tâche, comme `gpu_watch` de bubble-app). Sans lui, le jeu ne voit
/// un changement qu'en dessinant : une vue cachée ou une fenêtre minimisée garderait l'ancien
/// device.
pub fn watch_external_gpu(callback: impl FnMut(ExternalGpuEvent) + 'static) -> ExternalGpuWatch {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.next_watch += 1;
        let id = state.next_watch;
        state.watchers.push(Watcher {
            id,
            callback: Box::new(callback),
        });
        ExternalGpuWatch {
            id,
            _ui_thread: PhantomData,
        }
    })
}

/// Annonce `event` aux rappels du jeu, sortis du registre le temps de l'appel : un rappel peut
/// rappeler ce module (lire le device, lâcher une texture, s'abonner, se désabonner).
fn announce(event: ExternalGpuEvent) {
    let mut watchers = STATE.with(|state| std::mem::take(&mut state.borrow_mut().watchers));
    for watcher in &mut watchers {
        (watcher.callback)(event);
    }
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let unwatched = std::mem::take(&mut state.unwatched);
        watchers.retain(|watcher| !unwatched.contains(&watcher.id));
        // Les abonnements pris pendant l'annonce sont déjà dans le registre : ils suivent.
        watchers.append(&mut state.watchers);
        state.watchers = watchers;
    });
}

impl State {
    fn texture(&self, id: ExternalTextureId) -> Option<&Registered> {
        self.textures.iter().find(|texture| texture.id == id)
    }
}

thread_local! {
    /// Jamais détruit en fin de fil : la file de commandes lit des variables locales au fil
    /// en se détruisant (même piège que `WgpuContext::new_headless`).
    static STATE: ManuallyDrop<RefCell<State>> = ManuallyDrop::new(RefCell::new(State::default()));
}

/// Le device de GPUI, une fois la première fenêtre ouverte et tant qu'il n'est pas perdu.
/// Clone d'[`ExternalGpu`] : voir son `Clone`.
pub fn external_gpu() -> Option<ExternalGpu> {
    STATE.with(|state| state.borrow().gpu.clone())
}

/// BUBBLE: les vues et le contenu peuvent changer sans toucher aux instances de surface.
pub(crate) fn surface_geometry_revision() -> u64 {
    STATE.with(|state| state.borrow().geometry_revision)
}

/// Une texture enregistrée doit venir du device courant et se lire comme les images de l'UI :
/// une texture invalide ferait rejeter toute la frame de la fenêtre par wgpu.
fn validate(
    state: &State,
    gpu: &ExternalGpu,
    texture: &wgpu::Texture,
) -> Result<(wgpu::TextureView, Size<DevicePixels>)> {
    let current = state.gpu.as_ref().map(|current| current.generation);
    ensure!(
        current == Some(gpu.generation),
        "texture créée sur un device remplacé ou perdu (génération {}, en service {:?})",
        gpu.generation,
        current,
    );
    ensure!(
        texture
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING),
        "texture sans l'usage TEXTURE_BINDING"
    );
    ensure!(
        texture.dimension() == wgpu::TextureDimension::D2,
        "texture {:?}, 2D attendue",
        texture.dimension()
    );
    ensure!(
        texture.sample_count() == 1,
        "texture à {} échantillons : enregistrer la cible résolue",
        texture.sample_count()
    );
    let format = texture.format();
    ensure!(
        !format.has_srgb_suffix(),
        "format sRGB {format:?} : la scène écrit en Rgba8Unorm, comme l'UI"
    );
    ensure!(
        matches!(
            format.sample_type(None, Some(gpu.device.features())),
            Some(wgpu::TextureSampleType::Float { filterable: true })
        ),
        "format {format:?} non filtrable"
    );
    let extent = texture.size();
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Ok((
        view,
        size(
            DevicePixels(extent.width as i32),
            DevicePixels(extent.height as i32),
        ),
    ))
}

/// Un nouveau device remplace l'ancien : le jeu le voit à sa génération, celle du contexte
/// (`WgpuContext::generation`), et à l'annonce faite à ses rappels.
pub(crate) fn set_gpu(context: &crate::WgpuContext) {
    publish_gpu(ExternalGpu {
        // Partage avec le contexte qui les crée : voir les champs d'`ExternalGpu`.
        adapter: context.adapter.clone(),
        device: Arc::clone(&context.device),
        queue: Arc::clone(&context.queue),
        generation: context.generation(),
    });
}

fn publish_gpu(gpu: ExternalGpu) {
    let generation = gpu.generation;
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.textures.clear();
        state.gpu = Some(gpu);
    });
    announce(ExternalGpuEvent::Ready { generation });
}

/// Le device est perdu : le registre lâche ses références et [`external_gpu`] rend `None`,
/// puis le jeu, prévenu par ses rappels, lâche les siennes. Sous Direct3D 12, un seul device
/// existe par carte : le pilote n'en recrée un qu'une fois l'ancien entièrement libéré. Pas sur
/// le web, où le contexte perdu ne se récupère pas (la page se recharge).
#[cfg(not(target_family = "wasm"))]
pub(crate) fn lose_gpu() {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.gpu = None;
        state.textures.clear();
    });
    announce(ExternalGpuEvent::Lost);
}

fn external_paint(surface: &PaintSurface) -> Option<&ExternalTexturePaint> {
    match &surface.content {
        SurfaceContent::ExternalTexture(paint) => Some(paint),
        #[allow(unreachable_patterns, reason = "ImageBuffer n'existe que sous macOS")]
        _ => None,
    }
}

/// BUBBLE: identifiant de texture externe d'une surface, s'il s'agit d'une texture du jeu.
pub(crate) fn surface_texture_id(surface: &PaintSurface) -> Option<ExternalTextureId> {
    external_paint(surface).map(|paint| paint.texture)
}

/// BUBBLE: génération de vue courante de `id`, ou `None` si la texture a été lâchée ou vidée par
/// une perte du device.
pub(crate) fn surface_texture_generation(id: ExternalTextureId) -> Option<u64> {
    STATE.with(|state| {
        state
            .borrow()
            .texture(id)
            .map(|texture| texture.view_generation)
    })
}

/// BUBBLE: appelle `f` avec la vue et la génération courante de `id`, si la texture est encore
/// enregistrée. Utilisé seulement lors d'un enregistrement ou d'un `replace` pour remplir le cache
/// de `BindGroup` du renderer.
pub(crate) fn with_surface_texture_by_id<R>(
    id: ExternalTextureId,
    f: impl FnOnce(&wgpu::TextureView, u64) -> R,
) -> Option<R> {
    STATE.with(|state| {
        state
            .borrow()
            .texture(id)
            .map(|texture| f(&texture.view, texture.view_generation))
    })
}

/// Écrit dans `sprites` une instance de sprite polychrome par surface, au même indice : la
/// tuile est la partie visible de la texture, le shader en déduit les coordonnées à partir de
/// la texture liée. Une surface sans texture du jeu garde une instance vide, jamais dessinée.
/// `sprites` est le tableau du renderer, réutilisé d'une frame à l'autre.
pub(crate) fn write_surface_sprites(
    surfaces: &[PaintSurface],
    sprites: &mut Vec<PolychromeSprite>,
) {
    sprites.clear();
    STATE.with(|state| {
        let state = state.borrow();
        sprites.extend(surfaces.iter().map(|surface| {
            let paint = external_paint(surface);
            let texture_size = paint
                .and_then(|paint| state.texture(paint.texture))
                .map(|texture| texture.size)
                .unwrap_or_default();
            let tile_bounds = paint.map_or_else(Bounds::default, |paint| {
                // Comme `paint_image` : origine et taille arrondies, puis bornées à la texture,
                // pour qu'une moitié de texture impaire n'étale pas son texel de bord.
                let axis = |origin: f32, length: f32, extent: DevicePixels| {
                    let start = ((origin * extent.0 as f32).round() as i32).clamp(0, extent.0);
                    let length = ((length * extent.0 as f32).round() as i32)
                        .min(extent.0 - start)
                        .max(0);
                    (DevicePixels(start), DevicePixels(length))
                };
                let (x, width) = axis(
                    paint.source.origin.x,
                    paint.source.size.width,
                    texture_size.width,
                );
                let (y, height) = axis(
                    paint.source.origin.y,
                    paint.source.size.height,
                    texture_size.height,
                );
                Bounds {
                    origin: point(x, y),
                    size: size(width, height),
                }
            });
            PolychromeSprite {
                order: surface.order,
                // Le clip arrondi hérité de la surface, lu par le shader des sprites.
                rounded_clip: surface.rounded_clip,
                tile: AtlasTile {
                    texture_id: AtlasTextureId {
                        index: 0,
                        kind: AtlasTextureKind::Polychrome,
                    },
                    tile_id: TileId(0),
                    padding: 0,
                    bounds: tile_bounds,
                },
                grayscale: false.into(),
                opacity: paint.map_or(0.0, |paint| paint.opacity),
                bounds: surface.bounds,
                content_mask: surface.content_mask,
                corner_radii: paint.map_or_else(Default::default, |paint| paint.corner_radii),
            }
        }));
    });
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;
    use crate::WgpuContext;

    #[test]
    fn adapter_texture_formats_never_extend_gl() {
        let features = ADAPTER_TEXTURE_FORMATS;
        assert!(adapter_texture_formats(wgpu::Backend::Gl, features).is_empty());
        assert!(adapter_texture_formats(wgpu::Backend::Dx12, wgpu::Features::empty()).is_empty());
        assert_eq!(
            adapter_texture_formats(wgpu::Backend::Dx12, features),
            ADAPTER_TEXTURE_FORMATS
        );
    }

    // BUBBLE: vérifie que seul le repli OpenGL / ANGLE force la création des pipelines sur le fil
    // du contexte sur bureau, sans toucher à D3D12, Vulkan ni Metal.
    #[test]
    fn pipelines_on_context_thread_matches_backend() {
        assert!(pipelines_on_context_thread(wgpu::Backend::Gl));
        assert!(!pipelines_on_context_thread(wgpu::Backend::Dx12));
        assert!(!pipelines_on_context_thread(wgpu::Backend::Vulkan));
        assert!(!pipelines_on_context_thread(wgpu::Backend::Metal));
    }

    fn texture(device: &wgpu::Device, width: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("external_test"),
            size: wgpu::Extent3d {
                width,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// Le registre ne garde que des textures de la génération en service : une perte le vide,
    /// le résultat tardif d'un travail lancé avec l'ancien device est refusé, et le jeu est
    /// prévenu de chaque changement tant que son abonnement vit.
    #[test]
    fn registry_follows_the_device_generation() -> anyhow::Result<()> {
        let (context, _) = WgpuContext::new_headless()?;
        let events = Rc::new(RefCell::new(Vec::new()));
        let watch = watch_external_gpu({
            let events = Rc::clone(&events);
            move |event| events.borrow_mut().push(event)
        });
        // Le device partagé des tests peut avoir été publié sur un autre fil : ici aussi.
        context.publish();
        let generation = context.generation();
        let old = external_gpu().ok_or_else(|| anyhow::anyhow!("no published device"))?;
        assert_eq!(old.generation, generation);
        let image = texture(&old.device, 4);
        let mut registered = ExternalTexture::register(&old, &image)?;
        assert!(with_registered(registered.id()));
        let id = registered.id();
        let revision = surface_geometry_revision();
        let gen0 = surface_texture_generation(id).expect("registered texture generation");
        registered.replace(&old, &texture(&old.device, 4))?;
        assert_eq!(surface_geometry_revision(), revision);
        let gen1 = surface_texture_generation(id).expect("replaced texture generation");
        assert_ne!(gen1, gen0);
        registered.replace(&old, &texture(&old.device, 8))?;
        assert_eq!(registered.id(), id);
        assert_eq!(surface_geometry_revision(), revision + 1);
        let gen2 = surface_texture_generation(id).expect("resized texture generation");
        assert_ne!(gen2, gen1);

        lose_gpu();
        assert!(external_gpu().is_none());
        assert!(!with_registered(registered.id()));
        assert!(surface_texture_generation(id).is_none());
        assert!(ExternalTexture::register(&old, &image).is_err());

        // Le device suivant : ce qui vient de l'ancienne génération reste refusé.
        publish_gpu(ExternalGpu {
            generation: generation + 1,
            ..old.clone()
        });
        assert!(ExternalTexture::register(&old, &image).is_err());
        let current = external_gpu().ok_or_else(|| anyhow::anyhow!("no published device"))?;
        assert_eq!(current.generation, generation + 1);
        registered.replace(&current, &image)?;
        assert_eq!(registered.id(), id);
        assert_eq!(surface_geometry_revision(), revision + 2);

        drop(watch);
        lose_gpu();
        assert_eq!(
            *events.borrow(),
            [
                ExternalGpuEvent::Ready { generation },
                ExternalGpuEvent::Lost,
                ExternalGpuEvent::Ready {
                    generation: generation + 1
                },
            ]
        );
        Ok(())
    }

    fn with_registered(id: ExternalTextureId) -> bool {
        STATE.with(|state| state.borrow().texture(id).is_some())
    }

    /// Une erreur GPU du travail du jeu lui revient et n'atteint pas le gestionnaire d'erreurs
    /// du device partagé avec l'interface.
    #[test]
    fn game_gpu_errors_return_to_the_game() -> anyhow::Result<()> {
        let (context, _) = WgpuContext::new_headless()?;
        context.publish();
        let gpu = external_gpu().ok_or_else(|| anyhow::anyhow!("no published device"))?;
        let unattributed = context.errors().current_generation();

        let failed = gpu.checked(|| {
            // Largeur nulle : erreur de validation de wgpu.
            texture(&gpu.device, 0);
            Ok(())
        });
        assert!(failed.is_err_and(|error| format!("{error:#}").contains("erreur GPU")));
        assert_eq!(gpu.checked(|| Ok(texture(&gpu.device, 4).width()))?, 4);
        assert_eq!(context.errors().current_generation(), unattributed);
        Ok(())
    }
}
