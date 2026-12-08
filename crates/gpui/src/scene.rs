// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, Edges, Hsla, Pixels,
    Point, Radians, ScaledPixels, Size, bounds_tree::BoundsTree, point,
};
// BUBBLE: tuile aplatie de l'image à effets, capacité de la table des clips arrondis.
use crate::{DevicePixels, TileId};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::{
    fmt::Debug,
    iter::Peekable,
    ops::{Add, Range, Sub},
    slice,
};

#[allow(non_camel_case_types, unused)]
#[expect(missing_docs)]
pub type PathVertex_ScaledPixels = PathVertex<ScaledPixels>;

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

/// BUBBLE: nombre d'ancêtres arrondis qu'un fragment applique (`rounded_clip_coverage` de
/// `shaders.wgsl`, à tenir égal) : au-delà, les plus proches seulement, et le rectangle du
/// `ContentMask` pour tous.
pub const MAX_ROUNDED_CLIP_DEPTH: usize = 4;

/// BUBBLE: forme d'un conteneur à coins arrondis qui découpe ses descendants (`overflow: hidden`
/// et `border-radius` en CSS), en pixels de l'appareil. Le rectangle reste porté par le
/// `ContentMask` de chaque primitive ; la forme n'y ajoute que ses coins. `Copy` : huit
/// flottants, copiés dans la table de la scène.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
pub struct RoundedClipShape {
    /// Boîte dont les coins sont arrondis.
    pub bounds: Bounds<ScaledPixels>,
    /// Rayons, bornés à la demi-taille de la boîte (`Window::with_rounded_content_mask`).
    pub corner_radii: Corners<ScaledPixels>,
}

impl RoundedClipShape {
    /// Vrai si la forme peut retirer un pixel à `bounds` : il entre dans le quadrant d'un coin
    /// arrondi (la zone, ouverte vers l'extérieur de la boîte, où le shader mesure l'arc,
    /// `rounded_clip_coverage`) et y dépasse la couverture pleine, à plus de `rayon - 0,5` du
    /// centre de l'arc. Hors de là, la forme couvre tout de 1. Quadrant ouvert comme dans le
    /// shader : le rectangle du masque peut dépasser la boîte d'un pixel (`cover_bounds`
    /// contre `snap_bounds`), et ce pixel-là doit être coupé aussi.
    pub fn cuts_into(&self, bounds: &Bounds<ScaledPixels>) -> bool {
        let left = self.bounds.origin.x.0;
        let top = self.bounds.origin.y.0;
        let right = left + self.bounds.size.width.0;
        let bottom = top + self.bounds.size.height.0;
        let radii = &self.corner_radii;
        let x0 = bounds.origin.x.0;
        let y0 = bounds.origin.y.0;
        let x1 = x0 + bounds.size.width.0;
        let y1 = y0 + bounds.size.height.0;
        let (top_left, top_right) = (radii.top_left.0, radii.top_right.0);
        let (bottom_right, bottom_left) = (radii.bottom_right.0, radii.bottom_left.0);
        // `toward_x`, `toward_y` : de combien `bounds` avance du centre de l'arc vers le coin
        // de la boîte. Son point le plus loin du centre est ce coin-là de `bounds`.
        let cut = |radius: f32, toward_x: f32, toward_y: f32| {
            let full = (radius - 0.5).max(0.);
            radius > 0.
                && toward_x > 0.
                && toward_y > 0.
                && toward_x * toward_x + toward_y * toward_y > full * full
        };
        cut(top_left, left + top_left - x0, top + top_left - y0)
            || cut(top_right, x1 - (right - top_right), top + top_right - y0)
            || cut(
                bottom_right,
                x1 - (right - bottom_right),
                y1 - (bottom - bottom_right),
            )
            || cut(
                bottom_left,
                left + bottom_left - x0,
                y1 - (bottom - bottom_left),
            )
    }

    /// Vrai si `inner`, un conteneur de même boîte emboîté dans celui-ci, ne retire aucun pixel
    /// que cette forme ne retire déjà en entier : `inner` peut alors porter l'indice de cette
    /// forme au lieu d'allonger la chaîne. Pixel pour pixel, pas seulement en géométrie : le
    /// shader multiplie les couvertures, donc partout où l'arc d'`inner` couvre moins de 1 (à
    /// plus de `rayon - 0,5` de son centre), cette forme doit couvrir 0 (à plus de
    /// `rayon + 0,5` du sien). Le point le plus défavorable est au bout de l'arc d'`inner`,
    /// d'où, coin par coin : `R > r` et `(R - r)² >= 2 R`. Deux arcs égaux ou voisins ne
    /// passent pas : leur produit diffère de l'un des deux sur les pixels du bord, la chaîne
    /// les garde. Un coin où `inner` est plus arrondi que cette forme non plus : là, c'est
    /// lui qui coupe.
    pub fn makes_redundant(&self, inner: &RoundedClipShape) -> bool {
        let covers = |outer: ScaledPixels, inner: ScaledPixels| {
            inner.0 <= 0.
                || (outer.0 > inner.0 && (outer.0 - inner.0) * (outer.0 - inner.0) >= 2. * outer.0)
        };
        let (outer, inner_radii) = (&self.corner_radii, &inner.corner_radii);
        self.bounds == inner.bounds
            && covers(outer.top_left, inner_radii.top_left)
            && covers(outer.top_right, inner_radii.top_right)
            && covers(outer.bottom_right, inner_radii.bottom_right)
            && covers(outer.bottom_left, inner_radii.bottom_left)
    }
}

/// BUBBLE: nombre d'entrées de la table des clips arrondis que le rendu sait lire, entrée 0
/// comprise. Sans plafond par défaut (tampon de stockage) ; le rendu WebGL2 le pose à la taille
/// de son tableau uniforme (`set_rounded_clip_capacity`). Une valeur par processus : toutes
/// les fenêtres passent par le même rendu.
static ROUNDED_CLIP_CAPACITY: AtomicU32 = AtomicU32::new(u32::MAX);

/// BUBBLE: pose le plafond de la table des clips arrondis (voir `ROUNDED_CLIP_CAPACITY`).
pub fn set_rounded_clip_capacity(entries: u32) {
    ROUNDED_CLIP_CAPACITY.store(entries, Ordering::Relaxed);
}

/// BUBBLE: entrée de la table des clips arrondis d'une scène, lue par les shaders
/// (`RoundedClip` de `shaders.wgsl`, mêmes 48 octets : la table est envoyée telle quelle). Le
/// fragment d'une primitive multiplie sa couverture par celle de `shape`, puis par celle de
/// `parent`, et ainsi de suite (`MAX_ROUNDED_CLIP_DEPTH`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
pub struct RoundedClip {
    /// La forme, en pixels de l'appareil.
    pub shape: RoundedClipShape,
    /// Indice du conteneur arrondi qui contient celui-ci ; 0 : aucun. Toujours plus petit que
    /// l'indice de l'entrée : un parent est inscrit avant ses enfants.
    pub parent: u32,
    /// Bourrage : un tableau uniforme veut un pas multiple de 16 octets.
    pub pad: [u32; 3],
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree<ScaledPixels>,
    layer_stack: Vec<DrawOrder>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<Path<ScaledPixels>>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    /// BUBBLE: images teintées ou transformées (`Window::paint_image_with_effects`).
    pub polychrome_effect_sprites: Vec<PolychromeEffectSprite>,
    pub surfaces: Vec<PaintSurface>,
    /// BUBBLE: calques d'opacité de groupe (`Window::with_opacity_layer`), composés à opacité 1
    /// dans une texture hors écran puis collés à leur opacité.
    pub opacity_layers: Vec<OpacityLayer>,
    /// BUBBLE: sous-scènes des calques d'opacité, indexées par `OpacityLayer::scene_index`.
    pub opacity_layer_scenes: Vec<Scene>,
    /// BUBBLE: réserve de sous-scènes vidées d'une frame à l'autre pour ne pas réallouer leurs
    /// tableaux pendant un fondu (`OPACITY_LAYER_POOL_LIMIT`).
    opacity_layer_pool: Vec<Scene>,
    /// BUBBLE: clips arrondis hérités, désignés par le champ `rounded_clip` des primitives.
    /// L'entrée 0 veut dire « aucun » et n'existe que si la scène a un clip. Un `Vec` gardé
    /// d'une frame à l'autre (`clear`) : il n'alloue qu'en grandissant.
    pub rounded_clips: Vec<RoundedClip>,
    /// BUBBLE: pour `replay` : indice, dans cette scène, de chaque entrée de la scène d'avant
    /// déjà recopiée (0 : pas encore). Gardé d'une frame à l'autre comme la table.
    adopted_rounded_clips: Vec<u32>,
    /// BUBBLE: numéro de la scène close ([`Self::generation`]) ; 0 tant qu'elle se remplit.
    generation: u64,
}

/// BUBBLE: nombre maximal de sous-scènes d'opacité gardées en réserve sur une scène entre deux
/// frames.
const OPACITY_LAYER_POOL_LIMIT: usize = 8;

/// BUBBLE: prochain numéro de scène close. Unique dans le processus : un moteur de rendu compare
/// des scènes de plusieurs fenêtres et de captures. Part de 1, 0 veut dire « pas close ».
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

#[expect(missing_docs)]
impl Scene {
    /// BUBBLE: numéro posé par [`Self::finish`], différent pour chaque scène close du processus,
    /// et 0 pour une scène qui se remplit ([`Self::clear`]) ou jamais close. Deux rendus de la
    /// même scène, sans `clear` entre eux, lisent le même numéro : le moteur de rendu garde alors
    /// ce qu'il a déjà envoyé au GPU pour elle ([`crate::Window::request_present`]). Ne couvre
    /// pas une écriture directe dans les tableaux publics après `finish`, que rien ne fait.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn clear(&mut self) {
        // BUBBLE: la scène change, ce que le rendu a gardé d'elle ne vaut plus.
        self.generation = 0;
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        // BUBBLE: images à effets.
        self.polychrome_effect_sprites.clear();
        self.surfaces.clear();
        // BUBBLE: calques d'opacité : sous-scènes vidées et recyclées dans la réserve bornée.
        self.opacity_layers.clear();
        for mut child in self.opacity_layer_scenes.drain(..) {
            child.clear();
            if self.opacity_layer_pool.len() < OPACITY_LAYER_POOL_LIMIT {
                self.opacity_layer_pool.push(child);
            }
        }
        // BUBBLE: clips arrondis.
        self.rounded_clips.clear();
        self.adopted_rounded_clips.clear();
    }

    /// BUBBLE: sort une sous-scène vide de la réserve (ou en crée une neuve) pour peindre un
    /// calque d'opacité sans allouer à chaque frame.
    pub fn take_opacity_scene(&mut self) -> Scene {
        self.opacity_layer_pool.pop().unwrap_or_default()
    }

    /// BUBBLE: rend une sous-scène inutilisée à la réserve bornée.
    pub fn return_opacity_scene(&mut self, mut child: Scene) {
        child.clear();
        if self.opacity_layer_pool.len() < OPACITY_LAYER_POOL_LIMIT {
            self.opacity_layer_pool.push(child);
        }
    }

    /// BUBBLE: inscrit un calque d'opacité contenant `child`, borné à l'union des pixels dessinés
    /// par ses primitives. Une sous-scène vide ou hors masque est rendue à la réserve sans rien
    /// inscrire.
    pub fn push_opacity_layer(
        &mut self,
        child: Scene,
        opacity: f32,
        content_mask: ContentMask<ScaledPixels>,
    ) {
        self.push_scaled_layer(child, opacity, content_mask, LayerScale::NONE);
    }

    /// BUBBLE: comme [`Self::push_opacity_layer`], le calque composé étant recollé à l'échelle
    /// `scale` autour de son pivot (`scale` CSS d'un sous-arbre, `transform-origin` compris).
    pub fn push_scaled_layer(
        &mut self,
        child: Scene,
        opacity: f32,
        content_mask: ContentMask<ScaledPixels>,
        scale: LayerScale,
    ) {
        // BUBBLE: un sprite isolé se mélange une seule fois. Le masque rectangulaire
        // se reporte sur le sprite. Un clip arrondi doit rester dans sa propre scène. Un calque
        // à l'échelle garde sa texture : le sprite n'a pas d'échelle autour d'un pivot.
        let mut painted = child.paint_operations.iter().filter(|operation| {
            !matches!(
                operation,
                PaintOperation::StartLayer(_) | PaintOperation::EndLayer
            )
        });
        let single = if scale.is_identity() {
            (painted.next(), painted.next())
        } else {
            (None, None)
        };
        match single {
            (Some(PaintOperation::Primitive(Primitive::PolychromeSprite(sprite))), None)
                if sprite.rounded_clip == 0 =>
            {
                let mut sprite = *sprite;
                sprite.opacity *= opacity;
                sprite.content_mask.bounds =
                    sprite.content_mask.bounds.intersect(&content_mask.bounds);
                self.insert_primitive(sprite);
                self.return_opacity_scene(child);
                return;
            }
            (Some(PaintOperation::Primitive(Primitive::PolychromeEffectSprite(sprite))), None)
                if sprite.rounded_clip == 0 =>
            {
                let mut sprite = *sprite;
                sprite.opacity *= opacity;
                sprite.content_mask.bounds =
                    sprite.content_mask.bounds.intersect(&content_mask.bounds);
                self.insert_primitive(sprite);
                self.return_opacity_scene(child);
                return;
            }
            _ => {}
        }
        let Some(bounds) = child.visual_bounds() else {
            self.return_opacity_scene(child);
            return;
        };
        if bounds.intersect(&content_mask.bounds).is_empty() {
            self.return_opacity_scene(child);
            return;
        }
        let scene_index = self.opacity_layer_scenes.len();
        self.opacity_layer_scenes.push(child);
        self.insert_primitive(OpacityLayer {
            order: 0,
            bounds,
            content_mask,
            opacity,
            scale,
            scene_index,
        });
    }

    /// BUBBLE: boîte englobante des pixels dessinés par cette scène, masques et marges d'ombre
    /// compris, pour dimensionner la texture d'un calque d'opacité. `None` si rien n'est visible.
    fn visual_bounds(&self) -> Option<Bounds<ScaledPixels>> {
        let mut union: Option<Bounds<ScaledPixels>> = None;
        let mut include = |bounds: Bounds<ScaledPixels>| {
            if bounds.is_empty() {
                return;
            }
            union = Some(match union {
                Some(current) => current.union(&bounds),
                None => bounds,
            });
        };
        for shadow in &self.shadows {
            if let Some(extent) = Primitive::Shadow(*shadow).clipped_extent() {
                include(extent);
            }
        }
        for quad in &self.quads {
            include(quad.bounds.intersect(&quad.content_mask.bounds));
        }
        for path in &self.paths {
            include(path.clipped_bounds());
        }
        for underline in &self.underlines {
            include(underline.bounds.intersect(&underline.content_mask.bounds));
        }
        for sprite in &self.monochrome_sprites {
            let extent = transformed_bounds(sprite.bounds, &sprite.transformation, 1.);
            include(extent.intersect(&sprite.content_mask.bounds));
        }
        for sprite in &self.subpixel_sprites {
            let extent = transformed_bounds(sprite.bounds, &sprite.transformation, 1.);
            include(extent.intersect(&sprite.content_mask.bounds));
        }
        for sprite in &self.polychrome_sprites {
            include(sprite.bounds.intersect(&sprite.content_mask.bounds));
        }
        for sprite in &self.polychrome_effect_sprites {
            include(sprite.drawn_bounds().intersect(&sprite.content_mask.bounds));
        }
        for surface in &self.surfaces {
            include(surface.bounds.intersect(&surface.content_mask.bounds));
        }
        for layer in &self.opacity_layers {
            include(layer.bounds.intersect(&layer.content_mask.bounds));
            // Un calque enfant à l'échelle se compose agrandi autour de son pivot (pic d'un
            // rebond) : sans son étendue, la texture de ce calque le rognerait. Ses bornes non
            // agrandies restent comptées, d'où le calque enfant est découpé avant l'échelle.
            if !layer.scale.is_identity() {
                include(
                    layer
                        .scale
                        .apply(layer.bounds)
                        .intersect(&layer.content_mask.bounds),
                );
            }
        }
        union
    }

    /// BUBBLE: inscrit un clip arrondi dans la table et rend son indice, à ranger dans le champ
    /// `rounded_clip` des primitives qu'il découpe. `parent` : indice du conteneur arrondi qui
    /// le contient, déjà inscrit, ou 0.
    ///
    /// Table pleine (rendu WebGL2) : rend `parent`. Le conteneur n'arrondit alors pas ses
    /// descendants, qui restent coupés à son rectangle et aux arcs de ses ancêtres inscrits.
    pub fn push_rounded_clip(&mut self, shape: RoundedClipShape, parent: u32) -> u32 {
        let capacity = ROUNDED_CLIP_CAPACITY.load(Ordering::Relaxed);
        self.push_rounded_clip_within(shape, parent, capacity)
    }

    /// BUBBLE: `push_rounded_clip` pour une table d'au plus `capacity` entrées.
    fn push_rounded_clip_within(
        &mut self,
        shape: RoundedClipShape,
        parent: u32,
        capacity: u32,
    ) -> u32 {
        if self.rounded_clips.is_empty() {
            // L'entrée 0 veut dire « aucun clip », pour les primitives comme pour `parent`.
            self.rounded_clips.push(RoundedClip::default());
        }
        if self.rounded_clips.len() >= capacity as usize {
            // Une fois par processus : le rendu reste juste au rectangle.
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "more than {} rounded clips in one frame: the others clip to their rectangle only",
                    capacity.saturating_sub(1)
                );
            }
            return parent;
        }
        let index = self.rounded_clips.len() as u32;
        self.rounded_clips.push(RoundedClip {
            shape,
            parent,
            pad: [0; 3],
        });
        index
    }

    /// BUBBLE: recopie dans cette scène l'entrée `index` de `prev_scene` et ses ancêtres, et rend
    /// son nouvel indice. Une primitive rejouée (`replay`, vue en cache) porte un indice de la
    /// table d'avant : sa chaîne est reprise par valeur, une fois par entrée et par frame.
    fn adopt_rounded_clip(&mut self, prev_scene: &Scene, index: u32) -> u32 {
        let Some(clip) = prev_scene.rounded_clips.get(index as usize).copied() else {
            debug_assert!(false, "replayed primitive names a missing rounded clip");
            return 0;
        };
        if index == 0 {
            return 0;
        }
        if self.adopted_rounded_clips.len() < prev_scene.rounded_clips.len() {
            self.adopted_rounded_clips
                .resize(prev_scene.rounded_clips.len(), 0);
        }
        let known = self.adopted_rounded_clips[index as usize];
        if known != 0 {
            return known;
        }
        // Un parent a un indice plus petit que son enfant : la récursion finit, et sa
        // profondeur est celle de l'emboîtement des conteneurs arrondis.
        debug_assert!(clip.parent < index);
        let parent = self.adopt_rounded_clip(prev_scene, clip.parent);
        let adopted = self.push_rounded_clip(clip.shape, parent);
        self.adopted_rounded_clips[index as usize] = adopted;
        adopted
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self, bounds: Bounds<ScaledPixels>) {
        let order = self.primitive_bounds.insert(bounds);
        self.layer_stack.push(order);
        self.paint_operations
            .push(PaintOperation::StartLayer(bounds));
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        let mut primitive = primitive.into();
        // BUBBLE: la boîte des pixels dessinés, plus large que les bornes pour un sprite
        // transformé : sinon l'ordre de dessin ignorerait ses recouvrements.
        let clipped_bounds = primitive
            .drawn_bounds()
            .intersect(&primitive.content_mask().bounds);

        if clipped_bounds.is_empty() {
            return;
        }

        let order = self
            .layer_stack
            .last()
            .copied()
            .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds));
        match &mut primitive {
            Primitive::Shadow(shadow) => {
                shadow.order = order;
                self.shadows.push(*shadow);
            }
            Primitive::Quad(quad) => {
                quad.order = order;
                self.quads.push(*quad);
            }
            Primitive::Path(path) => {
                path.order = order;
                path.id = PathId(self.paths.len());
                self.paths.push(path.clone());
            }
            Primitive::Underline(underline) => {
                underline.order = order;
                self.underlines.push(*underline);
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.order = order;
                self.monochrome_sprites.push(*sprite);
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.order = order;
                self.subpixel_sprites.push(*sprite);
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.order = order;
                self.polychrome_sprites.push(*sprite);
            }
            // BUBBLE: images à effets.
            Primitive::PolychromeEffectSprite(sprite) => {
                sprite.order = order;
                self.polychrome_effect_sprites.push(*sprite);
            }
            Primitive::Surface(surface) => {
                surface.order = order;
                self.surfaces.push(surface.clone());
            }
            // BUBBLE: calques d'opacité de groupe.
            Primitive::OpacityLayer(layer) => {
                layer.order = order;
                self.opacity_layers.push(*layer);
            }
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        for operation in &prev_scene.paint_operations[range] {
            match operation {
                // BUBBLE: un calque d'opacité référence sa sous-scène dans `prev_scene` : on la
                // rejoue dans une sous-scène neuve de `self` pour garder ses clips et son ordre.
                PaintOperation::Primitive(Primitive::OpacityLayer(layer)) => {
                    let Some(prev_child) = prev_scene.opacity_layer_scenes.get(layer.scene_index)
                    else {
                        debug_assert!(false, "replayed opacity layer names a missing sub-scene");
                        continue;
                    };
                    let mut child = self.take_opacity_scene();
                    child.replay(0..prev_child.len(), prev_child);
                    self.push_scaled_layer(child, layer.opacity, layer.content_mask, layer.scale);
                }
                PaintOperation::Primitive(primitive) => {
                    // BUBBLE: l'indice de clip arrondi désigne la table de la scène d'avant.
                    let mut primitive = primitive.clone();
                    let clip = primitive.rounded_clip();
                    if clip != 0 {
                        let adopted = self.adopt_rounded_clip(prev_scene, clip);
                        primitive.set_rounded_clip(adopted);
                    }
                    self.insert_primitive(primitive)
                }
                PaintOperation::StartLayer(bounds) => self.push_layer(*bounds),
                PaintOperation::EndLayer => self.pop_layer(),
            }
        }
    }

    pub fn finish(&mut self) {
        self.shadows.sort_by_key(|shadow| shadow.order);
        self.quads.sort_by_key(|quad| quad.order);
        self.paths.sort_by_key(|path| path.order);
        self.underlines.sort_by_key(|underline| underline.order);
        self.monochrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.texture_id.index));
        self.subpixel_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.texture_id.index));
        self.polychrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.texture_id.index));
        // BUBBLE: images à effets, triées comme les images de l'amont.
        self.polychrome_effect_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.texture_id.index));
        self.surfaces.sort_by_key(|surface| surface.order);
        // BUBBLE: calques d'opacité et leurs sous-scènes.
        self.opacity_layers.sort_by_key(|layer| layer.order);
        for child in &mut self.opacity_layer_scenes {
            child.finish();
        }
        // BUBBLE: `Relaxed` : seul compte que deux scènes n'aient jamais le même numéro.
        self.generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            // BUBBLE: images à effets.
            polychrome_effect_sprites_start: 0,
            polychrome_effect_sprites_iter: self.polychrome_effect_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            // BUBBLE: calques d'opacité.
            opacity_layers_start: 0,
            opacity_layers_iter: self.opacity_layers.iter().peekable(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    // BUBBLE: juste après les images de l'amont, pour le même ordre face aux autres primitives.
    PolychromeEffectSprite,
    Surface,
    // BUBBLE: calque d'opacité de groupe.
    OpacityLayer,
}

pub(crate) enum PaintOperation {
    Primitive(Primitive),
    StartLayer(Bounds<ScaledPixels>),
    EndLayer,
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(Path<ScaledPixels>),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    /// BUBBLE: image teintée ou transformée.
    PolychromeEffectSprite(PolychromeEffectSprite),
    Surface(PaintSurface),
    /// BUBBLE: calque d'opacité de groupe.
    OpacityLayer(OpacityLayer),
}

#[expect(missing_docs)]
impl Primitive {
    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            // BUBBLE: le quad avant transformation ; `drawn_bounds` donne la boîte dessinée.
            Primitive::PolychromeEffectSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::OpacityLayer(layer) => &layer.bounds,
        }
    }

    /// BUBBLE: boîte des pixels dessinés, pour l'ordre de dessin et le découpage : celle d'un
    /// sprite transformé déborde de ses bornes, celle d'une ombre intérieure est la boîte de son
    /// élément, les autres primitives s'y tiennent.
    pub fn drawn_bounds(&self) -> Bounds<ScaledPixels> {
        match self {
            Primitive::PolychromeEffectSprite(sprite) => sprite.drawn_bounds(),
            // BUBBLE: une ombre intérieure peint dans la boîte de l'élément, hors de son trou
            // (`bounds`) : elle s'ordonne sur cette boîte, bande partielle du bord comprise, et
            // un trou vide (étalement plus grand que la demi-boîte) ne la fait plus sauter.
            Primitive::Shadow(shadow) if shadow.inset != 0 => shadow.element_bounds,
            _ => *self.bounds(),
        }
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            // BUBBLE: images à effets.
            Primitive::PolychromeEffectSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::OpacityLayer(layer) => &layer.content_mask,
        }
    }

    /// BUBBLE: indice du clip arrondi hérité dans la table de la scène, 0 : aucun. Un chemin
    /// n'en porte pas : il est rastérisé dans une texture intermédiaire puis composé par un
    /// sprite qui n'a que des bornes, et aucune scène du jeu n'en dessine. Un calque d'opacité
    /// applique déjà les clips arrondis ancêtres dans sa sous-scène.
    pub fn rounded_clip(&self) -> u32 {
        match self {
            Primitive::Shadow(shadow) => shadow.rounded_clip,
            Primitive::Quad(quad) => quad.rounded_clip(),
            Primitive::Path(_) | Primitive::OpacityLayer(_) => 0,
            Primitive::Underline(underline) => underline.rounded_clip,
            Primitive::MonochromeSprite(sprite) => sprite.rounded_clip,
            Primitive::SubpixelSprite(sprite) => sprite.rounded_clip,
            Primitive::PolychromeSprite(sprite) => sprite.rounded_clip,
            Primitive::PolychromeEffectSprite(sprite) => sprite.rounded_clip,
            Primitive::Surface(surface) => surface.rounded_clip,
        }
    }

    /// BUBBLE: pose l'indice du clip arrondi hérité (sans effet sur un chemin ou un calque).
    pub fn set_rounded_clip(&mut self, index: u32) {
        match self {
            Primitive::Shadow(shadow) => shadow.rounded_clip = index,
            Primitive::Quad(quad) => quad.set_rounded_clip(index),
            Primitive::Path(_) | Primitive::OpacityLayer(_) => {}
            Primitive::Underline(underline) => underline.rounded_clip = index,
            Primitive::MonochromeSprite(sprite) => sprite.rounded_clip = index,
            Primitive::SubpixelSprite(sprite) => sprite.rounded_clip = index,
            Primitive::PolychromeSprite(sprite) => sprite.rounded_clip = index,
            Primitive::PolychromeEffectSprite(sprite) => sprite.rounded_clip = index,
            Primitive::Surface(surface) => surface.rounded_clip = index,
        }
    }

    /// BUBBLE: boîte hors de laquelle la primitive ne pose aucun pixel, masque appliqué, pour
    /// savoir si un clip arrondi la découpe (`RoundedClipShape::cuts_into`). `None` : boîte
    /// inconnue (sprite transformé de l'amont), le clip s'applique sans tri.
    pub fn clipped_extent(&self) -> Option<Bounds<ScaledPixels>> {
        let extent = match self {
            // Le quad d'une ombre portée déborde de trois écarts types, un pixel au moins
            // (`vs_shadow`) ; une ombre intérieure se dessine dans l'élément.
            Primitive::Shadow(shadow) if shadow.inset != 0 => shadow.element_bounds,
            Primitive::Shadow(shadow) => {
                // BUBBLE: un pixel au moins, pour l'anticrénelage d'un rectangle non calé sans
                // flou (`drop_shadow_rect` de `window.rs`).
                let margin = (3. * shadow.blur_radius.0).max(1.);
                Bounds {
                    origin: point(
                        ScaledPixels(shadow.bounds.origin.x.0 - margin),
                        ScaledPixels(shadow.bounds.origin.y.0 - margin),
                    ),
                    size: Size {
                        width: ScaledPixels(shadow.bounds.size.width.0 + 2. * margin),
                        height: ScaledPixels(shadow.bounds.size.height.0 + 2. * margin),
                    },
                }
            }
            Primitive::MonochromeSprite(sprite)
                if sprite.transformation != TransformationMatrix::unit() =>
            {
                return None;
            }
            Primitive::SubpixelSprite(sprite)
                if sprite.transformation != TransformationMatrix::unit() =>
            {
                return None;
            }
            _ => self.drawn_bounds(),
        };
        Some(extent.intersect(&self.content_mask().bounds))
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, Path<ScaledPixels>>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    // BUBBLE: images à effets.
    polychrome_effect_sprites_start: usize,
    polychrome_effect_sprites_iter: Peekable<slice::Iter<'a, PolychromeEffectSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    // BUBBLE: calques d'opacité.
    opacity_layers_start: usize,
    opacity_layers_iter: Peekable<slice::Iter<'a, OpacityLayer>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (self.paths_iter.peek().map(|q| q.order), PrimitiveKind::Path),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            // BUBBLE: images à effets.
            (
                self.polychrome_effect_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeEffectSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            // BUBBLE: calques d'opacité.
            (
                self.opacity_layers_iter.peek().map(|l| l.order),
                PrimitiveKind::OpacityLayer,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            // BUBBLE: lots d'images à effets, coupés comme ceux des images de l'amont.
            PrimitiveKind::PolychromeEffectSprite => {
                // INVARIANT: ce type est choisi parce que `peek` a rendu un sprite ci-dessus.
                let texture_id = self
                    .polychrome_effect_sprites_iter
                    .peek()
                    .unwrap()
                    .texture_id;
                let sprites_start = self.polychrome_effect_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_effect_sprites_iter.next();
                while self
                    .polychrome_effect_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_effect_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeEffectSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            // BUBBLE: lots de calques d'opacité.
            PrimitiveKind::OpacityLayer => {
                let layers_start = self.opacity_layers_start;
                let mut layers_end = layers_start + 1;
                self.opacity_layers_iter.next();
                while self
                    .opacity_layers_iter
                    .next_if(|layer| (layer.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    layers_end += 1;
                }
                self.opacity_layers_start = layers_end;
                Some(PrimitiveBatch::OpacityLayers(layers_start..layers_end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    /// BUBBLE: images teintées ou transformées.
    PolychromeEffectSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    /// BUBBLE: calques d'opacité de groupe.
    OpacityLayers(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            // BUBBLE: images à effets. Comme les libellés voisins : un texte de diagnostic,
            // alloué à la demande.
            Self::PolychromeEffectSprites { texture_id, range } => {
                format!(
                    "polychrome effect sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            // BUBBLE: calques d'opacité. Comme les libellés voisins : diagnostic alloué à la
            // demande.
            Self::OpacityLayers(range) => format!("opacity layers ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

// BUBBLE: clip arrondi hérité du quad (`Scene::rounded_clips`), 0 : aucun. Le quad n'a pas de
// champ libre à lui ; l'indice est rangé dans le mot de bourrage de son fond, que personne ne
// lisait (`Background::rounded_clip`), pour qu'il garde ses 160 octets (dix texels de la
// transmission WebGL2) et que `Primitive` ne grossisse pas.
impl Quad {
    /// Indice du clip arrondi hérité, 0 : aucun.
    pub fn rounded_clip(&self) -> u32 {
        self.background.rounded_clip()
    }

    /// Pose l'indice du clip arrondi hérité.
    pub fn set_rounded_clip(&mut self, index: u32) {
        self.background.set_rounded_clip(index);
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun ; à la place du
    /// bourrage de l'amont.
    pub rounded_clip: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: Corners<ScaledPixels>,
    /// 0 = drop shadow (rendered outside the element), 1 = inset shadow (rendered inside).
    pub inset: u32,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun ; à la place du
    /// bourrage de l'amont.
    pub rounded_clip: u32,
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun ; à la place du
    /// bourrage de l'amont.
    pub rounded_clip: u32,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun ; à la place du
    /// bourrage de l'amont.
    pub rounded_clip: u32,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun ; à la place du
    /// bourrage de l'amont.
    pub rounded_clip: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

/// BUBBLE: image avec deux étapes de couleur et une transformation affine (`ImageEffects`,
/// design system du jeu). Primitive à part, avec son propre pipeline : le `PolychromeSprite` de
/// l'amont garde sa taille (96 octets) et son shader ; celle-ci fait 160 octets (40 mots, dix
/// texels de la transmission WebGL2), pour les seules images qui en ont besoin, et pas plus que
/// `Quad` : `Primitive`, que chaque primitive de chaque frame occupe, ne grossit pas. Champs
/// rangés sans bourrage, dans l'ordre de `PolychromeEffectSprite` de `shaders.wgsl`. `Copy`
/// comme les autres primitives : la scène les copie dans ses tableaux d'instances.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct PolychromeEffectSprite {
    /// Ordre de dessin, donné par la scène.
    pub order: DrawOrder,
    /// Opacité de l'élément, multipliée par l'alpha de la matrice de couleur.
    pub opacity: f32,
    /// Texture de l'atlas qui porte l'image : avec les trois champs suivants, c'est
    /// l'`AtlasTile` de l'image, aplatie, aux mêmes mots.
    pub texture_id: AtlasTextureId,
    /// Identifiant de la tuile dans sa texture.
    pub tile_id: TileId,
    /// Clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun. Il occupe le mot
    /// d'`AtlasTile::padding`, que l'atlas pose toujours à zéro et que personne ne lit : la
    /// primitive garde ses 160 octets.
    pub rounded_clip: u32,
    /// Place de l'image dans la texture de l'atlas.
    pub tile_bounds: Bounds<DevicePixels>,
    /// Quad de l'image avant la transformation, arrondi au pixel.
    pub bounds: Bounds<ScaledPixels>,
    /// Découpage du parent, appliqué après la transformation.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Coins arrondis du quad, transformés avec lui.
    pub corner_radii: Corners<ScaledPixels>,
    /// Les deux étapes de couleur, chacune avec les lignes rouge, verte et bleue de
    /// `ColorMatrix::rgb` en virgule fixe sur 16 bits (`ColorMatrix::packed_rows`).
    pub color: [[[u32; 2]; 3]; 2],
    /// Transformation en pixels de l'écran, point fixe compris.
    pub transformation: TransformationMatrix,
}

// BUBBLE: une image à effets ne doit pas devenir la plus grande variante de `Primitive`.
const _: () = assert!(
    std::mem::size_of::<PolychromeEffectSprite>() <= std::mem::size_of::<Quad>(),
    "PolychromeEffectSprite would grow every Primitive"
);

/// BUBBLE: englobante des quatre coins de `bounds` après `transform`, agrandie de `pad` pixels
/// (anticrénelage hors boîte). Sans surcoût quand la transformation est l'identité.
fn transformed_bounds(
    bounds: Bounds<ScaledPixels>,
    transform: &TransformationMatrix,
    pad: f32,
) -> Bounds<ScaledPixels> {
    if *transform == TransformationMatrix::unit() {
        return bounds;
    }
    let origin = bounds.origin;
    let size = bounds.size;
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for (x, y) in [
        (origin.x.0, origin.y.0),
        (origin.x.0 + size.width.0, origin.y.0),
        (origin.x.0, origin.y.0 + size.height.0),
        (origin.x.0 + size.width.0, origin.y.0 + size.height.0),
    ] {
        for axis in 0..2 {
            let [a, b] = transform.rotation_scale[axis];
            let value = a * x + b * y + transform.translation[axis];
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    Bounds::from_corners(
        point(ScaledPixels(min[0] - pad), ScaledPixels(min[1] - pad)),
        point(ScaledPixels(max[0] + pad), ScaledPixels(max[1] + pad)),
    )
}

impl PolychromeEffectSprite {
    /// Le quad transformé, plus un pixel : le shader anticrénèle les bords sur un demi-pixel
    /// au-delà de la forme.
    fn drawn_bounds(&self) -> Bounds<ScaledPixels> {
        transformed_bounds(self.bounds, &self.transformation, 1.)
    }
}

impl From<PolychromeEffectSprite> for Primitive {
    fn from(sprite: PolychromeEffectSprite) -> Self {
        Primitive::PolychromeEffectSprite(sprite)
    }
}

/// BUBBLE: identifiant d'une texture dessinée hors de GPUI (moteur de jeu), enregistrée
/// auprès du moteur de rendu de la plateforme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternalTextureId(pub u64);

/// BUBBLE: contenu d'une surface : image CoreVideo (macOS, vidéo) ou texture du moteur de jeu.
#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub enum SurfaceContent {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    ImageBuffer(objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>),
    ExternalTexture(ExternalTexturePaint),
}

/// BUBBLE: dessin d'une texture du moteur de jeu, comme une image : la partie visible, ses
/// coins et son opacité. `Clone` : exigé par `PaintSurface`, que la scène de GPUI copie ;
/// le type ne porte que des valeurs `Copy`, sans allocation.
#[derive(Clone, Debug)]
pub struct ExternalTexturePaint {
    /// La texture.
    pub texture: ExternalTextureId,
    /// Partie visible de la texture, en fraction de sa taille (de 0 à 1).
    pub source: Bounds<f32>,
    /// Coins arrondis de la partie visible.
    pub corner_radii: Corners<ScaledPixels>,
    /// Opacité de l'élément.
    pub opacity: f32,
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub content: SurfaceContent,
    /// BUBBLE: clip arrondi hérité (`Scene::rounded_clips`), 0 : aucun.
    pub rounded_clip: u32,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// BUBBLE: calque d'opacité de groupe (`Window::with_opacity_layer`), composé à opacité 1 dans
/// une texture hors écran puis collé à `opacity` sur la cible. `Copy` comme les autres
/// primitives : la scène le copie dans son tableau de calques.
#[derive(Copy, Clone, Debug)]
pub struct OpacityLayer {
    /// Ordre de dessin dans la scène parente, posé par `Scene::insert_primitive`.
    pub order: DrawOrder,
    /// Boîte englobante des pixels dessinés par la sous-scène, en pixels de l'appareil.
    pub bounds: Bounds<ScaledPixels>,
    /// Masque rectangulaire actif au moment de la pose du calque.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Opacité appliquée au calque composé, dans `]0, 1]` (1 pour un calque à l'échelle).
    pub opacity: f32,
    /// Échelle du collage du calque composé (`LayerScale::NONE` pour un calque d'opacité).
    pub scale: LayerScale,
    /// Indice de la sous-scène dans `Scene::opacity_layer_scenes`.
    pub scene_index: usize,
}

// BUBBLE: un calque d'opacité ne doit pas devenir la plus grande variante de `Primitive`.
const _: () = assert!(
    std::mem::size_of::<OpacityLayer>() <= std::mem::size_of::<Quad>(),
    "OpacityLayer would grow every Primitive"
);

/// BUBBLE: échelle d'un calque composé autour d'un pivot en pixels de l'appareil (`scale` et
/// `transform-origin` CSS). `Copy` : trois nombres portés par la primitive.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LayerScale {
    /// Facteur d'échelle, 1 sans échelle.
    pub factor: f32,
    /// Point fixe de l'échelle.
    pub pivot: Point<ScaledPixels>,
}

impl LayerScale {
    /// Aucune échelle.
    pub const NONE: Self = Self {
        factor: 1.,
        pivot: Point {
            x: ScaledPixels(0.),
            y: ScaledPixels(0.),
        },
    };

    /// Vrai sans échelle.
    pub fn is_identity(&self) -> bool {
        self.factor == 1.
    }

    /// `bounds` recollé à cette échelle autour du pivot.
    pub fn apply(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        let factor = self.factor;
        let pivot = self.pivot;
        Bounds {
            origin: Point {
                x: ScaledPixels(pivot.x.0 + (bounds.origin.x.0 - pivot.x.0) * factor),
                y: ScaledPixels(pivot.y.0 + (bounds.origin.y.0 - pivot.y.0) * factor),
            },
            size: Size {
                width: ScaledPixels(bounds.size.width.0 * factor),
                height: ScaledPixels(bounds.size.height.0 * factor),
            },
        }
    }
}

impl From<OpacityLayer> for Primitive {
    fn from(layer: OpacityLayer) -> Self {
        Primitive::OpacityLayer(layer)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs)]
pub struct PathId(pub usize);

/// A line made up of a series of vertices and control points.
#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct Path<P: Clone + Debug + Default + PartialEq> {
    pub id: PathId,
    pub order: DrawOrder,
    pub bounds: Bounds<P>,
    pub content_mask: ContentMask<P>,
    pub vertices: Vec<PathVertex<P>>,
    pub color: Background,
    start: Point<P>,
    current: Point<P>,
    contour_count: usize,
}

impl Path<Pixels> {
    /// Create a new path with the given starting point.
    pub fn new(start: Point<Pixels>) -> Self {
        Self {
            id: PathId(0),
            order: DrawOrder::default(),
            vertices: Vec::new(),
            start,
            current: start,
            bounds: Bounds {
                origin: start,
                size: Default::default(),
            },
            content_mask: Default::default(),
            color: Default::default(),
            contour_count: 0,
        }
    }

    /// Scale this path by the given factor.
    pub fn scale(&self, factor: f32) -> Path<ScaledPixels> {
        Path {
            id: self.id,
            order: self.order,
            bounds: self.bounds.scale(factor),
            content_mask: self.content_mask.scale(factor),
            vertices: self
                .vertices
                .iter()
                .map(|vertex| vertex.scale(factor))
                .collect(),
            start: self.start.map(|start| start.scale(factor)),
            current: self.current.scale(factor),
            contour_count: self.contour_count,
            color: self.color,
        }
    }

    /// Move the start, current point to the given point.
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        self.start = to;
        self.current = to;
    }

    /// Draw a straight line from the current point to the given point.
    pub fn line_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }
        self.current = to;
    }

    /// Draw a curve from the current point to the given point, using the given control point.
    pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }

        self.push_triangle(
            (self.current, ctrl, to),
            (point(0., 0.), point(0.5, 0.), point(1., 1.)),
        );
        self.current = to;
    }

    /// Push a triangle to the Path.
    pub fn push_triangle(
        &mut self,
        xy: (Point<Pixels>, Point<Pixels>, Point<Pixels>),
        st: (Point<f32>, Point<f32>, Point<f32>),
    ) {
        self.bounds = self
            .bounds
            .union(&Bounds {
                origin: xy.0,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.1,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.2,
                size: Default::default(),
            });

        self.vertices.push(PathVertex {
            xy_position: xy.0,
            st_position: st.0,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.1,
            st_position: st.1,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.2,
            st_position: st.2,
            content_mask: Default::default(),
        });
    }
}

impl<T> Path<T>
where
    T: Clone + Debug + Default + PartialEq + PartialOrd + Add<T, Output = T> + Sub<Output = T>,
{
    #[allow(unused)]
    #[expect(missing_docs)]
    pub fn clipped_bounds(&self) -> Bounds<T> {
        self.bounds.intersect(&self.content_mask.bounds)
    }
}

impl From<Path<ScaledPixels>> for Primitive {
    fn from(path: Path<ScaledPixels>) -> Self {
        Primitive::Path(path)
    }
}

#[derive(Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathVertex<P: Clone + Debug + Default + PartialEq> {
    pub xy_position: Point<P>,
    pub st_position: Point<f32>,
    pub content_mask: ContentMask<P>,
}

#[expect(missing_docs)]
impl PathVertex<Pixels> {
    pub fn scale(&self, factor: f32) -> PathVertex<ScaledPixels> {
        PathVertex {
            xy_position: self.xy_position.scale(factor),
            st_position: self.st_position,
            content_mask: self.content_mask.scale(factor),
        }
    }
}

// BUBBLE: boîte dessinée d'une ombre portée, marge du quad de `vs_shadow` comprise.
#[cfg(test)]
mod shadow_extent_tests {
    use super::*;
    use crate::{hsla, size};

    fn drop_shadow(blur: f32) -> Primitive {
        let bounds = Bounds {
            origin: point(ScaledPixels(652.), ScaledPixels(138.667)),
            size: size(ScaledPixels(108.), ScaledPixels(22.)),
        };
        Primitive::Shadow(Shadow {
            order: 0,
            blur_radius: ScaledPixels(blur),
            bounds,
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1280.), ScaledPixels(720.)),
                },
            },
            color: hsla(0., 0., 0., 0.25),
            element_bounds: bounds,
            element_corner_radii: Corners::default(),
            inset: 0,
            rounded_clip: 0,
        })
    }

    /// Sans flou, le quad garde un pixel autour du rectangle non calé : un pixel couvert à moins
    /// de moitié hors de lui reste dessiné, et la découpe arrondie le voit.
    #[test]
    fn a_drop_shadow_without_blur_reaches_one_pixel_out() {
        let extent = drop_shadow(0.).clipped_extent().unwrap();
        assert_eq!(extent.origin.x.0, 651.);
        assert!((extent.origin.y.0 - 137.667).abs() < 1e-3, "{extent:?}");
        assert_eq!(extent.size.width.0, 110.);
        assert_eq!(extent.size.height.0, 24.);
    }

    /// Dès un tiers de pixel de flou, la marge reste celle de l'amont, trois écarts types.
    #[test]
    fn a_blurred_drop_shadow_keeps_three_deviations() {
        let extent = drop_shadow(4.).clipped_extent().unwrap();
        assert_eq!(extent.origin.x.0, 640.);
        assert_eq!(extent.size.width.0, 132.);
    }

    fn inset_shadow(hole: Bounds<ScaledPixels>) -> Primitive {
        let Primitive::Shadow(mut shadow) = drop_shadow(0.) else {
            unreachable!("drop_shadow construit une ombre");
        };
        shadow.element_bounds = Bounds {
            origin: point(ScaledPixels(652.), ScaledPixels(138.)),
            size: size(ScaledPixels(108.), ScaledPixels(22.)),
        };
        shadow.bounds = hole;
        shadow.inset = 1;
        Primitive::Shadow(shadow)
    }

    /// Une ombre intérieure au trou vide (point sur le coin de la boîte) couvre toute la boîte :
    /// la scène la garde au lieu de la jeter sur son trou.
    #[test]
    fn an_inset_shadow_with_an_empty_hole_is_kept() {
        let mut scene = Scene::default();
        scene.insert_primitive(inset_shadow(Bounds {
            origin: point(ScaledPixels(652.), ScaledPixels(138.)),
            size: Size::default(),
        }));
        assert_eq!(scene.shadows.len(), 1);
    }

    /// Une primitive posée après l'ombre intérieure, dans sa bande du haut mais pas dans son
    /// trou (`inset 0 16px`), passe au-dessus d'elle : l'ombre s'ordonne sur sa boîte.
    #[test]
    fn an_inset_shadow_is_ordered_on_its_box() {
        let mut scene = Scene::default();
        scene.insert_primitive(inset_shadow(Bounds {
            origin: point(ScaledPixels(652.), ScaledPixels(154.)),
            size: size(ScaledPixels(108.), ScaledPixels(22.)),
        }));
        let Primitive::Shadow(mut above) = drop_shadow(0.) else {
            unreachable!("drop_shadow construit une ombre");
        };
        above.bounds = Bounds {
            origin: point(ScaledPixels(660.), ScaledPixels(140.)),
            size: size(ScaledPixels(20.), ScaledPixels(10.)),
        };
        scene.insert_primitive(Primitive::Shadow(above));
        assert_eq!(scene.shadows.len(), 2);
        assert!(scene.shadows[1].order > scene.shadows[0].order);
    }
}

// BUBBLE: contrats de la table des clips arrondis hérités.
#[cfg(test)]
mod rounded_clip_tests {
    use super::*;
    use crate::size;

    fn shape(x: f32, y: f32, width: f32, height: f32, radius: f32) -> RoundedClipShape {
        let radius = ScaledPixels(radius);
        RoundedClipShape {
            bounds: Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(width), ScaledPixels(height)),
            },
            corner_radii: Corners {
                top_left: radius,
                top_right: radius,
                bottom_right: radius,
                bottom_left: radius,
            },
        }
    }

    /// Table pleine : le conteneur en trop reprend l'indice de son parent, il ne retombe pas
    /// à « aucun clip », qui lâcherait aussi les arcs de ses ancêtres.
    #[test]
    fn a_full_table_hands_out_the_parent() {
        let mut scene = Scene::default();
        let window = scene.push_rounded_clip_within(shape(0., 0., 100., 100., 12.), 0, 3);
        let panel = scene.push_rounded_clip_within(shape(10., 10., 50., 50., 8.), window, 3);
        assert_eq!((window, panel), (1, 2));
        let slot = scene.push_rounded_clip_within(shape(12., 12., 20., 20., 4.), panel, 3);
        assert_eq!(slot, panel);
        assert_eq!(scene.rounded_clips.len(), 3);
    }

    /// Le test de coin suit le shader : une bande d'un pixel entre le rectangle du masque,
    /// élargi au pixel, et la boîte calée est dans le quadrant du coin, hors de la boîte.
    #[test]
    fn a_strip_beside_the_box_is_in_the_corner_quadrant() {
        let clip = shape(101., 50., 80., 80., 10.);
        let strip = |y: f32| Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(y)),
            size: size(ScaledPixels(1.), ScaledPixels(4.)),
        };
        assert!(clip.cuts_into(&strip(52.)));
        assert!(!clip.cuts_into(&strip(80.)));
    }

    /// Un conteneur de même boîte ne se confond avec son ancêtre que si son arc est assez
    /// loin en deçà : `(R - r)² >= 2 R`.
    #[test]
    fn a_same_box_clip_is_redundant_only_well_inside_its_ancestor() {
        let window = shape(0., 0., 200., 200., 24.);
        assert!(window.makes_redundant(&shape(0., 0., 200., 200., 4.)));
        assert!(!window.makes_redundant(&shape(0., 0., 200., 200., 20.)));
        assert!(!window.makes_redundant(&shape(0., 0., 200., 200., 24.)));
        assert!(!window.makes_redundant(&shape(4., 4., 192., 192., 4.)));
        // Un conteneur plus arrondi que son ancêtre coupe plus que lui, à tout écart de rayons.
        assert!(!window.makes_redundant(&shape(0., 0., 200., 200., 40.)));
        // Coin par coin : un ancêtre arrondi en haut seulement ne dit rien des coins du bas.
        let mut top_only = window;
        top_only.corner_radii.bottom_left = ScaledPixels(0.);
        top_only.corner_radii.bottom_right = ScaledPixels(0.);
        let mut top_inner = shape(0., 0., 200., 200., 4.);
        assert!(!top_only.makes_redundant(&top_inner));
        top_inner.corner_radii.bottom_left = ScaledPixels(0.);
        top_inner.corner_radii.bottom_right = ScaledPixels(0.);
        assert!(top_only.makes_redundant(&top_inner));
    }

    /// Dans le quadrant d'un coin, seule une boîte qui dépasse la couverture pleine de l'arc
    /// porte le clip : une boîte toute sous l'arc ne paie rien.
    #[test]
    fn a_box_under_the_arc_is_not_cut() {
        let clip = shape(0., 0., 100., 100., 20.);
        let extent = |origin: f32| Bounds {
            origin: point(ScaledPixels(origin), ScaledPixels(origin)),
            size: size(ScaledPixels(20.), ScaledPixels(20.)),
        };
        // Coin à (8, 8) : à 16,97 du centre de l'arc, sous les 19,5 de la couverture pleine.
        assert!(!clip.cuts_into(&extent(8.)));
        // Coin à (4, 4) : à 22,6, au-delà de l'arc.
        assert!(clip.cuts_into(&extent(4.)));
    }

    /// Couverture d'un pixel par un clip, comme `rounded_clip_coverage` de `shaders.wgsl` pour
    /// une entrée de la table : 1 hors du quadrant d'un coin arrondi, sinon
    /// `saturate(0.5 - (distance au centre de l'arc - rayon))`.
    fn shader_coverage(clip: &RoundedClipShape, x: f32, y: f32) -> f32 {
        let half_width = 0.5 * clip.bounds.size.width.0;
        let half_height = 0.5 * clip.bounds.size.height.0;
        let from_center_x = x - clip.bounds.origin.x.0 - half_width;
        let from_center_y = y - clip.bounds.origin.y.0 - half_height;
        let radii = &clip.corner_radii;
        let (upper, lower) = if from_center_x >= 0. {
            (radii.top_right.0, radii.bottom_right.0)
        } else {
            (radii.top_left.0, radii.bottom_left.0)
        };
        let radius = if from_center_y >= 0. { lower } else { upper };
        let corner_x = from_center_x.abs() - half_width + radius;
        let corner_y = from_center_y.abs() - half_height + radius;
        if radius > 0. && corner_x > 0. && corner_y > 0. {
            let distance = (corner_x * corner_x + corner_y * corner_y).sqrt();
            (0.5 - (distance - radius)).clamp(0., 1.)
        } else {
            1.
        }
    }

    /// La règle de `makes_redundant` ne change aucun pixel : quand elle dit qu'un conteneur de
    /// même boîte peut porter l'indice de son ancêtre, la couverture de l'ancêtre seul vaut le
    /// produit des deux, sur chaque pixel des carrés de coin, bande d'un pixel hors de la
    /// boîte comprise, à moins d'un demi-pas de 1/255. Tirage à graine fixe : rayons par coin
    /// de part et d'autre du seuil (dont des coins nuls et des conteneurs plus arrondis que
    /// leur ancêtre), boîtes à positions et tailles non entières, échelles de 1 à 3. La règle
    /// a été fausse deux fois (« rayons inférieurs ou égaux », puis le carré sans le signe) :
    /// ce test échoue sur les deux.
    #[test]
    fn a_redundant_clip_never_changes_a_pixel() {
        // xorshift64*, graine fixe : la même suite à chaque lancement.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut unit = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
        };
        const LOGICAL: [f32; 10] = [0., 2., 3., 4., 6., 8., 10., 12., 16., 24.];
        const SCALES: [f32; 7] = [1., 1.25, 1.5, 1.75, 2., 2.5, 3.];

        let (mut redundant, mut kept, mut pixels) = (0, 0, 0u64);
        for _ in 0..2500 {
            let scale = SCALES[(unit() * 7.) as usize % 7];
            let mut outer = [0f32; 4];
            let mut inner = [0f32; 4];
            for corner in 0..4 {
                let radius = LOGICAL[(unit() * 10.) as usize % 10] * scale;
                let threshold = radius - (2. * radius).sqrt();
                let kind = unit();
                outer[corner] = radius;
                inner[corner] = if kind < 0.6 {
                    // En deçà du seuil `r = R - racine(2 R)`, ou nul.
                    (threshold - 3. * unit()).max(0.)
                } else if kind < 0.85 {
                    // À un demi-pixel du seuil, d'un côté ou de l'autre.
                    (threshold + unit() - 0.5).max(0.)
                } else {
                    // Sans lien avec l'ancêtre : nul, plus petit, égal ou plus grand.
                    LOGICAL[(unit() * 10.) as usize % 10] * scale
                };
            }
            // Boîte assez grande pour que deux carrés de coin ne se chevauchent pas : les
            // rayons sont bornés à la demi-taille par `Window::rounded_clip_shape`.
            let widest = outer
                .iter()
                .chain(&inner)
                .fold(0f32, |most, radius| most.max(*radius));
            let bounds = Bounds {
                origin: point(ScaledPixels(4. * unit()), ScaledPixels(4. * unit())),
                size: size(
                    ScaledPixels(2. * widest + 4. + 60. * unit()),
                    ScaledPixels(2. * widest + 4. + 60. * unit()),
                ),
            };
            let shape_of = |radii: [f32; 4]| RoundedClipShape {
                bounds,
                corner_radii: Corners {
                    top_left: ScaledPixels(radii[0]),
                    top_right: ScaledPixels(radii[1]),
                    bottom_right: ScaledPixels(radii[2]),
                    bottom_left: ScaledPixels(radii[3]),
                },
            };
            let (ancestor, container) = (shape_of(outer), shape_of(inner));
            if !ancestor.makes_redundant(&container) {
                kept += 1;
                continue;
            }
            redundant += 1;
            // Les pixels des quatre carrés de coin de la plus grande des deux formes, élargis
            // d'un pixel hors de la boîte (le rectangle du masque peut l'être).
            let left = bounds.origin.x.0;
            let top = bounds.origin.y.0;
            let right = left + bounds.size.width.0;
            let bottom = top + bounds.size.height.0;
            let reach = widest + 1.;
            for (from_x, to_x) in [(left - 1., left + reach), (right - reach, right + 1.)] {
                for (from_y, to_y) in [(top - 1., top + reach), (bottom - reach, bottom + 1.)] {
                    let mut row = from_y.floor();
                    while row < to_y {
                        let mut column = from_x.floor();
                        while column < to_x {
                            let (x, y) = (column + 0.5, row + 0.5);
                            let alone = shader_coverage(&ancestor, x, y);
                            let both = alone * shader_coverage(&container, x, y);
                            assert!(
                                (alone - both).abs() < 0.5 / 255.,
                                "pixel ({x}, {y}): {alone} alone, {both} with the container; \
                                 ancestor {outer:?}, container {inner:?}, box {bounds:?}"
                            );
                            pixels += 1;
                            column += 1.;
                        }
                        row += 1.;
                    }
                }
            }
        }
        // Le tirage couvre les deux côtés de la règle, et de vrais pixels.
        assert!(
            redundant > 300 && kept > 300,
            "{redundant} redundant, {kept} kept"
        );
        assert!(pixels > 100_000, "{pixels} pixels compared");
    }
}

// BUBBLE: numéro des scènes closes (`Scene::generation`).
#[cfg(test)]
mod generation_tests {
    use super::*;

    /// Le rendu garde ce qu'il a envoyé au GPU tant que le numéro de la scène ne change pas :
    /// une scène close a le sien, qu'aucune autre ne porte, et le perd dès qu'elle se vide.
    #[test]
    fn a_finished_scene_has_its_own_generation_until_cleared() {
        let mut first = Scene::default();
        let mut second = Scene::default();
        assert_eq!(first.generation(), 0);
        first.finish();
        second.finish();
        let kept = first.generation();
        assert_ne!(kept, 0);
        assert_ne!(kept, second.generation());
        first.clear();
        assert_eq!(first.generation(), 0);
        first.finish();
        assert_ne!(first.generation(), kept);
    }
}

// BUBBLE: contrats des calques d'opacité de groupe (`Scene::push_opacity_layer`).
#[cfg(test)]
mod opacity_layer_tests {
    use super::*;
    use crate::{hsla, size};

    fn mask(width: f32, height: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(width), ScaledPixels(height)),
            },
        }
    }

    fn quad(x: f32, y: f32, width: f32, height: f32) -> Quad {
        let bounds = Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: mask(800., 600.),
            background: hsla(0., 0., 0.5, 1.).into(),
            border_color: hsla(0., 0., 0., 0.),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn drop_shadow(x: f32, y: f32, width: f32, height: f32, blur: f32) -> Shadow {
        let bounds = Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        };
        Shadow {
            order: 0,
            blur_radius: ScaledPixels(blur),
            bounds,
            corner_radii: Corners::default(),
            content_mask: mask(800., 600.),
            color: hsla(0., 0., 0., 0.5),
            element_bounds: bounds,
            element_corner_radii: Corners::default(),
            inset: 0,
            rounded_clip: 0,
        }
    }

    /// Les bornes du calque englobent la marge de trois écarts types d'une ombre portée, et
    /// `clear` recycle les sous-scènes jusqu'à `OPACITY_LAYER_POOL_LIMIT`.
    #[test]
    fn opacity_layer_bounds_include_drop_shadow_and_clear_pools_subscenes() {
        let mut scene = Scene::default();
        let mut child = scene.take_opacity_scene();
        child.insert_primitive(quad(100., 50., 200., 40.));
        child.insert_primitive(drop_shadow(100., 50., 200., 40., 4.));
        scene.push_opacity_layer(child, 0.5, mask(800., 600.));

        assert_eq!(scene.opacity_layers.len(), 1);
        let bounds = scene.opacity_layers[0].bounds;
        assert_eq!(bounds.origin.x.0, 88.);
        assert_eq!(bounds.origin.y.0, 38.);
        assert_eq!(bounds.size.width.0, 224.);
        assert_eq!(bounds.size.height.0, 64.);

        scene.clear();
        assert!(scene.opacity_layers.is_empty());
        assert!(scene.opacity_layer_scenes.is_empty());
        assert_eq!(scene.opacity_layer_pool.len(), 1);
        let reused = scene.take_opacity_scene();
        assert!(reused.quads.capacity() >= 1);
        assert!(scene.opacity_layer_pool.is_empty());
    }

    /// Un calque agrandi au pic d'un rebond (en-tête de la bulle des PNJ dans la bulle) déborde de
    /// ses bornes : le calque qui le contient se dimensionne sur l'étendue agrandie, sinon sa
    /// texture le rognerait.
    #[test]
    fn a_parent_layer_holds_the_scaled_extent_of_its_child_layer() {
        let mut scene = Scene::default();
        let mut dialog = scene.take_opacity_scene();
        dialog.insert_primitive(quad(100., 100., 300., 200.));
        let mut header = dialog.take_opacity_scene();
        header.insert_primitive(quad(100., 100., 300., 40.));
        let scale = LayerScale {
            factor: 1.25,
            pivot: point(ScaledPixels(250.), ScaledPixels(120.)),
        };
        dialog.push_scaled_layer(header, 1., mask(800., 600.), scale);
        scene.push_opacity_layer(dialog, 0.5, mask(800., 600.));

        let bounds = scene.opacity_layers[0].bounds;
        assert_eq!(bounds.origin.x.0, 62.5);
        assert_eq!(bounds.origin.y.0, 95.);
        assert_eq!(bounds.size.width.0, 375.);
        assert_eq!(bounds.size.height.0, 205.);
    }

    /// Une sous-scène vide ne pose aucun calque et retourne à la réserve.
    #[test]
    fn empty_opacity_layer_is_dropped() {
        let mut scene = Scene::default();
        let child = scene.take_opacity_scene();
        scene.push_opacity_layer(child, 0.5, mask(800., 600.));
        assert!(scene.opacity_layers.is_empty());
        assert!(scene.opacity_layer_scenes.is_empty());
        assert_eq!(scene.opacity_layer_pool.len(), 1);
    }

    // BUBBLE: l'opacité d'un sprite seul passe au mélange direct. Deux sprites superposés
    // gardent la composition et le masque du parent continue de découper le groupe.
    #[test]
    fn only_the_single_sprite_can_use_direct_opacity() {
        let mut scene = Scene::default();
        let mut child = scene.take_opacity_scene();
        let sprite = PolychromeSprite {
            order: 0,
            rounded_clip: 0,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Polychrome,
                },
                tile_id: TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            grayscale: false.into(),
            opacity: 0.75,
            bounds: mask(20., 20.).bounds,
            content_mask: mask(18., 20.),
            corner_radii: Corners::default(),
        };
        child.push_layer(sprite.bounds);
        child.insert_primitive(sprite);
        child.pop_layer();
        scene.push_opacity_layer(child, 0.5, mask(16., 20.));
        assert!(scene.opacity_layers.is_empty());
        assert_eq!(scene.polychrome_sprites[0].opacity, 0.375);
        assert_eq!(
            scene.polychrome_sprites[0].content_mask.bounds,
            mask(16., 20.).bounds
        );

        let mut child = scene.take_opacity_scene();
        child.insert_primitive(sprite);
        child.insert_primitive(sprite);
        scene.push_opacity_layer(child, 0.5, mask(16., 20.));
        assert_eq!(scene.opacity_layers.len(), 1);
    }

    /// `replay` recopie la sous-scène et adopte ses clips arrondis sans garder d'indice vers
    /// la scène précédente.
    #[test]
    fn replay_copies_opacity_subscene_and_its_rounded_clips() {
        let mut prev = Scene::default();
        let mut child = prev.take_opacity_scene();
        let clip = child.push_rounded_clip(
            RoundedClipShape {
                bounds: Bounds {
                    origin: point(ScaledPixels(10.), ScaledPixels(20.)),
                    size: size(ScaledPixels(100.), ScaledPixels(40.)),
                },
                corner_radii: Corners::all(ScaledPixels(8.)),
            },
            0,
        );
        let mut q = quad(10., 20., 100., 40.);
        q.set_rounded_clip(clip);
        child.insert_primitive(q);
        prev.push_opacity_layer(child, 0.4, mask(800., 600.));
        prev.finish();

        let mut next = Scene::default();
        next.replay(0..prev.len(), &prev);
        next.finish();

        assert_eq!(next.opacity_layers.len(), 1);
        assert_eq!(next.opacity_layer_scenes.len(), 1);
        assert_eq!(next.opacity_layers[0].opacity, 0.4);
        let replayed_child = &next.opacity_layer_scenes[next.opacity_layers[0].scene_index];
        assert_eq!(replayed_child.quads.len(), 1);
        assert_eq!(replayed_child.quads[0].rounded_clip(), 1);
        assert_eq!(replayed_child.rounded_clips.len(), 2);
        assert_ne!(replayed_child.generation(), 0);
    }

    /// Un glyphe mis à l'échelle garde une englobante serrée au lieu d'étirer le calque à tout
    /// le masque du viewport.
    #[test]
    fn transformed_monochrome_sprite_keeps_tight_opacity_bounds() {
        let mut scene = Scene::default();
        let mut child = scene.take_opacity_scene();
        let sprite = MonochromeSprite {
            order: 0,
            rounded_clip: 0,
            bounds: Bounds {
                origin: point(ScaledPixels(100.), ScaledPixels(50.)),
                size: size(ScaledPixels(20.), ScaledPixels(10.)),
            },
            content_mask: mask(1920., 1080.),
            color: hsla(0., 0., 1., 1.),
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            transformation: TransformationMatrix {
                rotation_scale: [[1.5, 0.], [0., 1.5]],
                translation: [10., 20.],
            },
        };
        child.insert_primitive(sprite);
        scene.push_opacity_layer(child, 0.5, mask(1920., 1080.));

        assert_eq!(scene.opacity_layers.len(), 1);
        let bounds = scene.opacity_layers[0].bounds;
        // 100*1.5 + 10 = 160 ; 120*1.5 + 10 = 190 ; marge 1 px -> [159, 191] (largeur 32).
        // 50*1.5 + 20 = 95 ; 60*1.5 + 20 = 110 ; marge 1 px -> [94, 111] (hauteur 17).
        assert_eq!(bounds.origin.x.0, 159.);
        assert_eq!(bounds.origin.y.0, 94.);
        assert_eq!(bounds.size.width.0, 32.);
        assert_eq!(bounds.size.height.0, 17.);
    }
}
