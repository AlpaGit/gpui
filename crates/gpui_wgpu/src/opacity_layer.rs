// BUBBLE: géométrie et décalage de coordonnées des calques d'opacité de groupe
// (`Window::with_opacity_layer`), séparés de `wgpu_renderer.rs` pour garder le moteur lisible.

use bytemuck::{Pod, Zeroable};
use gpui::{
    Bounds, ContentMask, LayerScale, Path, Point, RoundedClip, ScaledPixels, Scene, Size,
    TransformationMatrix,
};

/// Paramètres uniformes d'un calque d'opacité (`OpacityLayerParams` de `shaders.wgsl`, 32 octets).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct OpacityLayerParams {
    pub bounds: [f32; 4],
    pub uv_max: [f32; 2],
    pub opacity: f32,
    pub pad: f32,
}

/// Rectangle entier d'un calque d'opacité dans l'espace pixels de la fenêtre.
/// `Copy` : quatre entiers passés par valeur pendant la préparation et le rendu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Rectangle entier (en pixels de la fenêtre) d'un calque borné à son masque et au rectangle
/// de son parent. `None` si le calque est vide, hors écran ou non fini.
pub(crate) fn clipped_layer_rect(
    bounds: Bounds<ScaledPixels>,
    mask: Bounds<ScaledPixels>,
    parent: LayerRect,
) -> Option<LayerRect> {
    let clipped = bounds.intersect(&mask);
    if clipped.is_empty()
        || !clipped.origin.x.0.is_finite()
        || !clipped.origin.y.0.is_finite()
        || !clipped.size.width.0.is_finite()
        || !clipped.size.height.0.is_finite()
    {
        return None;
    }
    let min_x = parent.x as f32;
    let min_y = parent.y as f32;
    let max_x = (parent.x + parent.width) as f32;
    let max_y = (parent.y + parent.height) as f32;
    let x0 = clipped.origin.x.0.floor().clamp(min_x, max_x) as u32;
    let y0 = clipped.origin.y.0.floor().clamp(min_y, max_y) as u32;
    let x1 = (clipped.origin.x.0 + clipped.size.width.0)
        .ceil()
        .clamp(min_x, max_x) as u32;
    let y1 = (clipped.origin.y.0 + clipped.size.height.0)
        .ceil()
        .clamp(min_y, max_y) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(LayerRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

#[inline]
fn shift_point(point: Point<ScaledPixels>, ox: f32, oy: f32) -> Point<ScaledPixels> {
    Point {
        x: ScaledPixels(point.x.0 - ox),
        y: ScaledPixels(point.y.0 - oy),
    }
}

#[inline]
fn shift_bounds(bounds: Bounds<ScaledPixels>, ox: f32, oy: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: shift_point(bounds.origin, ox, oy),
        size: bounds.size,
    }
}

#[inline]
fn shift_mask(mask: ContentMask<ScaledPixels>, ox: f32, oy: f32) -> ContentMask<ScaledPixels> {
    ContentMask {
        bounds: shift_bounds(mask.bounds, ox, oy),
    }
}

/// Rectangle où coller la texture du calque `rect`, relatif au rectangle `parent`, recollé à
/// l'échelle du calque autour de son pivot (pixels de la fenêtre).
pub(crate) fn scaled_parent_bounds(rect: LayerRect, parent: LayerRect, scale: LayerScale) -> [f32; 4] {
    let placed = scale.apply(Bounds {
        origin: Point {
            x: ScaledPixels(rect.x as f32),
            y: ScaledPixels(rect.y as f32),
        },
        size: Size {
            width: ScaledPixels(rect.width as f32),
            height: ScaledPixels(rect.height as f32),
        },
    });
    [
        placed.origin.x.0 - parent.x as f32,
        placed.origin.y.0 - parent.y as f32,
        placed.size.width.0,
        placed.size.height.0,
    ]
}

/// Conjugue une transformation affine par la translation `(-ox, -oy)` : si le point d'origine `p`
/// devenait `M(p)`, le point décalé `p - o` devient `M(p) - o = R * (p - o) + (t + R * o - o)`.
#[inline]
pub(crate) fn shift_transform(
    mut transform: TransformationMatrix,
    ox: f32,
    oy: f32,
) -> TransformationMatrix {
    if transform == TransformationMatrix::unit() {
        return transform;
    }
    let [[r00, r01], [r10, r11]] = transform.rotation_scale;
    transform.translation[0] += r00 * ox + r01 * oy - ox;
    transform.translation[1] += r10 * ox + r11 * oy - oy;
    transform
}

/// Remappe l'indice d'un clip arrondi de `src` dans la table concaténée `combined_clips`.
/// Si le plafond WebGL2 est atteint, remonte la chaîne des parents jusqu'à un ancêtre inscrit.
fn remap_clip(src_clips: &[RoundedClip], mut index: u32, base: u32, max_clips: usize) -> u32 {
    while index != 0 {
        let mapped = base.saturating_add(index);
        if (mapped as usize) < max_clips {
            return mapped;
        }
        let Some(clip) = src_clips.get(index as usize) else {
            return 0;
        };
        index = clip.parent;
    }
    0
}

/// Recopie les primitives de `src` dans `dst` (en réutilisant sa capacité) en décalant leurs
/// coordonnées de `(-ox, -oy)` et en ajoutant les clips arrondis de `src` à `combined_clips`.
/// Les chemins décalés sont renvoyés dans `shifted_paths` (vide si `src.paths` est vide).
pub(crate) fn shift_scene_into(
    src: &Scene,
    dst: &mut Scene,
    ox: f32,
    oy: f32,
    max_clips: usize,
    combined_clips: &mut Vec<RoundedClip>,
    shifted_paths: &mut Vec<Path<ScaledPixels>>,
) {
    dst.clear();
    shifted_paths.clear();

    let clip_base = if src.rounded_clips.len() > 1 {
        if combined_clips.is_empty() {
            combined_clips.push(RoundedClip::default());
        }
        let base = (combined_clips.len() - 1) as u32;
        for clip in &src.rounded_clips[1..] {
            if combined_clips.len() >= max_clips {
                break;
            }
            let mut shifted = *clip;
            shifted.shape.bounds = shift_bounds(shifted.shape.bounds, ox, oy);
            shifted.parent = remap_clip(&src.rounded_clips, shifted.parent, base, max_clips);
            combined_clips.push(shifted);
        }
        base
    } else {
        0
    };
    let remap = |index: u32| remap_clip(&src.rounded_clips, index, clip_base, max_clips);

    dst.shadows.extend(src.shadows.iter().map(|shadow| {
        let mut s = *shadow;
        s.bounds = shift_bounds(s.bounds, ox, oy);
        s.content_mask = shift_mask(s.content_mask, ox, oy);
        s.element_bounds = shift_bounds(s.element_bounds, ox, oy);
        s.rounded_clip = remap(s.rounded_clip);
        s
    }));
    dst.quads.extend(src.quads.iter().map(|quad| {
        let mut q = *quad;
        q.bounds = shift_bounds(q.bounds, ox, oy);
        q.content_mask = shift_mask(q.content_mask, ox, oy);
        let clip = q.rounded_clip();
        if clip != 0 {
            q.set_rounded_clip(remap(clip));
        }
        q
    }));
    dst.underlines
        .extend(src.underlines.iter().map(|underline| {
            let mut u = *underline;
            u.bounds = shift_bounds(u.bounds, ox, oy);
            u.content_mask = shift_mask(u.content_mask, ox, oy);
            u.rounded_clip = remap(u.rounded_clip);
            u
        }));
    dst.monochrome_sprites
        .extend(src.monochrome_sprites.iter().map(|sprite| {
            let mut s = *sprite;
            s.bounds = shift_bounds(s.bounds, ox, oy);
            s.content_mask = shift_mask(s.content_mask, ox, oy);
            s.transformation = shift_transform(s.transformation, ox, oy);
            s.rounded_clip = remap(s.rounded_clip);
            s
        }));
    dst.subpixel_sprites
        .extend(src.subpixel_sprites.iter().map(|sprite| {
            let mut s = *sprite;
            s.bounds = shift_bounds(s.bounds, ox, oy);
            s.content_mask = shift_mask(s.content_mask, ox, oy);
            s.transformation = shift_transform(s.transformation, ox, oy);
            s.rounded_clip = remap(s.rounded_clip);
            s
        }));
    dst.polychrome_sprites
        .extend(src.polychrome_sprites.iter().map(|sprite| {
            let mut s = *sprite;
            s.bounds = shift_bounds(s.bounds, ox, oy);
            s.content_mask = shift_mask(s.content_mask, ox, oy);
            s.rounded_clip = remap(s.rounded_clip);
            s
        }));
    dst.polychrome_effect_sprites
        .extend(src.polychrome_effect_sprites.iter().map(|sprite| {
            let mut s = *sprite;
            s.bounds = shift_bounds(s.bounds, ox, oy);
            s.content_mask = shift_mask(s.content_mask, ox, oy);
            s.transformation = shift_transform(s.transformation, ox, oy);
            s.rounded_clip = remap(s.rounded_clip);
            s
        }));
    dst.surfaces.extend(src.surfaces.iter().map(|surface| {
        // Clone limité aux surfaces externes dans un calque d'opacité (`ExternalTexturePaint` est
        // fait de scalaires, sans allocation).
        let mut s = surface.clone();
        s.bounds = shift_bounds(s.bounds, ox, oy);
        s.content_mask = shift_mask(s.content_mask, ox, oy);
        s.rounded_clip = remap(s.rounded_clip);
        s
    }));
    if !src.paths.is_empty() {
        // Un chemin dans un calque d'opacité : ses sommets doivent être décalés pour la
        // rastérisation pendant l'encodage (rare ; aucun dans les scènes `bubble-ui`).
        shifted_paths.reserve(src.paths.len());
        for path in &src.paths {
            let mut p = path.clone();
            p.bounds = shift_bounds(p.bounds, ox, oy);
            p.content_mask = shift_mask(p.content_mask, ox, oy);
            for vertex in &mut p.vertices {
                vertex.xy_position = shift_point(vertex.xy_position, ox, oy);
                vertex.content_mask = shift_mask(vertex.content_mask, ox, oy);
            }
            shifted_paths.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Corners, Radians, RoundedClipShape, Shadow, Size, hsla, point, size};

    /// BUBBLE: un calque à l'échelle se recolle autour de son pivot, relatif à son parent.
    #[test]
    fn scaled_parent_bounds_scale_around_the_pivot() {
        let rect = LayerRect {
            x: 100,
            y: 50,
            width: 200,
            height: 100,
        };
        let parent = LayerRect {
            x: 10,
            y: 20,
            width: 800,
            height: 600,
        };
        let half = LayerScale {
            factor: 0.5,
            pivot: point(ScaledPixels(200.), ScaledPixels(100.)),
        };
        assert_eq!(
            scaled_parent_bounds(rect, parent, half),
            [140., 55., 100., 50.]
        );
        assert_eq!(
            scaled_parent_bounds(rect, parent, LayerScale::NONE),
            [90., 30., 200., 100.]
        );
    }

    #[test]
    fn clipped_layer_rect_rounds_outward_and_clamps_to_parent() {
        let bounds = Bounds {
            origin: point(ScaledPixels(-2.3), ScaledPixels(10.6)),
            size: size(ScaledPixels(50.2), ScaledPixels(20.1)),
        };
        let mask = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: size(ScaledPixels(100.), ScaledPixels(25.)),
        };
        let parent = LayerRect {
            x: 0,
            y: 0,
            width: 40,
            height: 30,
        };
        assert_eq!(
            clipped_layer_rect(bounds, mask, parent),
            Some(LayerRect {
                x: 0,
                y: 10,
                width: 40,
                height: 15,
            })
        );
    }

    #[test]
    fn shift_transform_preserves_rotation_around_pivot() {
        // Rotation de 90 degrés autour du pivot (100, 100).
        let pivot = point(ScaledPixels(100.), ScaledPixels(100.));
        let neg_pivot = point(ScaledPixels(-100.), ScaledPixels(-100.));
        let rot = TransformationMatrix::unit()
            .translate(pivot)
            .rotate(Radians(std::f32::consts::FRAC_PI_2))
            .translate(neg_pivot);

        let ox = 80.;
        let oy = 70.;
        let shifted = shift_transform(rot, ox, oy);

        // Point d'origine (110, 100) devient (100, 110) ; décalé de (-80, -70) : (30, 30) -> (20, 40).
        let input = point(gpui::px(30.), gpui::px(30.));
        let output = shifted.apply(input);
        assert!((f32::from(output.x) - 20.).abs() < 1e-3, "{output:?}");
        assert!((f32::from(output.y) - 40.).abs() < 1e-3, "{output:?}");
    }

    #[test]
    fn shift_scene_into_shifts_shadow_and_remaps_rounded_clips() {
        let mut src = Scene::default();
        let clip_a = src.push_rounded_clip(
            RoundedClipShape {
                bounds: Bounds {
                    origin: point(ScaledPixels(50.), ScaledPixels(60.)),
                    size: Size {
                        width: ScaledPixels(100.),
                        height: ScaledPixels(40.),
                    },
                },
                corner_radii: Corners::all(ScaledPixels(8.)),
            },
            0,
        );
        let clip_b = src.push_rounded_clip(
            RoundedClipShape {
                bounds: Bounds {
                    origin: point(ScaledPixels(55.), ScaledPixels(65.)),
                    size: Size {
                        width: ScaledPixels(90.),
                        height: ScaledPixels(30.),
                    },
                },
                corner_radii: Corners::all(ScaledPixels(4.)),
            },
            clip_a,
        );
        src.shadows.push(Shadow {
            order: 0,
            blur_radius: ScaledPixels(4.),
            bounds: Bounds {
                origin: point(ScaledPixels(60.), ScaledPixels(70.)),
                size: size(ScaledPixels(20.), ScaledPixels(10.)),
            },
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(50.), ScaledPixels(60.)),
                    size: size(ScaledPixels(100.), ScaledPixels(40.)),
                },
            },
            color: hsla(0., 0., 0., 0.5),
            element_bounds: Bounds {
                origin: point(ScaledPixels(58.), ScaledPixels(68.)),
                size: size(ScaledPixels(24.), ScaledPixels(14.)),
            },
            element_corner_radii: Corners::default(),
            inset: 0,
            rounded_clip: clip_b,
        });

        let mut dst = Scene::default();
        // Deux entrées déjà présentes dans la scène principale (0 = aucun, 1 = clip principal).
        let mut combined = vec![RoundedClip::default(), RoundedClip::default()];
        let mut paths = Vec::new();
        shift_scene_into(&src, &mut dst, 50., 60., 16, &mut combined, &mut paths);

        assert_eq!(combined.len(), 4);
        assert_eq!(combined[2].shape.bounds.origin.x.0, 0.);
        assert_eq!(combined[2].shape.bounds.origin.y.0, 0.);
        assert_eq!(combined[2].parent, 0);
        assert_eq!(combined[3].shape.bounds.origin.x.0, 5.);
        assert_eq!(combined[3].parent, 2);

        let shadow = dst.shadows[0];
        assert_eq!(shadow.bounds.origin.x.0, 10.);
        assert_eq!(shadow.bounds.origin.y.0, 10.);
        assert_eq!(shadow.element_bounds.origin.x.0, 8.);
        assert_eq!(shadow.element_bounds.origin.y.0, 8.);
        assert_eq!(shadow.content_mask.bounds.origin.x.0, 0.);
        assert_eq!(shadow.rounded_clip, 3);
    }
}
