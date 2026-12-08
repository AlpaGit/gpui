//! Image effects (tint, brightness, saturate, hue-rotate, grayscale, mirror, rotation):
//! teinte et les filtres de couleur du client TS (masque CSS ou `background-blend-mode:
//! multiply`, `filter: grayscale() saturate() hue-rotate() brightness()`) et ses transformations
//! (miroir `scale: -1 1`, `rotate`, agrandissement des icônes, `transform-origin`). Dessinés par
//! `Window::paint_image_with_effects` ; une image sans effet garde la primitive de l'amont.

use crate::{Point, Radians, Rgba, Transformation, point};

/// Matrice de couleur appliquée à chaque texel, sur ses valeurs telles qu'elles sont stockées
/// (sRGB, alpha droit), comme les filtres CSS du navigateur. Chaque composante de sortie vaut
/// le produit scalaire de ses coefficients et de (r, g, b), plus son décalage, bornée à
/// [0, 1] ; l'alpha est multiplié par `alpha`. `Copy` : treize nombres, passés par valeur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMatrix {
    /// Lignes rouge, verte et bleue : `[coef. rouge, coef. vert, coef. bleu, décalage]`.
    pub rgb: [[f32; 4]; 3],
    /// Facteur de l'alpha.
    pub alpha: f32,
}

impl ColorMatrix {
    /// Aucun changement.
    pub const IDENTITY: Self = Self {
        rgb: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        alpha: 1.,
    };

    /// Teinte de Unity (`-unity-background-image-tint-color`) : chaque composante multipliée par
    /// celle de `color`, alpha compris. Sur une image blanche, donne exactement `color`. Les
    /// scènes générées du TS (`background-blend-mode: multiply` sous un `mask-image`) donnent
    /// la même couleur quand `color` est opaque ; avec un alpha `a`, elles donnent
    /// `image * (1 - a + a * color)` while preserving the source alpha.
    pub fn tint(color: Rgba) -> Self {
        Self {
            rgb: [
                [color.r, 0., 0., 0.],
                [0., color.g, 0., 0.],
                [0., 0., color.b, 0.],
            ],
            alpha: color.a,
        }
    }

    /// Aplat de `color` à la forme de l'image : sa couleur est ignorée, son alpha gardé
    /// (couleur de fond sous un `mask-image` CSS, sans image dessus).
    pub fn fill(color: Rgba) -> Self {
        Self {
            rgb: [
                [0., 0., 0., color.r],
                [0., 0., 0., color.g],
                [0., 0., 0., color.b],
            ],
            alpha: color.a,
        }
    }

    /// CSS `grayscale(amount)`, `amount` borné à [0, 1] comme en CSS (Filter Effects Module
    /// Level 1, matrice `grayscale`).
    pub fn grayscale(amount: f32) -> Self {
        let s = 1. - amount.clamp(0., 1.);
        Self::rgb_only([
            [
                0.2126 + 0.7874 * s,
                0.7152 - 0.7152 * s,
                0.0722 - 0.0722 * s,
            ],
            [
                0.2126 - 0.2126 * s,
                0.7152 + 0.2848 * s,
                0.0722 - 0.0722 * s,
            ],
            [
                0.2126 - 0.2126 * s,
                0.7152 - 0.7152 * s,
                0.0722 + 0.9278 * s,
            ],
        ])
    }

    /// CSS `saturate(amount)`, `amount` positif (matrice `saturate` de feColorMatrix).
    pub fn saturate(amount: f32) -> Self {
        let s = amount.max(0.);
        Self::rgb_only([
            [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
            [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
            [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s],
        ])
    }

    /// CSS `hue-rotate(angle)` (matrice `hueRotate` de feColorMatrix).
    pub fn hue_rotate(angle: Radians) -> Self {
        let (sin, cos) = angle.0.sin_cos();
        Self::rgb_only([
            [
                0.213 + cos * 0.787 - sin * 0.213,
                0.715 - cos * 0.715 - sin * 0.715,
                0.072 - cos * 0.072 + sin * 0.928,
            ],
            [
                0.213 - cos * 0.213 + sin * 0.143,
                0.715 + cos * 0.285 + sin * 0.140,
                0.072 - cos * 0.072 - sin * 0.283,
            ],
            [
                0.213 - cos * 0.213 - sin * 0.787,
                0.715 - cos * 0.715 + sin * 0.715,
                0.072 + cos * 0.928 + sin * 0.072,
            ],
        ])
    }

    /// CSS `brightness(amount)`, `amount` positif : chaque composante multipliée.
    pub fn brightness(amount: f32) -> Self {
        let b = amount.max(0.);
        Self::rgb_only([[b, 0., 0.], [0., b, 0.], [0., 0., b]])
    }

    /// `self` puis `next` en une seule matrice, dans l'ordre d'une liste de filtres CSS
    /// (`filter: a b`). Le navigateur borne les composantes à [0, 1] après chaque filtre, la
    /// matrice composée seulement à la fin : identique quand `self` reste dans [0, 1] (teinte,
    /// aplat, `grayscale`, `saturate` et `brightness` jusqu'à 1). Sinon (`brightness` au-dessus
    /// de 1, `saturate` au-dessus de 1, `hue-rotate`), les deux filtres vont dans les deux
    /// étapes de `ImageEffects::color`, bornées chacune.
    pub fn then(self, next: Self) -> Self {
        let mut rgb = [[0.; 4]; 3];
        for (out, next_row) in rgb.iter_mut().zip(next.rgb) {
            for column in 0..4 {
                out[column] = (0..3)
                    .map(|k| next_row[k] * self.rgb[k][column])
                    .sum::<f32>();
            }
            out[3] += next_row[3];
        }
        Self {
            rgb,
            alpha: self.alpha * next.alpha,
        }
    }

    /// Les trois lignes en virgule fixe sur 16 bits signés, au pas de 1/2048 (de -16 à 16),
    /// deux valeurs par mot, la première dans les 16 bits de poids faible : `[coef. rouge |
    /// coef. vert, coef. bleu | décalage]`. Écart de 1/4096 au plus par valeur, sous 1/255 sur
    /// la couleur ; une valeur hors de [-16, 16] est bornée, aucun filtre CSS du client n'en
    /// approche. Ainsi la primitive ne fait pas grossir les autres (`PolychromeEffectSprite`),
    /// et `color_row` de `shaders.wgsl` la lit par décalages, sans la capacité GPU que demande
    /// `unpack2x16float` (absente de Vulkan sous Mesa sans `SHADER_F16`).
    pub(crate) fn packed_rows(&self) -> [[u32; 2]; 3] {
        let fixed =
            |value: f32| u32::from((value * 2048.).round().clamp(-32768., 32767.) as i16 as u16);
        self.rgb
            .map(|[r, g, b, offset]| [fixed(r) | fixed(g) << 16, fixed(b) | fixed(offset) << 16])
    }

    fn rgb_only(coefficients: [[f32; 3]; 3]) -> Self {
        let [r, g, b] = coefficients;
        Self {
            rgb: [
                [r[0], r[1], r[2], 0.],
                [g[0], g[1], g[2], 0.],
                [b[0], b[1], b[2], 0.],
            ],
            alpha: 1.,
        }
    }
}

impl Default for ColorMatrix {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Effets d'une image : couleur, puis transformation affine autour de `transform_origin`.
/// La transformation déplace aussi les coins arrondis ; le découpage du parent s'applique
/// après elle, comme en CSS. Elle ne change ni la mise en page ni la zone de clic de
/// l'élément. `Copy` : des valeurs, passées à chaque peinture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageEffects {
    /// Couleur de chaque texel, en deux étapes bornées chacune à [0, 1] comme deux filtres CSS
    /// successifs : `[a, b]` rend exactement `filter: a b`. Toutes les chaînes de filtres du
    /// client TS en ont au plus deux ; des filtres qui restent dans [0, 1] se composent dans
    /// une étape avec `ColorMatrix::then`. Transmises au GPU en virgule fixe sur 16 bits
    /// (`ColorMatrix::packed_rows`, écart sous 1/255).
    pub color: [ColorMatrix; 2],
    /// Miroir (échelle négative), rotation, échelle et translation de l'image.
    pub transformation: Transformation,
    /// Point fixe de la transformation, en fraction de la boîte de l'élément (CSS
    /// `transform-origin`) : (0,5 ; 0,5) au centre, (0,5 ; 1) au milieu du bas.
    pub transform_origin: Point<f32>,
    /// Texels filtrés prémultipliés, comme sous un autre effet, pour une image agrandie dont la
    /// couleur et l'alpha varient ensemble : le sprite ordinaire les filtre séparément.
    pub premultiplied_filter: bool,
}

impl ImageEffects {
    /// Vrai si l'image se dessine telle quelle.
    pub fn is_identity(&self) -> bool {
        !self.premultiplied_filter
            && self.color == [ColorMatrix::IDENTITY; 2]
            && self.transformation == Transformation::default()
    }
}

impl Default for ImageEffects {
    fn default() -> Self {
        Self {
            color: [ColorMatrix::IDENTITY; 2],
            transformation: Transformation::default(),
            transform_origin: point(0.5, 0.5),
            premultiplied_filter: false,
        }
    }
}
