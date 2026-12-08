use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, Pixels, Point, Size,
    Style, Window, size,
    util::{ceil_to_device_pixel, round_stroke_to_device_pixel, round_to_device_pixel},
};
use collections::{FxHashMap, FxHashSet};
use std::{cell::Cell, fmt::Debug, ops::Range};
use taffy::{
    TaffyTree, TraversePartialTree as _,
    geometry::{Point as TaffyPoint, Rect as TaffyRect, Size as TaffySize},
    prelude::{max_content, min_content},
    style::AvailableSpace as TaffyAvailableSpace,
    tree::NodeId,
};

#[cfg(feature = "stacker")]
type StackSafe<T> = stacksafe::StackSafe<T>;
#[cfg(not(feature = "stacker"))]
type StackSafe<T> = T;

type MeasureFn =
    dyn FnMut(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>;
type NodeMeasureFn = StackSafe<Box<MeasureFn>>;

struct NodeContext {
    measure: NodeMeasureFn,
    /// BUBBLE: taille mesurée arrondie au pixel de l'appareil supérieur avant la mise en page
    /// (choix de l'amont), ou gardée fractionnaire comme en CSS
    /// (`request_measured_layout_unsnapped`).
    snap_to_device_pixels: bool,
}
pub struct TaffyLayoutEngine {
    taffy: TaffyTree<NodeContext>,
    absolute_layout_bounds: FxHashMap<LayoutId, Bounds<Pixels>>,
    /// BUBBLE: absolute border-box origin in device pixels, whole at an isolated origin.
    absolute_outer_origins: FxHashMap<LayoutId, Point<f32>>,
    // BUBBLE: composited layer roots explicitly marked during layout requests.
    isolated_layout_origins: FxHashSet<LayoutId>,
    computed_layouts: FxHashSet<LayoutId>,
    layout_bounds_scratch_space: Vec<LayoutId>,
    /// BUBBLE: pixels de l'appareil par pixel de design des styles demandés en ce moment
    /// (`Window::with_layout_design_unit`) ; `None` : longueurs au 1/64 de pixel de l'appareil.
    design_unit: Option<f32>,
}

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";

impl TaffyLayoutEngine {
    pub fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            absolute_layout_bounds: FxHashMap::default(),
            absolute_outer_origins: FxHashMap::default(),
            isolated_layout_origins: FxHashSet::default(), // BUBBLE
            computed_layouts: FxHashSet::default(),
            layout_bounds_scratch_space: Vec::new(),
            design_unit: None, // BUBBLE
        }
    }

    /// BUBBLE: unité de design des styles demandés jusqu'au prochain appel, rendue par l'appel
    /// (`Window::with_layout_design_unit`).
    pub fn replace_design_unit(&mut self, unit: Option<f32>) -> Option<f32> {
        std::mem::replace(&mut self.design_unit, unit)
    }

    pub fn clear(&mut self) {
        self.taffy.clear();
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        self.isolated_layout_origins.clear(); // BUBBLE: identifiers are reused next frame.
        self.computed_layouts.clear();
    }

    pub fn request_layout(
        &mut self,
        style: Style,
        rem_size: Pixels,
        scale_factor: f32,
        children: &[LayoutId],
    ) -> LayoutId {
        // BUBBLE: longueurs converties dans l'unité de design demandée.
        let taffy_style =
            in_design_unit(self.design_unit, || style.to_taffy(rem_size, scale_factor));

        if children.is_empty() {
            self.taffy
                .new_leaf(taffy_style)
                .expect(EXPECT_MESSAGE)
                .into()
        } else {
            self.taffy
                // This is safe because LayoutId is repr(transparent) to taffy::tree::NodeId.
                .new_with_children(taffy_style, LayoutId::to_taffy_slice(children))
                .expect(EXPECT_MESSAGE)
                .into()
        }
    }

    pub fn request_measured_layout(
        &mut self,
        style: Style,
        rem_size: Pixels,
        scale_factor: f32,
        measure: impl FnMut(
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
    ) -> LayoutId {
        // BUBBLE: corps déplacé dans `request_measured_layout_with`, partagé avec la variante
        // sans arrondi.
        self.request_measured_layout_with(style, rem_size, scale_factor, measure, true)
    }

    /// BUBBLE: comme `request_measured_layout`, sans arrondir la taille mesurée avant la mise
    /// en page : les bords de la feuille se calent sur les pixels après, comme en CSS (une
    /// ligne de 22,4 px garde ses 22,4 px, scènes de `bubble-ui`). Les longueurs écrites dans le
    /// style restent arrondies avant la mise en page, comme partout dans GPUI.
    pub fn request_measured_layout_unsnapped(
        &mut self,
        style: Style,
        rem_size: Pixels,
        scale_factor: f32,
        measure: impl FnMut(
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
    ) -> LayoutId {
        self.request_measured_layout_with(style, rem_size, scale_factor, measure, false)
    }

    fn request_measured_layout_with(
        &mut self,
        style: Style,
        rem_size: Pixels,
        scale_factor: f32,
        measure: impl FnMut(
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
        snap_to_device_pixels: bool,
    ) -> LayoutId {
        // BUBBLE: longueurs converties dans l'unité de design demandée.
        let taffy_style =
            in_design_unit(self.design_unit, || style.to_taffy(rem_size, scale_factor));
        let measure = Box::new(measure) as Box<MeasureFn>;
        #[cfg(feature = "stacker")]
        let measure = StackSafe::new(measure);

        self.taffy
            .new_leaf_with_context(
                taffy_style,
                NodeContext {
                    measure,
                    snap_to_device_pixels,
                },
            )
            .expect(EXPECT_MESSAGE)
            .into()
    }

    /// Treats any `auto` dimension of the given node's style as filling `size`.
    ///
    /// This is applied to window roots before layout so they behave like the
    /// root element on the web, which stretches to fill the initial containing
    /// block (the viewport) unless given an explicit size. Explicitly styled
    /// dimensions are preserved.
    pub fn stretch_auto_size_to_fill(
        &mut self,
        id: LayoutId,
        size: Size<Pixels>,
        scale_factor: f32,
    ) {
        let style = self.taffy.style(id.0).expect(EXPECT_MESSAGE);
        let stretch_width = style.size.width.is_auto();
        let stretch_height = style.size.height.is_auto();
        if !stretch_width && !stretch_height {
            return;
        }
        let mut style = style.clone();
        if stretch_width {
            style.size.width =
                taffy::style::Dimension::length(round_to_device_pixel(size.width.0, scale_factor));
        }
        if stretch_height {
            style.size.height =
                taffy::style::Dimension::length(round_to_device_pixel(size.height.0, scale_factor));
        }
        self.taffy.set_style(id.0, style).expect(EXPECT_MESSAGE);
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn count_all_children(&self, parent: LayoutId) -> anyhow::Result<u32> {
        let mut count = 0;

        for child in self.taffy.children(parent.0)? {
            // Count this child.
            count += 1;

            // Count all of this child's children.
            count += self.count_all_children(LayoutId(child))?
        }

        Ok(count)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn max_depth(&self, depth: u32, parent: LayoutId) -> anyhow::Result<u32> {
        println!(
            "{parent:?} at depth {depth} has {} children",
            self.taffy.child_count(parent.0)
        );

        let mut max_child_depth = 0;

        for child in self.taffy.children(parent.0)? {
            max_child_depth = std::cmp::max(max_child_depth, self.max_depth(0, LayoutId(child))?);
        }

        Ok(depth + 1 + max_child_depth)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn get_edges(&self, parent: LayoutId) -> anyhow::Result<Vec<(LayoutId, LayoutId)>> {
        let mut edges = Vec::new();

        for child in self.taffy.children(parent.0)? {
            edges.push((parent, LayoutId(child)));

            edges.extend(self.get_edges(LayoutId(child))?);
        }

        Ok(edges)
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    pub fn compute_layout(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Leaving this here until we have a better instrumentation approach.
        // println!("Laying out {} children", self.count_all_children(id)?);
        // println!("Max layout depth: {}", self.max_depth(0, id)?);

        // Output the edges (branches) of the tree in Mermaid format for visualization.
        // println!("Edges:");
        // for (a, b) in self.get_edges(id)? {
        //     println!("N{} --> N{}", u64::from(a), u64::from(b));
        // }
        //

        if !self.computed_layouts.insert(id) {
            let stack = &mut self.layout_bounds_scratch_space;
            stack.push(id);
            while let Some(id) = stack.pop() {
                self.absolute_layout_bounds.remove(&id);
                self.absolute_outer_origins.remove(&id);
                stack.extend(
                    self.taffy
                        .children(id.into())
                        .expect(EXPECT_MESSAGE)
                        .into_iter()
                        .map(LayoutId::from),
                );
            }
        }

        let scale_factor = window.scale_factor();

        let transform = |v: AvailableSpace| match v {
            AvailableSpace::Definite(pixels) => {
                AvailableSpace::Definite(Pixels(pixels.0 * scale_factor))
            }
            AvailableSpace::MinContent => AvailableSpace::MinContent,
            AvailableSpace::MaxContent => AvailableSpace::MaxContent,
        };
        let available_space = size(
            transform(available_space.width),
            transform(available_space.height),
        );

        self.taffy
            .compute_layout_with_measure(
                id.into(),
                available_space.into(),
                |input, _id, node_context, style| {
                    taffy::compute_leaf_layout(
                        input,
                        style,
                        |_, _| 0.0,
                        |known_dimensions, available_space| {
                            let Some(node_context) = node_context else {
                                return taffy::geometry::Size::default();
                            };

                            let known_dimensions = Size {
                                width: known_dimensions.width.map(|e| Pixels(e / scale_factor)),
                                height: known_dimensions.height.map(|e| Pixels(e / scale_factor)),
                            };

                            let available_space: Size<AvailableSpace> = available_space.into();
                            let untransform = |ev: AvailableSpace| match ev {
                                AvailableSpace::Definite(pixels) => {
                                    AvailableSpace::Definite(Pixels(pixels.0 / scale_factor))
                                }
                                AvailableSpace::MinContent => AvailableSpace::MinContent,
                                AvailableSpace::MaxContent => AvailableSpace::MaxContent,
                            };
                            let available_space = size(
                                untransform(available_space.width),
                                untransform(available_space.height),
                            );

                            let measured_size: Size<Pixels> = (node_context.measure)(
                                known_dimensions,
                                available_space,
                                window,
                                cx,
                            );
                            // BUBBLE: arrondi de l'amont, ou taille gardée fractionnaire.
                            if node_context.snap_to_device_pixels {
                                snap_measured_size_to_device_pixels(measured_size, scale_factor)
                                    .into()
                            } else {
                                measured_size.map(|d| d.0.max(0.0) * scale_factor).into()
                            }
                        },
                    )
                },
            )
            .expect(EXPECT_MESSAGE);
    }

    // Pixel snapping
    //
    // Painting primitives at non-integer pixel coordinates produces blurry
    // output. Pixel snapping converts layout coordinates into integer
    // device-pixel coordinates so painted edges land exactly on physical
    // pixel boundaries.
    //
    // Non-integer coordinates can arise for several reasons, including:
    //   - flex distribution, percentages, centering, and text measurement
    //     can produce fractional element sizes and positions;
    //   - at fractional scale factors (for example 125% or 150%), integer
    //     logical-pixel values can map to non-integer device-pixel values.
    //
    // We pixel-snap by rounding in device-pixel space, after multiplying
    // by `scale_factor`, so that snapping targets physical pixels. Bounds
    // are divided by `scale_factor` before being returned to GPUI.
    //
    // BUBBLE: les bords de la mise en page se calent désormais comme Blink, demis vers le haut
    // (`snap_like_blink`) ; la règle vers zéro ci-dessous ne vaut plus que pour l'arrondi des
    // longueurs avant la mise en page.
    // Midpoints are rounded toward zero. This is a stylistic choice: a
    // 1-logical-pixel line at 150% scale should render as 1 dp rather than
    // 2 dp.
    //
    // Pixel snapping is done in two phases:
    //
    //  1. Pre-layout metric snapping. Before Taffy computes layout, all
    //     authored absolute lengths are rounded in `to_taffy`. This
    //     includes borders, padding, gaps, and explicit sizes.
    //     Custom-measured leaf nodes have their measured sizes rounded up
    //     to integer device-pixel lengths.
    //
    //  2. Post-layout edge snapping. After Taffy resolves the tree, layout
    //     relationships such as flex shares, grid tracks, percentages, and
    //     centering can produce new fractional edge positions. Boxes now
    //     have edges in absolute coordinates, and snapping must decide
    //     where those edges land on the device-pixel grid.
    //
    // Ideally, post-layout snapping would satisfy:
    //
    //  - Edge closure. Two raw layout edges at the same absolute position
    //    should snap to the same pixel column.
    //  - Translation stability. A component's internal geometry should not
    //    change when it moves to a new absolute position.
    //
    // These goals are in tension because rounding is not associative.
    // The simple local schemes make different tradeoffs:
    //
    //  - Absolute edge rounding gives each window coordinate one answer,
    //    so coincident edges always close globally. But a span's snapped
    //    length is `round(far) - round(near)`, which may change by 1 dp
    //    as its absolute origin moves.
    //
    //  - Parent-relative edge rounding rounds each child inside its
    //    parent's coordinate space. This guarantees translation stability,
    //    but a shared edge reached through different parents can
    //    accumulate different rounding, causing non-closure between
    //    cousins.
    //
    //  - Length rounding rounds each width, height, and thickness
    //    independently and then places boxes from those rounded lengths.
    //    Sizes stay stable under translation, but neighboring boxes derive
    //    their shared boundary from different sources, so closure is not
    //    guaranteed.
    //
    // We apply absolute edge rounding for each element's outer box in
    // post-layout rounding to preserve closure. Border and padding widths
    // are not touched by post-layout rounding; they keep their pre-layout
    // rounded value so that they remain stable under translation.
    //
    // This gives both closure and translation stability in the case that
    // all local metrics are integer device-pixel lengths. Pre-layout
    // rounding covers that in most cases. The exception is metrics
    // resolved by layout relationships, such as percentages. Outer box
    // edges will still close globally, and painted border widths are still
    // snapped independently, but the raw content-box origin can carry a
    // 1dp residual into descendants.

    pub fn layout_bounds(&mut self, id: LayoutId, scale_factor: f32) -> Bounds<Pixels> {
        if let Some(layout) = self.absolute_layout_bounds.get(&id).cloned() {
            return layout;
        }

        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let layout_location = layout.location;
        let layout_size = layout.size;
        let parent = self.taffy.parent(id.0);

        let mut absolute_outer_origin = match parent {
            Some(parent_id) => {
                let parent_id = LayoutId::from(parent_id);
                self.layout_bounds(parent_id, scale_factor);
                let parent_origin = *self
                    .absolute_outer_origins
                    .get(&parent_id)
                    .expect("parent absolute outer origin should be cached");
                parent_origin + Point::from(layout_location)
            }
            None => Point::from(layout_location),
        };
        // BUBBLE: un calque composé par Blink cale son origine et repart de ce pixel pour
        // l'ensemble de ses descendants, avant le calage habituel de chacun de leurs bords.
        if self.isolated_layout_origins.contains(&id) {
            absolute_outer_origin = absolute_outer_origin.map(|axis| snap_like_blink(axis, 0.).0);
        }
        self.absolute_outer_origins
            .insert(id, absolute_outer_origin);

        // BUBBLE: bords calés comme Blink (`snap_like_blink`) au lieu de l'arrondi des demis
        // vers zéro de l'amont : les scènes de `bubble-ui` reproduisent Chromium au pixel.
        let size = Size::from(layout_size);
        let (left, right) = snap_like_blink(absolute_outer_origin.x, size.width);
        let (top, bottom) = snap_like_blink(absolute_outer_origin.y, size.height);
        let snapped_bounds = Bounds::from_corners(
            Point { x: left, y: top },
            Point {
                x: right,
                y: bottom,
            },
        );

        let bounds = (snapped_bounds / scale_factor).map(Pixels);
        self.absolute_layout_bounds.insert(id, bounds);
        bounds
    }

    // BUBBLE: a composited root sets the pixel origin for its descendants.
    pub(crate) fn isolate_layout_origin(&mut self, id: LayoutId) {
        self.isolated_layout_origins.insert(id);
    }

    /// BUBBLE: largeur de la boîte de contenu calculée par taffy, avant le calage des bords
    /// (`layout_bounds`), en pixels logiques.
    pub fn content_width_unsnapped(&self, id: LayoutId, scale_factor: f32) -> Pixels {
        // INVARIANT: `id` vient de `request_layout` de cette frame, comme pour `layout_bounds`.
        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let inner =
            layout.padding.left + layout.padding.right + layout.border.left + layout.border.right;
        Pixels((layout.size.width - inner) / scale_factor)
    }

    /// BUBBLE: boîte de contenu fractionnaire, avec le décalage appliqué à la boîte peinte.
    pub(crate) fn content_bounds_unsnapped(
        &self,
        id: LayoutId,
        painted: Bounds<Pixels>,
        scale: f32,
    ) -> Option<Bounds<Pixels>> {
        // Les deux caches sont remplis ensemble au prepaint et vidés si le layout est recalculé.
        let origin = self
            .absolute_outer_origins
            .get(&id)?
            .map(|value| Pixels(value / scale));
        let offset = painted.origin - self.absolute_layout_bounds.get(&id)?.origin;
        let layout = self.taffy.layout(id.into()).ok()?;
        // Taffy a déjà arrondi les épaisseurs de bordure en pixels de l'appareil.
        let left = layout.border.left + layout.padding.left;
        let top = layout.border.top + layout.padding.top;
        let right = layout.border.right + layout.padding.right;
        let bottom = layout.border.bottom + layout.padding.bottom;
        let inset = Point {
            x: Pixels(left / scale),
            y: Pixels(top / scale),
        };
        let size = Size {
            width: Pixels((layout.size.width - left - right).max(0.) / scale),
            height: Pixels((layout.size.height - top - bottom).max(0.) / scale),
        };
        Some(Bounds::new(origin + offset + inset, size))
    }

    /// BUBBLE: défilement vertical maximal du contenu, descendants débordants compris.
    /// Le bas visible et celui du débordement se calent chacun sur les pixels de l'appareil.
    pub fn vertical_scroll_max(&mut self, id: LayoutId, scale_factor: f32) -> Pixels {
        self.layout_bounds(id, scale_factor);
        let origin = self.absolute_outer_origins[&id];
        // INVARIANT: `id` vient de `request_layout` de cette frame, comme pour `layout_bounds`.
        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let top = origin.y + layout.border.top;
        let height = layout.size.height
            - layout.border.top
            - layout.border.bottom
            - layout.scrollbar_size.height.min(layout.size.height);
        let (_, visible_end) = snap_like_blink(top, height);
        let (_, content_end) = snap_like_blink(top, layout.scrollable_overflow_rect.bottom);
        Pixels((content_end - visible_end).max(0.) / scale_factor)
    }
}

/// BUBBLE: calage d'une boîte sur les pixels de l'appareil, règle de Blink
/// (`third_party/blink/renderer/platform/geometry/layout_unit.h` de Chromium) :
/// - une longueur devient un `LayoutUnit`, `FixedPoint<6, int32_t>` : multiple de 1/64 de
///   pixel, tronqué vers zéro (`value_(ClampRawValue(value * kFixedPointDenominator))`) ;
/// - `Round()` vaut `ToInt() + ((Fraction().RawValue() + 32) >> 6)` : `floor(v + 1/2)`, les
///   demis vers le haut, y compris pour une position négative ;
/// - la position se cale par `Round()`, la taille par `SnapSizeToPixel(size, location)` :
///   `Round(fraction + size) - Round(fraction)`, soit le bord lointain calé lui aussi, et un
///   pixel au moins si la taille dépasse 4/64 de pixel.
///
/// Renvoie les deux bords calés d'un axe, en pixels de l'appareil. Même règle que
/// `ToPixelSnappedRect` de Blink, qui cale aussi le rectangle où se peint l'image d'un `img`
/// (`ImagePainter::PaintIntoRect`).
pub fn snap_like_blink(origin: f32, size: f32) -> (f32, f32) {
    // Une valeur assez proche d'un multiple de 1/64 y est ramenée avant la troncature : le
    // bruit du flottant (50,499996 pour 50,5) ne doit pas faire changer un demi-pixel de côté.
    // Ce bruit vaut quelques ulps de la grandeur : la tolérance en est proportionnelle (huit
    // fois `f32::EPSILON`, 0,12/64 de pixel à 1920 px), avec un plancher près de zéro.
    let layout_unit = |value: f32| {
        let raw = value * 64.;
        let nearest = raw.round();
        let tolerance = (raw.abs() * 8. * f32::EPSILON).max(1e-3);
        if (raw - nearest).abs() <= tolerance {
            nearest
        } else {
            raw.trunc()
        }
    };
    let round = |raw: f32| ((raw + 32.) / 64.).floor();
    let near = round(layout_unit(origin));
    // Le bord lointain se tronque en absolu, comme l'origine du voisin qui le partage : deux
    // troncatures séparées perdraient jusqu'à 1/64 de pixel et ouvriraient une fente d'un
    // pixel entre boîtes voisines. Blink tronque chaque décalage au 1/64 avant de les
    // additionner ; ici la somme flottante se tronque une fois : même résultat pour des
    // décalages déjà multiples de 1/64, 1/64 de pixel d'écart au plus sinon.
    let mut far = round(layout_unit(origin + size));
    let size = layout_unit(size);
    if far == near && size.abs() > 4. {
        far = near + size.signum();
    }
    (near, far)
}

/// A unique identifier for a layout node, generated when requesting a layout from Taffy
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(transparent)]
pub struct LayoutId(NodeId);

impl LayoutId {
    fn to_taffy_slice(node_ids: &[Self]) -> &[taffy::NodeId] {
        // SAFETY: LayoutId is repr(transparent) to taffy::tree::NodeId.
        unsafe { std::mem::transmute::<&[LayoutId], &[taffy::NodeId]>(node_ids) }
    }
}

impl std::hash::Hash for LayoutId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        u64::from(self.0).hash(state);
    }
}

impl From<NodeId> for LayoutId {
    fn from(node_id: NodeId) -> Self {
        Self(node_id)
    }
}

impl From<LayoutId> for NodeId {
    fn from(layout_id: LayoutId) -> NodeId {
        layout_id.0
    }
}

fn snap_measured_size_to_device_pixels(size: Size<Pixels>, scale_factor: f32) -> Size<f32> {
    size.map(|d| ceil_to_device_pixel(d.0.max(0.0), scale_factor))
}

fn border_widths_to_taffy(
    widths: &Edges<AbsoluteLength>,
    rem_size: Pixels,
    scale_factor: f32,
) -> TaffyRect<taffy::style::LengthPercentage> {
    // BUBBLE: dans une unité de design (`in_design_unit`), un trait garde sa largeur réduite
    // (1 px de design, 0,99 px de l'appareil), comme une boîte réduite par `transform` CSS.
    let in_design = DESIGN_UNIT.with(Cell::get).is_some();
    let snap = |w: &AbsoluteLength| {
        let logical = w.to_pixels(rem_size).0;
        taffy::style::LengthPercentage::length(if in_design {
            layout_unit(logical * scale_factor)
        } else {
            round_stroke_to_device_pixel(logical, scale_factor)
        })
    };
    TaffyRect {
        top: snap(&widths.top),
        right: snap(&widths.right),
        bottom: snap(&widths.bottom),
        left: snap(&widths.left),
    }
}

trait ToTaffy<Output> {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> Output;
}

impl ToTaffy<taffy::style::Style> for Style {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Style {
        use taffy::style_helpers::{fr, length, minmax, repeat};

        fn to_grid_line(
            placement: &Range<crate::GridPlacement>,
        ) -> taffy::Line<taffy::GridPlacement> {
            taffy::Line {
                start: placement.start.into(),
                end: placement.end.into(),
            }
        }

        fn to_grid_repeat<T: taffy::style::CheapCloneStr>(
            unit: &Option<GridTemplate>,
        ) -> Vec<taffy::GridTemplateComponent<T>> {
            unit.map(|template| {
                match template.min_size {
                    // grid-template-*: repeat(<number>, minmax(0, 1fr));
                    crate::GridTemplateMinSize::Zero => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(min-content, 1fr));
                    crate::GridTemplateMinSize::MinContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(min_content(), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(0, max-content))
                    crate::GridTemplateMinSize::MaxContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), max_content())],
                        )]
                    }
                }
            })
            .unwrap_or_default()
        }

        taffy::style::Style {
            display: self.display.into(),
            overflow: self.overflow.into(),
            scrollbar_width: self.scrollbar_width.to_taffy(rem_size, scale_factor),
            position: self.position.into(),
            inset: self.inset.to_taffy(rem_size, scale_factor),
            size: self.size.to_taffy(rem_size, scale_factor),
            min_size: self.min_size.to_taffy(rem_size, scale_factor),
            max_size: self.max_size.to_taffy(rem_size, scale_factor),
            aspect_ratio: self.aspect_ratio,
            margin: self.margin.to_taffy(rem_size, scale_factor),
            padding: self.padding.to_taffy(rem_size, scale_factor),
            border: border_widths_to_taffy(&self.border_widths, rem_size, scale_factor),
            align_items: self.align_items.map(Into::into).unwrap_or_default(),
            align_self: self.align_self.map(|x| x.into()),
            align_content: self.align_content.map(Into::into).unwrap_or_default(),
            justify_content: self.justify_content.map(Into::into).unwrap_or_default(),
            gap: self.gap.to_taffy(rem_size, scale_factor),
            flex_direction: self.flex_direction.into(),
            flex_wrap: self.flex_wrap.into(),
            flex_basis: self.flex_basis.to_taffy(rem_size, scale_factor),
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            grid_template_rows: to_grid_repeat(&self.grid_rows),
            grid_template_columns: to_grid_repeat(&self.grid_cols),
            grid_row: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.row))
                .unwrap_or_default(),
            grid_column: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.column))
                .unwrap_or_default(),
            ..Default::default()
        }
    }
}

impl ToTaffy<f32> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> f32 {
        // BUBBLE: longueur gardée au 1/64 de pixel de l'appareil, tronquée comme un `LayoutUnit`
        // de Blink, au lieu du pixel entier de l'amont. À une échelle de scène fractionnaire
        // (le `zoom` CSS du client TS, 1280x720 : 2/3), marges, écarts et tailles arrondis un à
        // un s'additionnaient (carte de connexion décalée de 1,4 px, 1,45 px plus courte que
        // dans Chromium). Les bords des boîtes restent calés à la peinture (`snap_like_blink`),
        // les bordures gardent leur arrondi (`round_stroke_to_device_pixel`).
        layout_unit(self.to_pixels(rem_size).0 * scale_factor)
    }
}

thread_local! {
    /// BUBBLE: unité de design de la conversion de style en cours (`in_design_unit`).
    static DESIGN_UNIT: Cell<Option<f32>> = const { Cell::new(None) };
}

/// BUBBLE: `convert` avec l'unité de design `unit` (pixels de l'appareil par pixel de design).
fn in_design_unit<R>(unit: Option<f32>, convert: impl FnOnce() -> R) -> R {
    let previous = DESIGN_UNIT.with(|cell| cell.replace(unit));
    let converted = convert();
    DESIGN_UNIT.with(|cell| cell.set(previous));
    converted
}

/// BUBBLE: pixels de l'appareil au 1/64, tronqués vers zéro (`LayoutUnit(float)` de Blink).
/// Dans une unité de design, au 1/64 de pixel de design puis réduits, comme Blink met en page
/// une boîte réduite par `transform` CSS avant de la réduire ; une valeur à quelques ulps d'un
/// multiple de 1/64 y est ramenée (le produit 10 × 0,99 / 0,99 vaut 9,999999).
fn layout_unit(device: f32) -> f32 {
    match DESIGN_UNIT.with(Cell::get) {
        None => (device * 64.0).trunc() / 64.0,
        Some(unit) => {
            let raw = device / unit * 64.0;
            let nearest = raw.round();
            let tolerance = (raw.abs() * 8. * f32::EPSILON).max(1e-3);
            let units = if (raw - nearest).abs() <= tolerance {
                nearest
            } else {
                raw.trunc()
            };
            units / 64.0 * unit
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for Length {
    fn to_taffy(
        &self,
        rem_size: Pixels,
        scale_factor: f32,
    ) -> taffy::prelude::LengthPercentageAuto {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::LengthPercentageAuto::auto(),
            // BUBBLE: un inset ou une marge n'a pas de mot-clé de taille ; il vaut `auto`, la règle
            // de taffy pour un mot-clé qui ne se résout pas dans son contexte
            // (`compute/common/sizing_keyword.rs`, l. 25-26, de taffy 0.15).
            Length::MaxContent => taffy::prelude::LengthPercentageAuto::auto(),
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for Length {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::prelude::Dimension {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::Dimension::auto(),
            // BUBBLE: mesuré par taffy sans limite de place (`resolve_sizing_keyword`).
            Length::MaxContent => taffy::prelude::Dimension::max_content(),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentage::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentageAuto::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => taffy::style::Dimension::percent(*fraction),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        taffy::style::LengthPercentage::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        taffy::style::LengthPercentageAuto::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::Dimension> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        taffy::style::Dimension::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl<T, T2> From<TaffyPoint<T>> for Point<T2>
where
    T: Into<T2>,
    T2: Clone + Debug + Default + PartialEq,
{
    fn from(point: TaffyPoint<T>) -> Point<T2> {
        Point {
            x: point.x.into(),
            y: point.y.into(),
        }
    }
}

impl<T, T2> From<Point<T>> for TaffyPoint<T2>
where
    T: Into<T2> + Clone + Debug + Default + PartialEq,
{
    fn from(val: Point<T>) -> Self {
        TaffyPoint {
            x: val.x.into(),
            y: val.y.into(),
        }
    }
}

impl<T, U> ToTaffy<TaffySize<U>> for Size<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffySize<U> {
        TaffySize {
            width: self.width.to_taffy(rem_size, scale_factor),
            height: self.height.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> ToTaffy<TaffyRect<U>> for Edges<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffyRect<U> {
        TaffyRect {
            top: self.top.to_taffy(rem_size, scale_factor),
            right: self.right.to_taffy(rem_size, scale_factor),
            bottom: self.bottom.to_taffy(rem_size, scale_factor),
            left: self.left.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> From<TaffySize<T>> for Size<U>
where
    T: Into<U>,
    U: Clone + Debug + Default + PartialEq,
{
    fn from(taffy_size: TaffySize<T>) -> Self {
        Size {
            width: taffy_size.width.into(),
            height: taffy_size.height.into(),
        }
    }
}

impl<T, U> From<Size<T>> for TaffySize<U>
where
    T: Into<U> + Clone + Debug + Default + PartialEq,
{
    fn from(size: Size<T>) -> Self {
        TaffySize {
            width: size.width.into(),
            height: size.height.into(),
        }
    }
}

/// The space available for an element to be laid out in
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq)]
pub enum AvailableSpace {
    /// The amount of space available is the specified number of pixels
    Definite(Pixels),
    /// The amount of space available is indefinite and the node should be laid out under a min-content constraint
    #[default]
    MinContent,
    /// The amount of space available is indefinite and the node should be laid out under a max-content constraint
    MaxContent,
}

impl AvailableSpace {
    /// Returns a `Size` with both width and height set to `AvailableSpace::MinContent`.
    ///
    /// This function is useful when you want to create a `Size` with the minimum content constraints
    /// for both dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use gpui::AvailableSpace;
    /// let min_content_size = AvailableSpace::min_size();
    /// assert_eq!(min_content_size.width, AvailableSpace::MinContent);
    /// assert_eq!(min_content_size.height, AvailableSpace::MinContent);
    /// ```
    pub const fn min_size() -> Size<Self> {
        Size {
            width: Self::MinContent,
            height: Self::MinContent,
        }
    }
}

impl From<AvailableSpace> for TaffyAvailableSpace {
    fn from(space: AvailableSpace) -> TaffyAvailableSpace {
        match space {
            AvailableSpace::Definite(Pixels(value)) => TaffyAvailableSpace::Definite(value),
            AvailableSpace::MinContent => TaffyAvailableSpace::MinContent,
            AvailableSpace::MaxContent => TaffyAvailableSpace::MaxContent,
        }
    }
}

impl From<TaffyAvailableSpace> for AvailableSpace {
    fn from(space: TaffyAvailableSpace) -> AvailableSpace {
        match space {
            TaffyAvailableSpace::Definite(value) => AvailableSpace::Definite(Pixels(value)),
            TaffyAvailableSpace::MinContent => AvailableSpace::MinContent,
            TaffyAvailableSpace::MaxContent => AvailableSpace::MaxContent,
        }
    }
}

impl From<Pixels> for AvailableSpace {
    fn from(pixels: Pixels) -> Self {
        AvailableSpace::Definite(pixels)
    }
}

impl From<Size<Pixels>> for Size<AvailableSpace> {
    fn from(size: Size<Pixels>) -> Self {
        Size {
            width: AvailableSpace::Definite(size.width),
            height: AvailableSpace::Definite(size.height),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // BUBBLE: les descendants d'un calque repartent du pixel entier de sa racine.
    #[test]
    fn composited_layout_starts_children_at_the_snapped_origin() {
        for (isolated, child_left, layer_height) in [(false, 12., 20.), (true, 13., 21.)] {
            let mut engine = TaffyLayoutEngine::new();
            let absolute = |left, top, extent| Style {
                position: crate::Position::Absolute,
                inset: Edges {
                    left: Pixels(left).into(),
                    top: Pixels(top).into(),
                    ..Default::default()
                },
                size: size(Pixels(extent).into(), Pixels(extent).into()),
                ..Default::default()
            };
            let child = engine.request_layout(absolute(1.75, 0., 5.), Pixels(16.), 1., &[]);
            let layer =
                engine.request_layout(absolute(10.5, 10.5, 20.6875), Pixels(16.), 1., &[child]);
            let root = engine.request_layout(Style::default(), Pixels(16.), 1., &[layer]);
            if isolated {
                engine.isolate_layout_origin(layer);
            }
            engine
                .taffy
                .compute_layout(
                    root.into(),
                    TaffySize {
                        width: TaffyAvailableSpace::Definite(100.),
                        height: TaffyAvailableSpace::Definite(100.),
                    },
                )
                .unwrap();
            assert_eq!(engine.layout_bounds(child, 1.).origin.x, Pixels(child_left));
            assert_eq!(
                engine.layout_bounds(layer, 1.).size.height,
                Pixels(layer_height)
            );
        }
    }

    #[test]
    fn vertical_scroll_counts_only_overflow_reaching_the_container() {
        use crate::Overflow;

        let style = |height, overflow| Style {
            size: size(Pixels(200.).into(), Pixels(height).into()),
            flex_shrink: 0.,
            overflow: Point {
                x: overflow,
                y: overflow,
            },
            ..Style::default()
        };
        let scale = 1.5;
        let rem = Pixels(16.);
        for (overflow, parent_max) in [(Overflow::Visible, 80.), (Overflow::Hidden, 0.)] {
            let mut engine = TaffyLayoutEngine::new();
            let rows = engine.request_layout(style(200., Overflow::Visible), rem, scale, &[]);
            let inner = engine.request_layout(style(60., overflow), rem, scale, &[rows]);
            let outer = engine.request_layout(style(120., Overflow::Scroll), rem, scale, &[inner]);
            engine
                .taffy
                .compute_layout(
                    outer.into(),
                    TaffySize {
                        width: TaffyAvailableSpace::MaxContent,
                        height: TaffyAvailableSpace::MaxContent,
                    },
                )
                .expect("mise en page du défilement imbriqué");
            assert_eq!(engine.vertical_scroll_max(inner, scale), Pixels(140.));
            assert_eq!(engine.vertical_scroll_max(outer, scale), Pixels(parent_max));
        }
    }

    #[test]
    fn vertical_scroll_does_not_count_edges_in_the_same_pixel() {
        use taffy::style::Dimension;

        let style = |height| taffy::style::Style {
            size: TaffySize {
                width: Dimension::length(200.),
                height: Dimension::length(height),
            },
            ..Default::default()
        };
        let mut engine = TaffyLayoutEngine::new();
        let rows = engine.taffy.new_leaf(style(301.)).expect("lignes");
        let outer = engine
            .taffy
            .new_with_children(style(300.5), &[rows])
            .expect("conteneur");
        engine
            .taffy
            .compute_layout(
                outer,
                TaffySize {
                    width: TaffyAvailableSpace::MaxContent,
                    height: TaffyAvailableSpace::MaxContent,
                },
            )
            .expect("mise en page fractionnaire");
        assert_eq!(engine.vertical_scroll_max(outer.into(), 1.), Pixels(0.));
    }

    #[test]
    fn border_widths_to_taffy_use_stroke_snapping() {
        let border_widths = Edges {
            top: Pixels(0.0).into(),
            right: Pixels(0.4).into(),
            bottom: Pixels(0.5).into(),
            left: Pixels(1.6).into(),
        };
        let taffy_border = border_widths_to_taffy(&border_widths, Pixels(16.0), 1.0);

        assert_eq!(
            taffy_border.top,
            taffy::style::LengthPercentage::length(0.0)
        );
        assert_eq!(
            taffy_border.right,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.bottom,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.left,
            taffy::style::LengthPercentage::length(2.0)
        );
    }

    /// BUBBLE: en-tête de la bulle d'un PNJ : un absolu dans un parent absolu de 0 x 0, autour
    /// d'un texte plus large que son plus long mot. En `max-content`, il a la largeur du texte
    /// sans coupure ; en `auto`, CSS comme taffy le réduisent à la place libre, nulle, donc à son
    /// `min-width` (Chrome : 154,3 contre 136 pour le nom du PNJ).
    #[test]
    fn max_content_absolute_keeps_its_line_in_an_empty_containing_block() {
        use taffy::style_helpers::TaffyMaxContent as _;

        // Texte de 120 sans coupure, 50 pour son plus long mot, 20 par ligne.
        let text_size = |known: TaffySize<Option<f32>>,
                         available: TaffySize<TaffyAvailableSpace>| {
            let width = known.width.unwrap_or(match available.width {
                TaffyAvailableSpace::MinContent => 50.,
                TaffyAvailableSpace::MaxContent => 120.,
                TaffyAvailableSpace::Definite(width) => width.clamp(50., 120.),
            });
            let height = if width < 120. { 40. } else { 20. };
            TaffySize { width, height }
        };
        let header_width = |width: Length| -> f32 {
            let mut tree: TaffyTree<()> = TaffyTree::new();
            let text = tree
                .new_leaf_with_context(taffy::style::Style::default(), ())
                .expect("texte");
            let header = Style {
                position: crate::Position::Absolute,
                size: Size {
                    width,
                    height: Length::Auto,
                },
                min_size: Size {
                    width: crate::px(100.).into(),
                    height: Length::Auto,
                },
                max_size: Size {
                    width: crate::px(400.).into(),
                    height: Length::Auto,
                },
                padding: Edges {
                    top: crate::px(0.).into(),
                    right: crate::px(20.).into(),
                    bottom: crate::px(0.).into(),
                    left: crate::px(20.).into(),
                },
                ..Style::default()
            };
            let header = tree
                .new_with_children(header.to_taffy(Pixels(16.), 1.), &[text])
                .expect("en-tête");
            let anchor = Style {
                position: crate::Position::Absolute,
                ..Style::default()
            };
            let anchor = tree
                .new_with_children(anchor.to_taffy(Pixels(16.), 1.), &[header])
                .expect("ancre");
            let root = Style {
                size: Size {
                    width: crate::px(560.).into(),
                    height: crate::px(138.).into(),
                },
                ..Style::default()
            };
            let root = tree
                .new_with_children(root.to_taffy(Pixels(16.), 1.), &[anchor])
                .expect("racine");
            tree.compute_layout_with_measure(root, TaffySize::MAX_CONTENT, |input, _, _, style| {
                taffy::compute_leaf_layout(input, style, |_, _| 0.0, text_size)
            })
            .expect("mise en page");
            assert_eq!(tree.layout(anchor).expect("ancre").size.width, 0.);
            tree.layout(header).expect("en-tête").size.width
        };
        assert_eq!(header_width(Length::MaxContent), 160.);
        assert_eq!(header_width(Length::Auto), 100.);
    }
}

#[cfg(test)]
mod blink_snapping_tests {
    use super::snap_like_blink;

    #[test]
    fn half_pixels_snap_like_blink() {
        // « Français » de l'écran de connexion : bord droit à 159,5, que Chromium peint à 160.
        assert_eq!(snap_like_blink(109., 50.5), (109., 160.));
        // Les demis montent, position négative comprise ; une valeur est d'abord tronquée au
        // 1/64 de pixel.
        assert_eq!(snap_like_blink(-1.5, 1.), (-1., 0.));
        assert_eq!(snap_like_blink(0.5, 0.), (1., 1.));
        assert_eq!(snap_like_blink(10.49, 0.), (10., 10.));
        assert_eq!(snap_like_blink(10.5 - 1. / 128., 0.), (10., 10.));
        // Une taille de plus de 4/64 de pixel garde un pixel.
        assert_eq!(snap_like_blink(3.2, 0.1), (3., 4.));
        assert_eq!(snap_like_blink(3.2, 0.05), (3., 3.));
        // Le bruit du flottant sous un demi-pixel ne le fait pas changer de côté, près de zéro
        // comme loin de l'origine (un ulp sous 300,5) ; une vraie fraction reste tronquée.
        assert_eq!(snap_like_blink(0., 50.499_996), (0., 51.));
        assert_eq!(snap_like_blink(300.499_97, 0.), (301., 301.));
        assert_eq!(snap_like_blink(1000.5 - 1. / 128., 0.), (1000., 1000.));
    }

    #[test]
    fn neighbours_share_their_edge() {
        // Six enfants `flex: 1` dans 101 px : chaque bord lointain retombe sur l'origine
        // calée de l'enfant suivant, sans fente. Contrat de la fonction seule : le bord
        // lointain se cale depuis la somme absolue, pas depuis l'origine calée plus la taille.
        let width = 101. / 6.;
        for index in 0..5 {
            let origin = width * index as f32;
            let (_, far) = snap_like_blink(origin, width);
            let (next, _) = snap_like_blink(origin + width, width);
            assert_eq!(far, next, "enfant {index}");
        }
    }
}
