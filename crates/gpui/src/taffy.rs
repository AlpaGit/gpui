use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, PathHash, Pixels,
    Point, Size, Style, Window, size,
    util::{ceil_to_device_pixel, round_stroke_to_device_pixel, round_to_device_pixel},
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use slotmap::{DefaultKey, KeyData, SecondaryMap};
use smallvec::SmallVec;
use std::{any::Any, cell::Cell, fmt::Debug, ops::Range};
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

type NodeContext = StackSafe<Box<dyn Measure>>;

/// Lets a node hold any [`KeyedMeasure`] in a single allocation.
trait Measure: Any {
    /// `final_layout` is false when Taffy is only probing the node's size.
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels>;
}

/// Replaces `previous` in place when it already holds a `KeyedMeasure<K, F>`, returning
/// whether `reuse` said its cached sizes still apply. Returns `Err((key, measure))` when
/// the node held a measure of a different type and needs a fresh allocation.
///
/// Unlike the rest of a layout request, this reads the node's context, which with the
/// `stacker` feature may only be done from a stack-safe function.
#[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
fn replace_measure_in_place<K, F>(
    previous: &mut NodeContext,
    mut key: K,
    reuse: fn(&mut K, &mut K) -> bool,
    measure: F,
) -> Result<bool, (K, F)>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    let previous: &mut Box<dyn Measure> = previous;
    let Some(previous) = (&mut **previous as &mut dyn Any).downcast_mut::<KeyedMeasure<K, F>>()
    else {
        return Err((key, measure));
    };
    let reused = reuse(&mut key, &mut previous.key);
    previous.key = key;
    previous.measure = measure;
    Ok(reused)
}

fn box_measure<K, F>(key: K, measure: F) -> NodeContext
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    let measure: Box<dyn Measure> = Box::new(KeyedMeasure { key, measure });
    #[cfg(feature = "stacker")]
    let measure = StackSafe::new(measure);
    measure
}

/// A measure function and the key describing what its measured size depends on.
struct KeyedMeasure<K, F> {
    key: K,
    measure: F,
}

impl<K, F> Measure for KeyedMeasure<K, F>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels> {
        (self.measure)(
            &self.key,
            known_dimensions,
            available_space,
            final_layout,
            window,
            cx,
        )
    }
}

pub struct TaffyLayoutEngine {
    taffy: TaffyTree,
    /// Kept outside of Taffy, whose context map hashes every access and marks a node dirty
    /// whenever its context is replaced.
    contexts: SecondaryMap<DefaultKey, NodeContext>,
    /// Keeps layout nodes alive from one frame to the next, so Taffy's layout cache can
    /// skip subtrees whose styles and children didn't change.
    cache: LayoutCache,
    absolute_layout_bounds: FxHashMap<LayoutId, Bounds<Pixels>>,
    /// Unrounded absolute border-box top-left per-node coordinate in device pixels.
    /// Unrounded absolute border-box top-left per-node coordinate in device pixels (BUBBLE:
    /// whole at an isolated origin).
    absolute_outer_origins: FxHashMap<LayoutId, Point<f32>>,
    // BUBBLE: composited layer roots explicitly marked during layout requests.
    isolated_layout_origins: FxHashSet<LayoutId>,
    computed_layouts: FxHashSet<LayoutId>,
    layout_bounds_scratch_space: Vec<LayoutId>,
    /// BUBBLE: device pixels per design pixel of the styles requested now
    /// (`Window::with_layout_design_unit`); `None`: lengths at 1/64 of a device pixel.
    design_unit: Option<f32>,
}

/// Layout nodes requested by elements under one element ID path, in request order.
///
/// Elements without IDs are distinguished only by their order within the nearest ancestor
/// with one. Which node a request reuses only affects how much of Taffy's cache survives:
/// a reused node's style, children and measure function are always brought up to date.
#[derive(Default)]
struct LayoutScope {
    /// How many of `nodes` were requested this frame.
    requested: usize,
    nodes: SmallVec<[NodeId; 4]>,
}

struct CachedNode {
    /// What the node's Taffy style was converted from, compared before converting again.
    style: LayoutStyle,
    /// BUBBLE: whether the measured size is rounded up to the device pixel before layout
    /// (upstream's choice), or kept fractional as in CSS (`request_keyed_measure_unsnapped`).
    snap_measured: bool,
    /// The last frame the node was requested in.
    frame: u64,
    /// Whether `stretch_auto_size_to_fill` changed the Taffy style since it was converted.
    stretched: bool,
}

#[derive(Default)]
struct LayoutCache {
    scopes: FxHashMap<PathHash, LayoutScope>,
    nodes: SecondaryMap<DefaultKey, CachedNode>,
    /// Nodes no element requested last frame, detached from the tree. A request that
    /// misses reuses one before allocating, and those still unused at the end of this
    /// frame are removed.
    free_nodes: Vec<NodeId>,
    frame: u64,
    /// Scale factor Taffy's cached device-pixel styles and measurements were computed at.
    scale_factor: Option<f32>,
    /// BUBBLE: every node request of this frame, as its scope and ordinal, in request order.
    /// A cached view whose prepaint is reused (`Window::reuse_prepaint`) requests nothing, so
    /// the range of `previous_requests` its last layout made is replayed instead: its nodes
    /// stay requested and keep their measures and Taffy's cached layouts, instead of being
    /// evicted and laid out from scratch the next time the view is drawn again.
    requests: Vec<(PathHash, usize)>,
    /// The requests of the last frame, read by `reuse_requests`.
    previous_requests: Vec<(PathHash, usize)>,
}

fn node_key(id: NodeId) -> DefaultKey {
    KeyData::from_ffi(id.into()).into()
}

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";

impl TaffyLayoutEngine {
    pub fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            contexts: SecondaryMap::new(),
            cache: LayoutCache::default(),
            absolute_layout_bounds: FxHashMap::default(),
            absolute_outer_origins: FxHashMap::default(),
            isolated_layout_origins: FxHashSet::default(),
            computed_layouts: FxHashSet::default(),
            layout_bounds_scratch_space: Vec::new(),
            design_unit: None,
        }
    }

    /// BUBBLE: design unit of the styles requested until the next call, returning the previous
    /// one (`Window::with_layout_design_unit`).
    pub fn replace_design_unit(&mut self, unit: Option<f32>) -> Option<f32> {
        std::mem::replace(&mut self.design_unit, unit)
    }

    /// Drops every layout node kept from earlier frames, so the next frame builds its
    /// tree from scratch.
    pub(crate) fn clear_layout_cache(&mut self) {
        self.taffy.clear();
        self.contexts.clear();
        self.cache = LayoutCache::default();
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        // BUBBLE: identifiers are reused next frame.
        self.isolated_layout_origins.clear();
        self.computed_layouts.clear();
    }

    /// Clears the layout cache when the window's scale factor changes. Taffy stores styles
    /// and measured leaf sizes in device pixels, so none of the cached layouts apply at a
    /// different scale factor.
    pub(crate) fn clear_if_scale_factor_changed(&mut self, scale_factor: f32) {
        if self
            .cache
            .scale_factor
            .is_some_and(|previous| previous != scale_factor)
        {
            self.clear_layout_cache();
        }
        self.cache.scale_factor = Some(scale_factor);
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.taffy.total_node_count()
    }

    /// Ends the frame: nodes that weren't requested during it are evicted.
    pub fn clear(&mut self) {
        self.cache
            .evict_unrequested(&mut self.taffy, &mut self.contexts);
        // Both buffers keep their capacity: no allocation on steady-state frames.
        let cache = &mut self.cache;
        std::mem::swap(&mut cache.previous_requests, &mut cache.requests);
        cache.requests.clear();
        self.absolute_layout_bounds.clear();
        self.absolute_outer_origins.clear();
        // BUBBLE: identifiers are reused next frame.
        self.isolated_layout_origins.clear();
        self.computed_layouts.clear();
    }

    pub fn request_layout(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        children: &[LayoutId],
    ) -> LayoutId {
        let id = self.acquire_node(scope, style, rem_size, scale_factor, children);
        if self.contexts.remove(node_key(id)).is_some() {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    /// See [`Window::request_keyed_measure`].
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure_with(
            scope,
            style,
            rem_size,
            scale_factor,
            key,
            reuse,
            measure,
            true,
        )
    }

    /// BUBBLE: like `request_keyed_measure`, without rounding the measured size before layout:
    /// the leaf's edges snap to pixels afterwards, as in CSS (a 22.4 px line keeps its 22.4 px,
    /// `bubble-ui` scenes). The lengths written in the style are still rounded before layout,
    /// as everywhere in GPUI.
    pub(crate) fn request_keyed_measure_unsnapped<K, F>(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure_with(
            scope,
            style,
            rem_size,
            scale_factor,
            key,
            reuse,
            measure,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn request_keyed_measure_with<K, F>(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
        snap_measured: bool,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        let id = self.acquire_node(scope, style, rem_size, scale_factor, &[]);
        let key_id = node_key(id);
        // BUBBLE: a node that changes rounding is measured again.
        let node = &mut self.cache.nodes[key_id];
        let rounding_changed = node.snap_measured != snap_measured;
        node.snap_measured = snap_measured;
        // A measure that measures the same as the node's previous one keeps the sizes
        // Taffy cached from it; any other must invalidate them. Updating a same-type
        // context in place avoids allocating and freeing a Box on steady-state frames.
        let reused = if let Some(previous) = self.contexts.get_mut(key_id) {
            match replace_measure_in_place(previous, key, reuse, measure) {
                Ok(reused) => reused,
                Err((key, measure)) => {
                    *previous = box_measure(key, measure);
                    false
                }
            }
        } else {
            self.contexts.insert(key_id, box_measure(key, measure));
            false
        };
        if !reused || rounding_changed {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    fn acquire_node(
        &mut self,
        scope: PathHash,
        style: &Style,
        rem_size: Pixels,
        scale_factor: f32,
        children: &[LayoutId],
    ) -> NodeId {
        // This is safe because LayoutId is repr(transparent) to taffy::tree::NodeId.
        let children = LayoutId::to_taffy_slice(children);
        let design_unit = self.design_unit;
        let taffy = &mut self.taffy;
        let cache = &mut self.cache;

        let frame = cache.frame;
        let scope_key = scope;
        let scope = cache.scopes.entry(scope).or_default();
        let ordinal = scope.requested;
        scope.requested += 1;
        cache.requests.push((scope_key, ordinal));
        let id = if let Some(&id) = scope.nodes.get(ordinal) {
            let node = &mut cache.nodes[node_key(id)];
            debug_assert_ne!(
                node.frame, frame,
                "layout node requested twice in one frame"
            );
            if node.stretched
                || !node
                    .style
                    .matches(style, rem_size, scale_factor, design_unit)
            {
                node.style = LayoutStyle::new(style, rem_size, scale_factor, design_unit);
                node.stretched = false;
                let taffy_style = node.style.to_taffy();
                if taffy.style(id).expect(EXPECT_MESSAGE) != &taffy_style {
                    taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                }
            }
            if !taffy.child_ids(id).eq(children.iter().copied()) {
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            id
        } else {
            let style = LayoutStyle::new(style, rem_size, scale_factor, design_unit);
            let taffy_style = style.to_taffy();
            let id = if let Some(id) = cache.free_nodes.pop() {
                taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                let node = &mut cache.nodes[node_key(id)];
                node.style = style;
                node.stretched = false;
                id
            } else {
                let id = taffy.new_leaf(taffy_style).expect(EXPECT_MESSAGE);
                let node = CachedNode {
                    style,
                    snap_measured: true,
                    frame,
                    stretched: false,
                };
                cache.nodes.insert(node_key(id), node);
                id
            };
            if !children.is_empty() {
                // Unlike `new_with_children`, this detaches children from their previous parents.
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            scope.nodes.push(id);
            id
        };

        cache.nodes[node_key(id)].frame = frame;
        id
    }

    /// BUBBLE: how many node requests this frame has made so far (`Window::prepaint_index`).
    pub(crate) fn request_index(&self) -> usize {
        self.cache.requests.len()
    }

    /// BUBBLE: requests again, for this frame, the nodes the last frame requested in `range`
    /// (`Window::reuse_prepaint`): a cached view drawn from its previous frame keeps its layout
    /// nodes, their measures and Taffy's cached layouts. A range from before
    /// `clear_layout_cache` names nothing anymore and is ignored.
    pub(crate) fn reuse_requests(&mut self, range: Range<usize>) {
        let cache = &mut self.cache;
        let Some(requests) = cache.previous_requests.get(range) else {
            return;
        };
        for &(scope_key, ordinal) in requests {
            let Some(scope) = cache.scopes.get_mut(&scope_key) else {
                continue;
            };
            let Some(&id) = scope.nodes.get(ordinal) else {
                continue;
            };
            scope.requested = scope.requested.max(ordinal + 1);
            if let Some(node) = cache.nodes.get_mut(node_key(id)) {
                node.frame = cache.frame;
            }
            cache.requests.push((scope_key, ordinal));
        }
    }

    /// BUBBLE: forgets the requests made after `index` (`Window::transact` rolled them back).
    pub(crate) fn truncate_requests(&mut self, index: usize) {
        self.cache.requests.truncate(index);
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
        // The next request for this node must restore its style, unless it is stretched
        // again; it may not be a root by then.
        if let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) {
            node.stretched = true;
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

        // A node computed as a root may still be attached to a parent from an earlier
        // frame that no element requested in this one. Its layout must not be relative to
        // that parent.
        let cache = &self.cache;
        if let Some(parent) = self.taffy.parent(id.0)
            && cache
                .nodes
                .get(node_key(parent))
                .is_none_or(|node| node.frame != cache.frame)
        {
            self.taffy.remove_child(parent, id.0).expect(EXPECT_MESSAGE);
        }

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

        let contexts = &mut self.contexts;
        let nodes = &self.cache.nodes;
        self.taffy
            .compute_layout_with_measure(
                id.into(),
                available_space.into(),
                |input, id, _, style| {
                    let node_context = contexts.get_mut(node_key(id));
                    let snap_measured = nodes
                        .get(node_key(id))
                        .is_none_or(|node| node.snap_measured);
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

                            let final_layout = input.run_mode == taffy::RunMode::PerformLayout;
                            let measured_size = node_context.measure(
                                known_dimensions,
                                available_space,
                                final_layout,
                                window,
                                cx,
                            );
                            // BUBBLE: upstream's rounding, or the size kept fractional.
                            if snap_measured {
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
    // BUBBLE: layout edges now snap like Blink, halves up (`snap_like_blink`); the rule toward
    // zero below only applies to rounding lengths before layout.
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
        // BUBBLE: a layer Blink composites snaps its origin, and its descendants start from that
        // pixel before each of their edges snaps as usual.
        if self.isolated_layout_origins.contains(&id) {
            absolute_outer_origin = absolute_outer_origin.map(|axis| snap_like_blink(axis, 0.).0);
        }
        self.absolute_outer_origins
            .insert(id, absolute_outer_origin);

        // BUBBLE: edges snap like Blink (`snap_like_blink`) instead of upstream's halves toward
        // zero: `bubble-ui` scenes reproduce Chromium to the pixel.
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
        let (_, content_end) = snap_like_blink(top, layout.scrollable_overflow_rect.bottom());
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

impl LayoutCache {
    fn evict_unrequested(
        &mut self,
        taffy: &mut TaffyTree,
        contexts: &mut SecondaryMap<DefaultKey, NodeContext>,
    ) {
        for id in self.free_nodes.drain(..) {
            self.nodes.remove(node_key(id));
            taffy.remove(id).expect(EXPECT_MESSAGE);
        }

        let free_nodes = &mut self.free_nodes;
        self.scopes.retain(|_, scope| {
            let requested = std::mem::take(&mut scope.requested);
            free_nodes.extend(scope.nodes.drain(requested..));
            requested > 0
        });

        // Every node an element requested this frame had its children set to nodes also
        // requested this frame, so an unrequested node's parent is unrequested too (or it
        // has none). Clearing their children therefore detaches all of them without
        // touching the live tree. Measure functions can hold on to anything, so they're
        // dropped now rather than when the node is reused or removed.
        for &id in &self.free_nodes {
            contexts.remove(node_key(id));
            if taffy.child_count(id) > 0 {
                taffy.set_children(id, &[]).expect(EXPECT_MESSAGE);
            }
        }
        debug_assert!(self.free_nodes.iter().all(|&id| taffy.parent(id).is_none()));
        self.frame += 1;
    }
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
    // BUBBLE: in a design unit (`in_design_unit`), a stroke keeps its reduced width (1 design
    // px, 0.99 device px), like a box reduced by a CSS `transform`.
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

// Conversion reads the copied fields, not `Style`, so a field can't affect layout
// without also being compared to decide whether to convert again.
macro_rules! layout_style {
    ($($field:ident: $field_type:ty),* $(,)?) => {
        /// The fields of a [`Style`] that affect layout, and what their lengths are
        /// resolved against.
        #[derive(Clone, Debug)]
        struct LayoutStyle {
            rem_size: Pixels,
            scale_factor: f32,
            /// BUBBLE: the design unit the lengths are converted in (`in_design_unit`).
            design_unit: Option<f32>,
            $($field: $field_type,)*
        }

        impl LayoutStyle {
            fn new(
                style: &Style,
                rem_size: Pixels,
                scale_factor: f32,
                design_unit: Option<f32>,
            ) -> Self {
                Self {
                    rem_size,
                    scale_factor,
                    design_unit,
                    $($field: Clone::clone(&style.$field),)*
                }
            }

            fn matches(
                &self,
                style: &Style,
                rem_size: Pixels,
                scale_factor: f32,
                design_unit: Option<f32>,
            ) -> bool {
                self.rem_size == rem_size
                    && self.scale_factor == scale_factor
                    && self.design_unit == design_unit
                    $(&& self.$field == style.$field)*
            }
        }
    };
}

layout_style! {
    display: crate::Display,
    overflow: Point<crate::Overflow>,
    scrollbar_width: AbsoluteLength,
    position: crate::Position,
    inset: Edges<Length>,
    size: Size<Length>,
    min_size: Size<Length>,
    max_size: Size<Length>,
    aspect_ratio: Option<f32>,
    margin: Edges<Length>,
    padding: Edges<DefiniteLength>,
    border_widths: Edges<AbsoluteLength>,
    align_items: Option<crate::AlignItems>,
    align_self: Option<crate::AlignSelf>,
    align_content: Option<crate::AlignContent>,
    justify_content: Option<crate::JustifyContent>,
    gap: Size<DefiniteLength>,
    flex_direction: crate::FlexDirection,
    flex_wrap: crate::FlexWrap,
    flex_basis: Length,
    flex_grow: f32,
    flex_shrink: f32,
    grid_rows: Option<GridTemplate>,
    grid_cols: Option<GridTemplate>,
    grid_location: Option<crate::GridLocation>,
}

impl LayoutStyle {
    /// BUBBLE: lengths converted in the style's design unit.
    fn to_taffy(&self) -> taffy::style::Style {
        in_design_unit(self.design_unit, || self.to_taffy_in_unit())
    }

    fn to_taffy_in_unit(&self) -> taffy::style::Style {
        use taffy::style_helpers::{fr, length, minmax, repeat};

        let rem_size = self.rem_size;
        let scale_factor = self.scale_factor;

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
        // BUBBLE: a length kept at 1/64 of a device pixel, truncated like a Blink `LayoutUnit`,
        // instead of upstream's whole pixel. At a fractional scene scale (the TS client's CSS
        // `zoom`, 1280x720: 2/3), margins, gaps and sizes rounded one by one added up. Box edges
        // still snap at paint time (`snap_like_blink`), strokes keep their rounding
        // (`round_stroke_to_device_pixel`).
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
            // BUBBLE: an inset or a margin has no size keyword; it is `auto`, taffy's rule for a
            // keyword that doesn't resolve in its context.
            Length::MaxContent => taffy::prelude::LengthPercentageAuto::auto(),
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for Length {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::prelude::Dimension {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::Dimension::auto(),
            // BUBBLE: measured by taffy without a space limit (`resolve_sizing_keyword`).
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
            let child = engine.request_layout(
                PathHash::EMPTY,
                &absolute(1.75, 0., 5.),
                Pixels(16.),
                1.,
                &[],
            );
            let layer = engine.request_layout(
                PathHash::EMPTY,
                &absolute(10.5, 10.5, 20.6875),
                Pixels(16.),
                1.,
                &[child],
            );
            let root = engine.request_layout(
                PathHash::EMPTY,
                &Style::default(),
                Pixels(16.),
                1.,
                &[layer],
            );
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
            let rows = engine.request_layout(
                PathHash::EMPTY,
                &style(200., Overflow::Visible),
                rem,
                scale,
                &[],
            );
            let inner =
                engine.request_layout(PathHash::EMPTY, &style(60., overflow), rem, scale, &[rows]);
            let outer = engine.request_layout(
                PathHash::EMPTY,
                &style(120., Overflow::Scroll),
                rem,
                scale,
                &[inner],
            );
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

    use crate::{
        AnyElement, AnyWindowHandle, AppContext as _, Context, Element, ElementId, GlobalElementId,
        InspectorElementId, InteractiveElement as _, IntoElement, ParentElement as _, Render,
        Styled as _, TestAppContext, div, px,
        randomized_element_tree::{RandomizedElementTree, RandomizedElementTreeConfig},
        rems,
    };
    use std::{cell::Cell, rc::Rc};

    type Frame = Box<dyn Fn(&mut Window) -> AnyElement>;

    struct FrameView {
        frame: Rc<Cell<usize>>,
        frames: Rc<Vec<Frame>>,
    }

    impl Render for FrameView {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            (self.frames[self.frame.get()])(window)
        }
    }

    /// Draws each frame in a window that keeps its layout nodes and in one that rebuilds
    /// them, checking that every element with a debug selector has the same bounds in
    /// both.
    fn assert_frames_match_uncached(cx: &mut TestAppContext, frames: Vec<Frame>) {
        assert_frames_match_uncached_with(cx, frames, |_| {}, |_| ());
    }

    /// Like [`assert_frames_match_uncached`], running `before_cached` before and
    /// `after_cached` after each cached frame draw and returning the observations.
    fn assert_frames_match_uncached_with<T>(
        cx: &mut TestAppContext,
        frames: Vec<Frame>,
        mut before_cached: impl FnMut(&Window),
        mut after_cached: impl FnMut(&Window) -> T,
    ) -> Vec<T> {
        let frames = Rc::new(frames);
        let frame = Rc::new(Cell::new(0));
        let windows = [false, true].map(|rebuild| {
            let frames = frames.clone();
            let frame = frame.clone();
            let window = cx.open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame,
                frames,
            });
            (AnyWindowHandle::from(window), rebuild)
        });
        let mut observations = Vec::new();
        for index in 0..frames.len() {
            frame.set(index);
            let [cached, uncached] = windows.map(|(window, rebuild)| {
                cx.update_window(window, |_, window, cx| {
                    if rebuild {
                        window.clear_layout_cache();
                    } else {
                        before_cached(window);
                    }
                    window.refresh();
                    window.draw(cx).clear(cx);
                    let observation = (!rebuild).then(|| after_cached(window));
                    let mut bounds = window
                        .rendered_frame
                        .debug_bounds
                        .iter()
                        .map(|(selector, bounds)| (selector.clone(), *bounds))
                        .collect::<Vec<_>>();
                    bounds.sort_by(|a, b| a.0.cmp(&b.0));
                    (bounds, observation)
                })
                .expect("window should remain open")
            });
            assert!(
                !uncached.0.is_empty(),
                "frame {index} has no debug selectors"
            );
            assert_eq!(cached.0, uncached.0, "frame {index}");
            observations.push(cached.1.expect("cached window observation"));
        }
        observations
    }

    fn frame(render: impl Fn(&mut Window) -> AnyElement + 'static) -> Frame {
        Box::new(render)
    }

    /// A leaf whose size comes from its measure function, which captures it and is keyed
    /// by it.
    struct MeasuredLeaf {
        size: Size<Pixels>,
        measurements: Option<Rc<Cell<usize>>>,
    }

    impl MeasuredLeaf {
        fn new(size: Size<Pixels>) -> Self {
            Self {
                size,
                measurements: None,
            }
        }

        fn with_counter(size: Size<Pixels>, measurements: Rc<Cell<usize>>) -> Self {
            Self {
                size,
                measurements: Some(measurements),
            }
        }
    }

    impl Element for MeasuredLeaf {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            _: &mut App,
        ) -> (LayoutId, ()) {
            let measured = self.size;
            let measurements = self.measurements.clone();
            let layout_id = window.request_keyed_measured_layout(
                Style::default(),
                measured,
                move |_, _, _, _| {
                    if let Some(measurements) = &measurements {
                        measurements.set(measurements.get() + 1);
                    }
                    measured
                },
            );
            (layout_id, ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }
    }

    struct CountedLeaves(Rc<Cell<usize>>);

    impl Render for CountedLeaves {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .flex()
                .child(MeasuredLeaf::with_counter(
                    size(px(10.), px(10.)),
                    self.0.clone(),
                ))
                .child(MeasuredLeaf::with_counter(
                    size(px(20.), px(10.)),
                    self.0.clone(),
                ))
        }
    }

    struct CachedLeaves(crate::Entity<CountedLeaves>);

    impl Render for CachedLeaves {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                self.0
                    .clone()
                    .cached(crate::StyleRefinement::default().size_full()),
            )
        }
    }

    #[crate::test]
    fn a_cached_view_drawn_again_keeps_its_measured_layouts(cx: &mut TestAppContext) {
        let measurements = Rc::new(Cell::new(0));
        let leaves = cx.new(|_| CountedLeaves(measurements.clone()));
        let holder = leaves.clone();
        let window = AnyWindowHandle::from(
            cx.open_window(size(px(800.), px(600.)), move |_, _| CachedLeaves(holder)),
        );
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
                .expect("window should remain open");
        };
        draw(cx);
        draw(cx);
        assert!(measurements.get() > 0);
        measurements.set(0);
        for _ in 0..3 {
            leaves.update(cx, |_, cx| cx.notify());
            draw(cx);
        }
        assert_eq!(measurements.get(), 0, "leaves measured again");
    }

    /// A leaf measured by `request_keyed_measured_layout_unsnapped` at a fractional height,
    /// recording how often it is measured and where it is laid out.
    struct UnsnappedLeaf {
        measurements: Rc<Cell<usize>>,
        laid_out: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Element for UnsnappedLeaf {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            _: &mut App,
        ) -> (LayoutId, ()) {
            let measurements = self.measurements.clone();
            let layout_id = window.request_keyed_measured_layout_unsnapped(
                Style::default(),
                1_u8,
                move |_, _, _, _| {
                    measurements.set(measurements.get() + 1);
                    size(px(30.), px(10.2))
                },
            );
            (layout_id, ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
            self.laid_out.set(bounds);
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }
    }

    #[crate::test]
    fn a_keyed_unsnapped_leaf_keeps_its_measure_and_its_fraction(cx: &mut TestAppContext) {
        let measurements = Rc::new(Cell::new(0));
        let laid_out = Rc::new(Cell::new(Bounds::default()));
        let (counter, bounds) = (measurements.clone(), laid_out.clone());
        let frame = frame(move |_| {
            div()
                .flex()
                .flex_col()
                .items_start()
                .child(UnsnappedLeaf {
                    measurements: counter.clone(),
                    laid_out: bounds.clone(),
                })
                .into_any_element()
        });
        let frames = Rc::new(vec![frame]);
        let window = AnyWindowHandle::from(cx.open_window(size(px(800.), px(600.)), {
            move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames,
            }
        }));
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(window, |_, window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            })
            .expect("window should remain open");
        };
        // At the test window's scale factor of 2, a measure rounded up before layout would
        // make the leaf 10.5 px tall (21 device pixels); unsnapped, its edges snap afterwards
        // to the nearest device pixel: 10 px.
        let unsnapped = |bounds: Bounds<Pixels>| (bounds.size.height.0 - 10.).abs() < 1e-3;
        draw(cx);
        assert!(measurements.get() > 0);
        assert!(unsnapped(laid_out.get()), "{:?}", laid_out.get());
        measurements.set(0);
        for _ in 0..3 {
            draw(cx);
        }
        assert_eq!(measurements.get(), 0, "leaf measured again");
        assert!(unsnapped(laid_out.get()), "{:?}", laid_out.get());
    }

    #[crate::test]
    fn stretched_root_style_is_restored_when_its_node_is_reused(cx: &mut TestAppContext) {
        // Elements without IDs are matched by request order, and children request first,
        // so the second frame's child reuses the first frame's root node.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| div().debug_selector(|| "root".into()).into_any_element()),
                frame(|_| {
                    div()
                        .size(px(100.))
                        .child(div().debug_selector(|| "child".into()))
                        .into_any_element()
                }),
            ],
        );
    }

    #[crate::test]
    fn root_is_detached_from_a_parent_no_longer_requested(cx: &mut TestAppContext) {
        // The second frame's root reuses the first frame's innermost node, whose parent
        // sat inside padding.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| {
                    div()
                        .p(px(10.))
                        .child(
                            div()
                                .p(px(7.))
                                .child(div().size(px(5.)).debug_selector(|| "leaf".into())),
                        )
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .size(px(50.))
                        .debug_selector(|| "root".into())
                        .into_any_element()
                }),
            ],
        );
    }

    #[crate::test]
    fn hidden_element_is_laid_out_again_when_shown(cx: &mut TestAppContext) {
        let with_child_shown = |shown: bool| {
            frame(move |_| {
                let mut child = div().size(px(20.)).debug_selector(|| "child".into());
                if !shown {
                    child.style().display = Some(crate::Display::None);
                }
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(child))
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                with_child_shown(false),
                with_child_shown(false),
                with_child_shown(true),
                with_child_shown(false),
                with_child_shown(true),
            ],
        );
    }

    #[crate::test]
    fn measured_leaf_is_measured_again_only_when_its_key_changes(cx: &mut TestAppContext) {
        let counter = Rc::new(Cell::new(0));
        let measured = |width: f32, height: f32| {
            let counter = counter.clone();
            frame(move |_| {
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(
                        MeasuredLeaf::with_counter(size(px(width), px(height)), counter.clone()),
                    ))
                    .into_any_element()
            })
        };
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![
                measured(10., 10.),
                measured(10., 10.),
                measured(30., 20.),
                measured(30., 20.),
                measured(5., 40.),
            ],
            |_| counter.set(0),
            |_| counter.get(),
        );
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, false, true, false, true],
            "measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn rem_size_changes_resolve_lengths_again(cx: &mut TestAppContext) {
        let with_rem_size = |rem_size: f32| {
            frame(move |window| {
                window.set_rem_size(px(rem_size));
                div()
                    .flex()
                    .child(
                        div()
                            .w(rems(2.5))
                            .h(rems(1.25))
                            .debug_selector(|| "sized".into()),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![with_rem_size(16.), with_rem_size(13.), with_rem_size(13.)],
        );
    }

    #[crate::test]
    fn element_ids_reused_by_different_elements(cx: &mut TestAppContext) {
        // One ID names a measured leaf, then nothing, then a container whose children
        // have no IDs, then a measured leaf again.
        let leaf = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .id("reused")
                            .debug_selector(|| "reused".into())
                            .child(MeasuredLeaf::new(size(px(12.), px(9.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                leaf(),
                frame(|_| {
                    div()
                        .flex()
                        .child(div().size(px(3.)).debug_selector(|| "other".into()))
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .flex()
                        .child(
                            div()
                                .id("reused")
                                .flex_col()
                                .p(px(4.))
                                .debug_selector(|| "reused".into())
                                .child(div().size(px(20.)))
                                .child(div().size(px(8.)).debug_selector(|| "inner".into())),
                        )
                        .into_any_element()
                }),
                leaf(),
            ],
        );
    }

    #[crate::test]
    fn text_is_measured_again_only_when_it_changes(cx: &mut TestAppContext) {
        let text = |width: f32, text: &'static str, font_size: f32| {
            frame(move |_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(width))
                            .text_size(px(font_size))
                            .debug_selector(|| "wrapper".into())
                            .child(text),
                    )
                    .child(div().size(px(10.)).debug_selector(|| "sibling".into()))
                    .into_any_element()
            })
        };
        let short = "Some text";
        let same_length = "Same text";
        let long = "Some longer text that wraps in narrow parents";
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let frames = [
            (text(200., short, 14.), false),
            (text(200., short, 14.), false),
            (text(200., same_length, 14.), true),
            (text(200., long, 14.), true),
            (text(200., long, 14.), false),
            (text(60., long, 14.), true),
            (text(60., long, 18.), true),
            (text(60., long, 18.), false),
            (text(200., long, 14.), true),
        ];
        let expected = frames
            .iter()
            .map(|(_, measured)| *measured)
            .collect::<Vec<_>>();
        let measurements = assert_frames_match_uncached_with(
            cx,
            frames.into_iter().map(|(frame, _)| frame).collect(),
            |_| {},
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured, expected,
            "text measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn measured_leaf_updates_when_scale_factor_changes(cx: &mut TestAppContext) {
        let at_scale = |scale_factor: f32| {
            frame(move |window| {
                window.set_scale_factor(scale_factor);
                div()
                    .flex()
                    .child(
                        div()
                            .debug_selector(|| "wrapper".into())
                            .child(MeasuredLeaf::new(size(px(100.), px(40.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(cx, vec![at_scale(1.0), at_scale(2.0), at_scale(1.0)]);
    }

    #[crate::test]
    fn text_is_measured_again_when_fonts_are_added(cx: &mut TestAppContext) {
        let with_text = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(200.))
                            .debug_selector(|| "wrapper".into())
                            .child("Some text"),
                    )
                    .into_any_element()
            })
        };
        let mut frame_index = 0;
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![with_text(), with_text(), with_text()],
            |window| {
                if frame_index == 1 {
                    window
                        .text_system()
                        .add_fonts(Vec::new())
                        .expect("noop text system accepts empty font list");
                }
                frame_index += 1;
            },
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, true, false],
            "text measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn evicted_nodes_do_not_accumulate_when_ids_change_every_frame(cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(800.), px(600.)), |_, cx| {
            RandomizedElementTree::new_with_config(RandomizedElementTreeConfig::new(3, 64), cx)
        });
        let root = window.root(cx).expect("window should have a root");
        let mut node_counts = Vec::new();
        for _ in 0..20 {
            root.update(cx, |tree, cx| tree.churn_element_ids(cx));
            let node_count = cx
                .update_window(window.into(), |_, window, cx| {
                    window.draw(cx).clear(cx);
                    window.layout_node_count()
                })
                .expect("window should remain open");
            node_counts.push(node_count);
        }
        // Each frame's evicted nodes are kept for the next frame to reuse, and every node
        // a frame doesn't reuse is removed, so the tree stays the size of one frame.
        assert!(
            node_counts.windows(2).all(|pair| pair[0] == pair[1]),
            "{node_counts:?}"
        );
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
                .new_with_children(
                    LayoutStyle::new(&header, Pixels(16.), 1., None).to_taffy(),
                    &[text],
                )
                .expect("en-tête");
            let anchor = Style {
                position: crate::Position::Absolute,
                ..Style::default()
            };
            let anchor = tree
                .new_with_children(
                    LayoutStyle::new(&anchor, Pixels(16.), 1., None).to_taffy(),
                    &[header],
                )
                .expect("ancre");
            let root = Style {
                size: Size {
                    width: crate::px(560.).into(),
                    height: crate::px(138.).into(),
                },
                ..Style::default()
            };
            let root = tree
                .new_with_children(
                    LayoutStyle::new(&root, Pixels(16.), 1., None).to_taffy(),
                    &[anchor],
                )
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
