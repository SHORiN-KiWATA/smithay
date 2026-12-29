//! Element to render a wayland surface
//!
//! # Why use this implementation
//!
//! The [`WaylandSurfaceRenderElement`] provides an easy way to
//! integrate a [`WlSurface`](wayland_server::protocol::wl_surface::WlSurface) in the smithay rendering pipeline
//!
//! # How to use it
//!
//! [`WaylandSurfaceRenderElement::from_surface`] allows you to obtain a [`WaylandSurfaceRenderElement`] for a single [`WlSurface`](wayland_server::protocol::wl_surface::WlSurface).
//! To retrieve [`WaylandSurfaceRenderElement`]s for a whole surface tree you can use [`render_elements_from_surface_tree`].
//!
//! ```no_run
//! # #[cfg(all(
//! #     feature = "wayland_frontend",
//! #     feature = "backend_egl",
//! #     feature = "use_system_lib"
//! # ))]
//! # use smithay::backend::{
//! #     egl::{self, display::EGLBufferReader},
//! #     renderer::ImportEgl,
//! # };
//! # use smithay::{
//! #     backend::allocator::{Fourcc, dmabuf::Dmabuf},
//! #     backend::renderer::{
//! #         Color32F, DebugFlags, Frame, ImportDma, ImportDmaWl, ImportMem, ImportMemWl, Renderer, Texture,
//! #         TextureFilter, sync::SyncPoint, test::{DummyRenderer, DummyFramebuffer},
//! #     },
//! #     utils::{Buffer, Physical},
//! #     wayland::compositor::SurfaceData,
//! # };
//! use smithay::{
//!     backend::renderer::{
//!         damage::OutputDamageTracker,
//!         element::{
//!             Kind,
//!             surface::{render_elements_from_surface_tree, WaylandSurfaceRenderElement},
//!         },
//!     },
//!     utils::{Point, Rectangle, Size, Transform},
//! };
//! # use wayland_server::{backend::ObjectId, protocol::wl_surface::WlSurface, Resource};
//! # let display = wayland_server::Display::<()>::new().unwrap();
//! # let dh = display.handle();
//! # let surface = WlSurface::from_id(&dh, ObjectId::null()).unwrap();
//!
//! // Initialize a static damage tracked renderer
//! let mut damage_tracker = OutputDamageTracker::new((800, 600), 1.0, Transform::Normal);
//! # let mut renderer = DummyRenderer::default();
//! # let mut framebuffer = DummyFramebuffer;
//!
//! loop {
//!     // Create the render elements from the surface
//!     let location = Point::from((100, 100));
//!     let render_elements: Vec<WaylandSurfaceRenderElement<DummyRenderer>> =
//!         render_elements_from_surface_tree(&mut renderer, &surface, location, 1.0, 1.0, Kind::Unspecified);
//!
//!     // Render the element(s)
//!     damage_tracker
//!         .render_output(&mut renderer, &mut framebuffer, 0, &*render_elements, [0.8, 0.8, 0.9, 1.0])
//!         .expect("failed to render output");
//! }
//! ```

use std::fmt;

use tracing::{instrument, warn};
use wayland_server::protocol::wl_surface;

use crate::{
    backend::renderer::{
        Color32F, Frame, ImportAll, Renderer, Texture,
        utils::{
            Buffer, DamageSet, DamageSnapshot, OpaqueRegions, RendererSurfaceState,
            RendererSurfaceStateUserData, SurfaceView,
        },
    },
    utils::{
        Buffer as BufferCoords, Logical, Physical, Point, Rectangle, Scale, Size, Transform,
        user_data::UserDataMap,
    },
    wayland::{
        alpha_modifier::AlphaModifierSurfaceCachedState,
        compositor::{self, SurfaceData, TraversalAction},
    },
};

use super::{CommitCounter, Element, Id, Kind, RenderElement, UnderlyingStorage};

/// Ways to evaluation the [`Kind`] of a surface.
pub enum KindEvaluation {
    /// Static evaluation, which will always return the same [`Kind`]
    Static(Kind),
    /// Dynamic evaluation, which will return a [`Kind`] based on the [`SurfaceData`]
    Dynamic(fn(&SurfaceData) -> Kind),
    /// Dynamic evaluation, which will return a [`Kind`] based on the [`SurfaceData`] and potentially additional captured context.
    Closure(Box<dyn Fn(&SurfaceData) -> Kind>),
}

impl fmt::Debug for KindEvaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KindEvaluation::Static(kind) => kind.fmt(f),
            _ => f.write_str("Kind::<dynamic>"),
        }
    }
}

impl From<Kind> for KindEvaluation {
    fn from(value: Kind) -> Self {
        KindEvaluation::Static(value)
    }
}

impl<F: Fn(&SurfaceData) -> Kind + 'static> From<F> for KindEvaluation {
    fn from(value: F) -> Self {
        KindEvaluation::Closure(Box::new(value))
    }
}

// TODO: specialization
/*
impl From<fn(&SurfaceData) -> Kind> for KindEvaluation {
    fn from(value: fn(&SurfaceData) -> Kind) -> Self {
        KindEvaluation::Dynamic(value)
    }
}
*/

impl KindEvaluation {
    /// Create a `KindEvaluation` from a pure function.
    ///
    /// Using this instead of the `From`-implementation skips boxing
    /// and thus can provide better performance as it is not relying on dynamic dispatching.
    pub fn from_fn(func: fn(&SurfaceData) -> Kind) -> Self {
        KindEvaluation::Dynamic(func)
    }

    /// Evaluates the `Kind` for a given `SurfaceData` struct.
    pub fn eval(&self, data: &SurfaceData) -> Kind {
        match self {
            KindEvaluation::Static(res) => *res,
            KindEvaluation::Dynamic(func) => func(data),
            KindEvaluation::Closure(func) => func(data),
        }
    }
}

/// Retrieve the [`WaylandSurfaceRenderElement`]s for a surface tree
#[instrument(level = "trace", skip(renderer, location, scale, kind))]
#[profiling::function]
pub fn render_elements_from_surface_tree<R, E>(
    renderer: &mut R,
    surface: &wl_surface::WlSurface,
    location: impl Into<Point<i32, Physical>>,
    scale: impl Into<Scale<f64>>,
    alpha: f32,
    kind: impl Into<KindEvaluation>,
) -> Vec<E>
where
    R: Renderer + ImportAll,
    R::TextureId: Clone + 'static,
    E: From<WaylandSurfaceRenderElement<R>>,
{
    let location = location.into().to_f64();
    let scale = scale.into();
    let kind = kind.into();
    let mut surfaces: Vec<E> = Vec::new();

    compositor::with_surface_tree_downward(
        surface,
        location,
        |_, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    TraversalAction::DoChildren(location)
                } else {
                    TraversalAction::SkipChildren
                }
            } else {
                TraversalAction::SkipChildren
            }
        },
        |surface, states, location| {
            let mut location = *location;
            let kind = kind.eval(states);
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                let has_view = if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    true
                } else {
                    false
                };

                if has_view {
                    match WaylandSurfaceRenderElement::from_surface(
                        renderer, surface, states, location, alpha, kind,
                    ) {
                        Ok(Some(surface)) => surfaces.push(surface.into()),
                        Ok(None) => {} // surface is not mapped
                        Err(err) => {
                            warn!("Failed to import surface: {}", err);
                        }
                    };
                }
            }
        },
        |_, _, _| true,
    );

    surfaces
}

/// Texture used for the [`WaylandSurfaceRenderElement`]
#[derive(Debug)]
pub enum WaylandSurfaceTexture<R: Renderer> {
    /// A renderer texture
    Texture(R::TextureId),
    /// A solid color
    SolidColor(Color32F),
}

/// A single surface render element
pub struct WaylandSurfaceRenderElement<R: Renderer> {
    id: Id,
    location: Point<f64, Physical>,
    alpha: f32,
    kind: Kind,

    view: SurfaceView,
    buffer: Buffer,
    buffer_scale: i32,
    buffer_transform: Transform,
    buffer_dimensions: Size<i32, BufferCoords>,
    damage: DamageSnapshot<i32, BufferCoords>,
    opaque_regions: OpaqueRegions<i32, Logical>,
    texture: WaylandSurfaceTexture<R>,
}

impl<R: Renderer> fmt::Debug for WaylandSurfaceRenderElement<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaylandSurfaceRenderElement")
            .field("id", &self.id)
            .field("location", &self.location)
            .finish()
    }
}

impl<R: Renderer + ImportAll> WaylandSurfaceRenderElement<R> {
    /// Create a render element from a surface
    #[profiling::function]
    pub fn from_surface(
        renderer: &mut R,
        surface: &wl_surface::WlSurface,
        states: &SurfaceData,
        location: Point<f64, Physical>,
        alpha: f32,
        kind: Kind,
    ) -> Result<Option<Self>, R::Error>
    where
        R::TextureId: Clone + 'static,
    {
        let id = Id::from_wayland_resource(surface);
        crate::backend::renderer::utils::import_surface(renderer, states)?;

        let mut alpha_modifier_state = states.cached_state.get::<AlphaModifierSurfaceCachedState>();
        let alpha_multiplier = alpha_modifier_state.current().multiplier_f32().unwrap_or(1.0);

        let Some(data_ref) = states.data_map.get::<RendererSurfaceStateUserData>() else {
            return Ok(None);
        };
        Ok(Self::from_state(
            renderer,
            id,
            location,
            alpha * alpha_multiplier,
            kind,
            &data_ref.lock().unwrap(),
        ))
    }

    fn from_state(
        renderer: &mut R,
        id: Id,
        location: Point<f64, Physical>,
        alpha: f32,
        kind: Kind,
        data: &RendererSurfaceState,
    ) -> Option<Self>
    where
        R::TextureId: Clone + 'static,
    {
        let buffer = data.buffer()?.clone();

        let texture = if let Ok(spb) = crate::wayland::single_pixel_buffer::get_single_pixel_buffer(&buffer) {
            WaylandSurfaceTexture::SolidColor(Color32F::from(spb.rgba32f()))
        } else {
            WaylandSurfaceTexture::Texture(data.texture(renderer.context_id())?.clone())
        };

        Some(Self {
            id,
            location,
            alpha,
            kind,
            view: data.view()?,
            buffer,
            buffer_scale: data.buffer_scale(),
            buffer_transform: data.buffer_transform(),
            buffer_dimensions: data.buffer_dimensions?,
            damage: data.damage.snapshot(),
            opaque_regions: data
                .opaque_regions()
                .map(OpaqueRegions::from_slice)
                .unwrap_or_default(),
            texture,
        })
    }

    fn size(&self, scale: impl Into<Scale<f64>>) -> Size<i32, Physical> {
        ((self.view.dst.to_f64().to_physical(scale).to_point() + self.location).to_i32_round()
            - self.location.to_i32_round())
        .to_size()
    }

    /// Get the buffer dimensions in logical coordinates
    pub fn buffer_size(&self) -> Size<i32, Logical> {
        self.buffer_dimensions
            .to_logical(self.buffer_scale, self.buffer_transform)
    }

    /// Get the view into the surface
    pub fn view(&self) -> SurfaceView {
        self.view
    }

    /// Get the buffer texture
    pub fn texture(&self) -> &WaylandSurfaceTexture<R> {
        &self.texture
    }

    /// Get the buffer
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
}

impl<R: Renderer + ImportAll> Element for WaylandSurfaceRenderElement<R> {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.damage.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        Rectangle::new(self.location.to_i32_round(), self.size(scale))
    }

    fn src(&self) -> Rectangle<f64, BufferCoords> {
        self.view.src.surface_to_buffer(
            self.buffer_scale as f64,
            self.buffer_transform,
            &self.buffer_size().to_f64(),
        )
    }

    fn transform(&self) -> Transform {
        self.buffer_transform
    }

    fn damage_since(&self, scale: Scale<f64>, commit: Option<CommitCounter>) -> DamageSet<i32, Physical> {
        let dst_size = self.size(scale);

        // Linear filtering blends the pixels of an enlarged buffer with those next to them. So a
        // changed one shows up to `reach` further than its own edges.
        // Note: The filter of the renderer isn't known here. Without one this is a bit too much.
        let reach = |src: f64, dst: i32| {
            let src_pixels = src * self.buffer_scale as f64;
            let reach = 0.5 - 0.5 * src_pixels / dst as f64;
            reach.max(0.) / self.buffer_scale as f64
        };
        let reach = Point::<f64, Logical>::from((
            reach(self.view.src.size.w, dst_size.w),
            reach(self.view.src.size.h, dst_size.h),
        ));

        self.damage
            .damage_since(commit)
            .unwrap_or_else(|| DamageSet::from_slice(&[Rectangle::from_size(self.buffer_dimensions)]))
            .iter()
            .filter_map(|rect| {
                // first bring the damage into logical space
                // Note: We use f64 for this as the damage could
                // be not dividable by the buffer scale without
                // a rest
                let mut rect = rect.to_f64().buffer_to_surface(
                    self.buffer_scale as f64,
                    self.buffer_transform,
                    &self.buffer_dimensions.to_f64(),
                );
                // then add what filtering changes around it
                rect.loc -= reach;
                rect.size += reach.to_size().upscale(2.);

                rect
                    // then crop by the surface view (viewporter for example could define a src rect)
                    .intersection(self.view.src)
                    // move and scale the cropped rect (viewporter could define a dst size)
                    .map(|rect| self.view.rect_to_global(rect).to_i32_up::<i32>())
                    // now bring the damage to physical space
                    .map(|rect| {
                        // We calculate the scale between to rounded
                        // surface size and the scaled surface size
                        // and use it to scale the damage to the rounded
                        // surface size by multiplying the output scale
                        // with the result.
                        let surface_scale = dst_size.to_f64() / self.view.dst.to_f64().to_physical(scale);
                        rect.to_physical_precise_up(surface_scale * scale)
                    })
            })
            .collect::<DamageSet<_, _>>()
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        if self.alpha < 1.0 {
            return OpaqueRegions::default();
        }

        self.opaque_regions
            .iter()
            .map(|r| {
                let loc = r.loc.to_physical_precise_round(scale);
                let size = ((r.size.to_f64().to_physical(scale).to_point() + self.location).to_i32_round()
                    - self.location.to_i32_round())
                .to_size();
                Rectangle::new(loc, size)
            })
            .collect::<OpaqueRegions<_, _>>()
    }

    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn kind(&self) -> Kind {
        self.kind
    }
}

impl<R> RenderElement<R> for WaylandSurfaceRenderElement<R>
where
    R: Renderer + ImportAll,
    R::TextureId: Texture + 'static,
{
    #[inline]
    fn underlying_storage(&self, _renderer: &mut R) -> Option<UnderlyingStorage<'_>> {
        Some(UnderlyingStorage::Wayland(&self.buffer))
    }

    #[instrument(level = "trace", skip(frame))]
    #[profiling::function]
    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, BufferCoords>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), R::Error> {
        match self.texture {
            WaylandSurfaceTexture::Texture(ref texture) => frame.render_texture_from_to(
                texture,
                src,
                dst,
                damage,
                opaque_regions,
                self.buffer_transform,
                self.alpha,
            ),
            WaylandSurfaceTexture::SolidColor(color) => frame.draw_solid(dst, damage, color * self.alpha),
        }
    }
}

#[cfg(all(test, feature = "renderer_test"))]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;

    use wayland_server::{
        Client, DataInit, Dispatch, Display, DisplayHandle, Resource,
        protocol::wl_buffer::{self, WlBuffer},
    };

    use super::*;
    use crate::backend::renderer::{
        element::buffer_transform_tests::{
            TRANSFORMS, assert_crops, assert_same_damage, drawn_from, to_buffer,
        },
        test::DummyRenderer,
        utils::DamageBag,
    };

    struct State;

    impl Dispatch<WlBuffer, ()> for State {
        fn request(
            _state: &mut Self,
            _client: &Client,
            _resource: &WlBuffer,
            _request: wl_buffer::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    /// The parts of a surface that its damage depends on.
    #[derive(Debug, Clone, Copy)]
    struct Surface {
        buffer_scale: i32,
        transform: Transform,
        /// Size of the buffer after the transform and scale.
        size: (i32, i32),
        src: Option<(f64, f64, f64, f64)>,
        dst: Option<(i32, i32)>,
        location: (f64, f64),
        scale: f64,
    }

    impl Surface {
        fn new(size: (i32, i32), scale: f64) -> Self {
            Self {
                buffer_scale: 1,
                transform: Transform::Normal,
                size,
                src: None,
                dst: None,
                location: (0., 0.),
                scale,
            }
        }

        /// Returns an element with this damage since the first commit.
        fn element(
            &self,
            buffer: &Buffer,
            damage: Rectangle<i32, BufferCoords>,
        ) -> (WaylandSurfaceRenderElement<DummyRenderer>, CommitCounter) {
            let size = Size::<i32, Logical>::from(self.size);
            let mut bag = DamageBag::default();
            let first = bag.current_commit();
            bag.add([damage]);

            let src = self
                .src
                .map_or(Rectangle::from_size(size.to_f64()), |(x, y, w, h)| {
                    Rectangle::new((x, y).into(), (w, h).into())
                });
            let elem = WaylandSurfaceRenderElement {
                id: Id::new(),
                location: self.location.into(),
                alpha: 1.,
                kind: Kind::Unspecified,
                view: SurfaceView {
                    src,
                    dst: self.dst.map_or(size, Size::from),
                    offset: Point::default(),
                },
                buffer: buffer.clone(),
                buffer_scale: self.buffer_scale,
                buffer_transform: self.transform,
                buffer_dimensions: size.to_buffer(self.buffer_scale, self.transform),
                damage: bag.snapshot(),
                opaque_regions: OpaqueRegions::default(),
                texture: WaylandSurfaceTexture::SolidColor(Color32F::BLACK),
            };
            (elem, first)
        }
    }

    fn with_buffer(f: impl FnOnce(&Buffer)) {
        let display = Display::<State>::new().unwrap();
        let mut dh = display.handle();
        let (_other_end, stream) = UnixStream::pair().unwrap();
        let client = dh.insert_client(stream, Arc::new(())).unwrap();
        let buffer = client
            .create_resource::<WlBuffer, _, State>(&dh, WlBuffer::interface().version, ())
            .unwrap();
        f(&Buffer::with_implicit(buffer));
    }

    /// Checks the damage of a change against the pixels that linear filtering takes from it.
    fn check(buffer: &Buffer, surface: Surface, change: Rectangle<i32, BufferCoords>) {
        let (elem, first) = surface.element(buffer, change);
        let dst = elem.size(surface.scale);
        let damage = elem.damage_since(surface.scale.into(), Some(first));

        let view = elem.view;
        let change = change.to_f64();
        // How much the changed pixels add to the color at this position, along one axis.
        let share = |pos: f64, start: f64, size: f64| {
            let pos = pos - 0.5;
            let first = pos.floor();
            let is_changed = |pixel: f64| f64::from(pixel >= start && pixel < start + size);
            is_changed(first) * (1. - (pos - first)) + is_changed(first + 1.) * (pos - first)
        };
        for y in 0..dst.h {
            for x in 0..dst.w {
                let pos = Point::<f64, Logical>::from((
                    view.src.loc.x + (x as f64 + 0.5) / dst.w as f64 * view.src.size.w,
                    view.src.loc.y + (y as f64 + 0.5) / dst.h as f64 * view.src.size.h,
                ));
                let pos = to_buffer(pos, elem.buffer_size().to_f64(), surface.transform)
                    .upscale(surface.buffer_scale as f64);
                let share =
                    share(pos.x, change.loc.x, change.size.w) * share(pos.y, change.loc.y, change.size.h);
                assert!(
                    share < 1. / 255. || damage.iter().any(|rect| rect.contains((x, y))),
                    "({x}, {y}) of {dst:?} isn't in {damage:?} for {change:?}, {surface:?}"
                );
            }
        }
    }

    #[test]
    fn damage_covers_filtered_pixels() {
        let views = [
            (None, None),
            // Enlarged, made smaller, and one of each.
            (None, Some((31, 23))),
            (None, Some((9, 7))),
            (None, Some((31, 7))),
            // Only a part of the buffer, which filtering looks beyond.
            (Some((3., 2., 11., 9.)), Some((11, 9))),
            (Some((3., 2., 11., 9.)), Some((25, 20))),
            (Some((2.5, 1.25, 7.5, 8.5)), Some((10, 5))),
        ];
        with_buffer(|buffer| {
            for buffer_scale in [1, 2] {
                for transform in TRANSFORMS {
                    for (src, dst) in views {
                        for location in [(0., 0.), (10.4, 7.7)] {
                            for scale in [1., 1.3, 1.5, 2., 2.75] {
                                let surface = Surface {
                                    buffer_scale,
                                    transform,
                                    src,
                                    dst,
                                    location,
                                    ..Surface::new((20, 14), scale)
                                };
                                let size = Size::<i32, Logical>::from(surface.size)
                                    .to_buffer(buffer_scale, transform);
                                let changes = [
                                    // Next to every edge, and away from them.
                                    (0, 0, 1, 1),
                                    (size.w - 2, size.h - 1, 2, 1),
                                    (5, 6, 4, 3),
                                    (7, 0, 1, size.h),
                                    (0, 3, size.w, 1),
                                    (0, 0, size.w, size.h),
                                ];
                                for (x, y, w, h) in changes {
                                    let change = Rectangle::new((x, y).into(), (w, h).into());
                                    check(buffer, surface, change);
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn turned_buffers_show_the_same_part() {
        let views = [
            (None, None),
            (Some((3., 2., 11., 9.)), Some((11, 9))),
            (Some((2.5, 1.25, 7.5, 8.5)), Some((31, 5))),
        ];
        with_buffer(|buffer| {
            for buffer_scale in [1, 2] {
                for transform in TRANSFORMS {
                    for (src, dst) in views {
                        let surface = Surface {
                            buffer_scale,
                            transform,
                            src,
                            dst,
                            ..Surface::new((20, 14), 1.3)
                        };
                        let damage = Rectangle::from_size((1, 1).into());
                        let (elem, _) = surface.element(buffer, damage);
                        let view = elem.view.src;
                        for (x, y) in [(0., 0.), (1., 1.), (0.2, 0.7)] {
                            let pos = Point::from((view.size.w * x, view.size.h * y)) + view.loc;
                            let expected = to_buffer(pos, (20., 14.).into(), transform);
                            let drawn = drawn_from(&elem, (x, y));
                            let diff = drawn - expected.upscale(buffer_scale as f64);
                            assert!(diff.x.abs() + diff.y.abs() < 1e-6, "{drawn:?}, {surface:?}");
                        }
                        assert_crops(|| surface.element(buffer, damage).0, 1.3);
                    }
                }
            }
        });
    }

    #[test]
    fn turned_buffers_have_the_same_damage() {
        with_buffer(|buffer| {
            for buffer_scale in [1, 2] {
                for src in [None, Some((3., 2., 11., 9.))] {
                    for scale in [1., 1.3] {
                        assert_same_damage((20, 14).into(), buffer_scale, |transform, change| {
                            let surface = Surface {
                                buffer_scale,
                                transform,
                                src,
                                dst: src.map(|_| (11, 9)),
                                ..Surface::new((20, 14), scale)
                            };
                            let (elem, first) = surface.element(buffer, change);
                            elem.damage_since(scale.into(), Some(first))
                        });
                    }
                }
            }
        });
    }

    #[test]
    fn damage_only_grows_when_enlarged() {
        with_buffer(|buffer| {
            let damage = |surface: Surface, (x, y, w, h)| {
                let change = Rectangle::new((x, y).into(), (w, h).into());
                let (elem, first) = surface.element(buffer, change);
                let damage = elem.damage_since(surface.scale.into(), Some(first));
                assert_eq!(damage.len(), 1);
                let rect = damage[0];
                (rect.loc.x, rect.loc.y, rect.size.w, rect.size.h)
            };

            let same = Surface::new((100, 100), 1.);
            assert_eq!(damage(same, (10, 20, 30, 40)), (10, 20, 30, 40));

            // As many pixels as on the output.
            let fractional = Surface {
                src: Some((0., 0., 390., 390.)),
                dst: Some((300, 300)),
                ..Surface::new((390, 390), 1.3)
            };
            assert_eq!(damage(fractional, (130, 130, 13, 13)), (130, 130, 13, 13));

            // Twice the pixels, which is more than the output has.
            let smaller = Surface {
                buffer_scale: 2,
                ..Surface::new((100, 100), 1.5)
            };
            assert_eq!(damage(smaller, (20, 40, 40, 40)), (15, 30, 30, 30));

            // Only along the axis that is enlarged.
            let wide = Surface {
                dst: Some((200, 100)),
                ..Surface::new((100, 100), 1.)
            };
            assert_eq!(damage(wide, (10, 20, 30, 40)), (19, 20, 62, 40));
            // Not beyond the surface.
            assert_eq!(damage(wide, (0, 0, 100, 100)), (0, 0, 200, 100));
        });
    }
}
