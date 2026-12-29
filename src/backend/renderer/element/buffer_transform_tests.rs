//! Elements must look the same whatever the transform of their buffer is.

use crate::{
    backend::{
        allocator::Fourcc,
        renderer::{
            ImportMem, Renderer,
            element::{
                Element, Id, Kind,
                memory::{MemoryRenderBuffer, MemoryRenderBufferRenderElement},
                texture::TextureRenderElement,
                utils::CropRenderElement,
            },
            test::DummyRenderer,
            utils::{DamageBag, DamageSet},
        },
    },
    utils::{Buffer, Logical, Physical, Point, Rectangle, Size, Transform},
};

pub(super) const TRANSFORMS: [Transform; 8] = [
    Transform::Normal,
    Transform::_90,
    Transform::_180,
    Transform::_270,
    Transform::Flipped,
    Transform::Flipped90,
    Transform::Flipped180,
    Transform::Flipped270,
];

/// Size of the buffers after their transform and scale.
const SIZE: (i32, i32) = (20, 14);

/// Where a point of a surface with this size is in its buffer, by the Wayland protocol.
pub(super) fn to_buffer(
    Point { x, y, .. }: Point<f64, Logical>,
    Size { w, h, .. }: Size<f64, Logical>,
    transform: Transform,
) -> Point<f64, Buffer> {
    match transform {
        Transform::Normal => (x, y),
        Transform::_90 => (y, w - x),
        Transform::_180 => (w - x, h - y),
        Transform::_270 => (h - y, x),
        Transform::Flipped => (w - x, y),
        Transform::Flipped90 => (y, x),
        Transform::Flipped180 => (x, h - y),
        Transform::Flipped270 => (h - y, w - x),
    }
    .into()
}

/// Where renderers take a point of an element from. The point goes from 0 to 1.
pub(super) fn drawn_from(elem: &impl Element, pos: (f64, f64)) -> Point<f64, Buffer> {
    let src = elem.src();
    let pos = to_buffer(pos.into(), (1., 1.).into(), elem.transform());
    src.loc + Point::from((pos.x * src.size.w, pos.y * src.size.h))
}

/// Checks that parts of an element, and parts of those, show the same as the whole element there.
pub(super) fn assert_crops<E: Element>(element: impl Fn() -> E, scale: f64) {
    let whole = element();
    let geo = whole.geometry(scale.into());
    for (left, top, right, bottom) in [(0, 0, 0, 0), (3, 0, 1, 2), (0, 2, 4, 1), (-5, 1, -5, 0)] {
        let rect = Rectangle::new(
            geo.loc + Point::from((left, top)),
            (geo.size.w - left - right, geo.size.h - top - bottom).into(),
        );
        let crop = CropRenderElement::from_element(element(), scale, rect).unwrap();
        assert_crop(&whole, &crop, scale);

        let mut smaller = crop.geometry(scale.into());
        smaller.loc.x += 1;
        smaller.size -= Size::from((2, 1));
        let crop = CropRenderElement::from_element(crop, scale, smaller).unwrap();
        assert_crop(&whole, &crop, scale);
    }
}

fn assert_crop(whole: &impl Element, crop: &impl Element, scale: f64) {
    let whole_geo = whole.geometry(scale.into()).to_f64();
    let geo = crop.geometry(scale.into()).to_f64();
    for (x, y) in [(0., 0.), (1., 1.), (0.2, 0.7)] {
        let pos = geo.loc + Point::from((x * geo.size.w, y * geo.size.h)) - whole_geo.loc;
        let expected = drawn_from(whole, (pos.x / whole_geo.size.w, pos.y / whole_geo.size.h));
        let diff = drawn_from(crop, (x, y)) - expected;
        assert!(
            diff.x.abs() + diff.y.abs() < 1e-6,
            "{:?}, {geo:?} of {whole_geo:?}",
            whole.transform()
        );
    }
}

/// Checks that a change of the same part of the surface causes the same damage for all transforms.
pub(super) fn assert_same_damage(
    size: Size<i32, Logical>,
    buffer_scale: i32,
    damage: impl Fn(Transform, Rectangle<i32, Buffer>) -> DamageSet<i32, Physical>,
) {
    for (x, y, w, h) in [(5, 3, 4, 6), (0, 0, 7, 3), (9, 8, 11, 6)] {
        let corners = [(x, y), (x + w, y + h)].map(|(x, y)| Point::from((x as f64, y as f64)));
        let damage = |transform| {
            let [a, b] = corners.map(|pos| to_buffer(pos, size.to_f64(), transform).to_i32_round::<i32>());
            let change =
                Rectangle::from_extremities((a.x.min(b.x), a.y.min(b.y)), (a.x.max(b.x), a.y.max(b.y)));
            damage(transform, change.upscale(buffer_scale)).to_vec()
        };
        let expected = damage(Transform::Normal);
        assert_eq!(expected.len(), 1);
        for transform in TRANSFORMS {
            assert_eq!(damage(transform), expected, "{transform:?}");
        }
    }
}

/// What to show of the buffer. When it's a part, it's enlarged to the size of the whole buffer.
const SOURCES: [Option<(f64, f64, f64, f64)>; 2] = [None, Some((3., 2., 10., 7.))];

fn check_src(elem: &impl Element, src: Option<(f64, f64, f64, f64)>, buffer_scale: i32) {
    let size = Size::from(SIZE).to_f64();
    let (left, top, w, h) = src.unwrap_or((0., 0., size.w, size.h));
    for (x, y) in [(0., 0.), (1., 1.), (0.2, 0.7)] {
        let pos = Point::from((left + x * w, top + y * h));
        let expected = to_buffer(pos, size, elem.transform()).upscale(buffer_scale as f64);
        let diff = drawn_from(elem, (x, y)) - expected;
        assert!(diff.x.abs() + diff.y.abs() < 1e-6, "{:?}", elem.transform());
    }
}

fn to_rect((x, y, w, h): (f64, f64, f64, f64)) -> Rectangle<f64, Logical> {
    Rectangle::new((x, y).into(), (w, h).into())
}

#[test]
fn turned_textures_look_the_same() {
    let mut renderer = DummyRenderer;
    for buffer_scale in [1, 2] {
        for src in SOURCES {
            let mut element = |transform, change: Rectangle<i32, Buffer>| {
                let size = Size::<i32, Logical>::from(SIZE).to_buffer(buffer_scale, transform);
                let texture = renderer
                    .import_memory(&[], Fourcc::Argb8888, size, false)
                    .unwrap();
                let mut bag = DamageBag::default();
                let first = bag.current_commit();
                bag.add([change]);
                let elem = TextureRenderElement::from_texture_with_damage(
                    Id::new(),
                    renderer.context_id(),
                    (3., 5.),
                    texture,
                    buffer_scale,
                    transform,
                    None,
                    src.map(to_rect),
                    Some(SIZE.into()),
                    // The same part, to get it back as an opaque region.
                    Some(vec![change]),
                    bag.snapshot(),
                    Kind::Unspecified,
                );
                (elem, first)
            };

            for transform in TRANSFORMS {
                let change = Rectangle::from_size((1, 1).into());
                check_src(&element(transform, change).0, src, buffer_scale);
            }
            let element = std::cell::RefCell::new(&mut element);
            for transform in TRANSFORMS {
                let change = Rectangle::from_size((1, 1).into());
                assert_crops(|| element.borrow_mut()(transform, change).0, 1.3);
            }
            assert_same_damage(SIZE.into(), buffer_scale, |transform, change| {
                let (elem, first) = element.borrow_mut()(transform, change);
                let damage = elem.damage_since(1.3.into(), Some(first));
                assert_eq!(elem.opaque_regions(1.3.into()).to_vec(), damage.to_vec());
                damage
            });
        }
    }
}

#[test]
fn turned_memory_buffers_look_the_same() {
    for buffer_scale in [1, 2] {
        for src in SOURCES {
            let element = |transform, change: Rectangle<i32, Buffer>| {
                let size = Size::<i32, Logical>::from(SIZE).to_buffer(buffer_scale, transform);
                let regions = Some(vec![change]);
                let mut buffer =
                    MemoryRenderBuffer::new(Fourcc::Argb8888, size, buffer_scale, transform, regions);
                let element = |buffer: &MemoryRenderBuffer| {
                    MemoryRenderBufferRenderElement::from_buffer(
                        &mut DummyRenderer,
                        (3., 5.),
                        buffer,
                        None,
                        src.map(to_rect),
                        Some(SIZE.into()),
                        Kind::Unspecified,
                    )
                    .unwrap()
                };
                let first = element(&buffer).current_commit();
                let mut context = buffer.render();
                context.draw(|_| Ok::<_, ()>(vec![change])).unwrap();
                drop(context);
                (element(&buffer), first)
            };

            for transform in TRANSFORMS {
                let change = Rectangle::from_size((1, 1).into());
                check_src(&element(transform, change).0, src, buffer_scale);
                assert_crops(|| element(transform, change).0, 1.3);
            }
            assert_same_damage(SIZE.into(), buffer_scale, |transform, change| {
                let (elem, first) = element(transform, change);
                let damage = elem.damage_since(1.3.into(), Some(first));
                assert_eq!(elem.opaque_regions(1.3.into()).to_vec(), damage.to_vec());
                damage
            });
        }
    }
}
