use std::ops::Range;

use wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::{
    ChangeCause, ContentHint, ContentPurpose,
};

use crate::{
    input::{Seat, SeatHandler},
    utils::{Logical, Rectangle},
    wayland::text_input::TextInputSeat,
};

use super::InputMethodSeat;

/// A text input that belongs to the compositor itself, for text fields that it draws.
///
/// It has the state that clients describe with `zwp_text_input_v3`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositorTextInput {
    /// What kind of text goes into the text input.
    pub content_type: (ContentHint, ContentPurpose),
    /// The text around the cursor without the preedit, and the cursor and the other end of the
    /// selection as byte offsets into it.
    ///
    /// Without this, the input method can't delete text around the cursor. The protocol limits the
    /// text to 4000 bytes.
    pub surrounding_text: Option<(String, u32, u32)>,
    /// What changed the surrounding text.
    pub change_cause: ChangeCause,
    /// The area of the text cursor, which the popup of the input method shouldn't cover.
    ///
    /// The compositor is free to choose what this is relative to. It gets the rectangle back from
    /// [`PopupSurface::text_input_rectangle`](super::PopupSurface::text_input_rectangle).
    pub cursor_rectangle: Rectangle<i32, Logical>,
}

impl Default for CompositorTextInput {
    fn default() -> Self {
        Self {
            content_type: (ContentHint::None, ContentPurpose::Normal),
            surrounding_text: None,
            change_cause: ChangeCause::Other,
            cursor_rectangle: Rectangle::default(),
        }
    }
}

/// Changes that an input method makes to a text input all at once.
///
/// The text input applies them like the `done` event of `zwp_text_input_v3` says: it removes the
/// previous preedit, deletes the surrounding text, inserts the committed text, and then shows the new
/// preedit at the cursor, if there is one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextInputEdit {
    /// How many bytes to delete before and after the cursor.
    ///
    /// These come from the input method and can be out of range or split a character.
    pub delete_surrounding_text: Option<(u32, u32)>,
    /// Text to insert at the cursor.
    pub commit_string: Option<String>,
    /// Text that the input method is still composing.
    pub preedit: Option<Preedit>,
}

/// Text that an input method is still composing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Preedit {
    /// The text, which can be empty.
    pub text: String,
    /// The cursor as a range of bytes in the text, which is empty unless the input method highlights a
    /// part of it.
    ///
    /// This is `None` if the cursor should be hidden, or if the input method sent a range that isn't
    /// valid for the text.
    pub cursor: Option<Range<usize>>,
}

impl Preedit {
    /// Takes the arguments of `set_preedit_string`.
    pub(super) fn new(text: String, cursor_begin: i32, cursor_end: i32) -> Self {
        let begin = usize::try_from(cursor_begin).ok();
        let end = usize::try_from(cursor_end).ok();
        let cursor = begin.zip(end).map(|(begin, end)| begin..end);
        let cursor = cursor.filter(|cursor| text.get(cursor.clone()).is_some());
        Self { text, cursor }
    }
}

/// Make the compositor's own text input the active one of the seat, update it, or give it up with
/// `None`.
///
/// While the compositor has a text input, the input method of the seat works for it instead of the
/// focused client, regardless of the keyboard focus. Clients get a `leave` for their text inputs, and an
/// `enter` for the then focused one once the compositor gives its text input up. The input method can
/// start and stop in the meantime.
///
/// What the input method enters arrives in
/// [`InputMethodHandler::compositor_text_input_edited`](super::InputMethodHandler::compositor_text_input_edited).
/// The popup of the input method has no
/// [parent](super::PopupSurface::get_parent) meanwhile.
///
/// This is only about the text. If the input method grabs the keyboard, it gets the keys that the
/// compositor forwards with [`KeyboardHandle::input_forward`], and the keys that it doesn't use come
/// back through its virtual keyboard. The compositor must tell these apart from keys for the focused
/// client, see [`InputMethodHandle::keyboard_grab_client`]. Right after the text input became the active
/// one, or stopped being it, the input method may not be ready for keys yet, see
/// [`InputMethodHandle::is_keyboard_grab_current`].
///
/// Must not be called from the popup methods of [`InputMethodHandler`](super::InputMethodHandler).
///
/// [`KeyboardHandle::input_forward`]: crate::input::keyboard::KeyboardHandle::input_forward
/// [`InputMethodHandle::keyboard_grab_client`]: super::InputMethodHandle::keyboard_grab_client
/// [`InputMethodHandle::is_keyboard_grab_current`]: super::InputMethodHandle::is_keyboard_grab_current
pub fn set_compositor_text_input<D: SeatHandler + 'static>(
    state: &mut D,
    seat: &Seat<D>,
    text_input: Option<CompositorTextInput>,
) {
    let handle = seat.text_input();
    let input_method = seat.input_method();
    let old = handle.compositor_text_input();

    match (old, text_input) {
        (None, None) => {}
        (None, Some(new)) => {
            if handle.has_active_text_input() {
                input_method.deactivate_input_method(state);
            }
            if input_method.has_instance() || handle.compositor_input_method() {
                handle.leave();
            }

            handle.store_compositor_text_input(Some(new.clone()));
            input_method.activate_for_compositor(state, &new);
        }
        (Some(old), Some(new)) => {
            if old != new {
                handle.store_compositor_text_input(Some(new.clone()));
                input_method.update_for_compositor(state, Some(&old), &new);
            }
        }
        (Some(_), None) => {
            input_method.deactivate_for_compositor(state);
            handle.store_compositor_text_input(None);

            if input_method.has_instance() || handle.compositor_input_method() {
                handle.enter();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Preedit;

    #[test]
    fn preedit_cursor() {
        let cursor = |begin, end| Preedit::new(String::from("你好"), begin, end).cursor;

        assert_eq!(cursor(3, 3), Some(3..3));
        assert_eq!(cursor(0, 6), Some(0..6));
        assert_eq!(cursor(-1, -1), None);
        assert_eq!(cursor(1, 3), None);
        assert_eq!(cursor(3, 0), None);
        assert_eq!(cursor(6, 7), None);
    }
}
