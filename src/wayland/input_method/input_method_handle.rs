use std::{
    fmt, mem,
    sync::{Arc, Mutex},
};

use tracing::{debug, warn};
use wayland_protocols_misc::zwp_input_method_v2::server::{
    zwp_input_method_keyboard_grab_v2::ZwpInputMethodKeyboardGrabV2,
    zwp_input_method_v2::{self, ZwpInputMethodV2},
    zwp_input_popup_surface_v2::ZwpInputPopupSurfaceV2,
};
use wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, Resource, protocol::wl_keyboard::KeymapFormat,
};
use wayland_server::{
    backend::{ClientId, ObjectId},
    protocol::wl_surface::WlSurface,
};

use crate::{
    input::{SeatHandler, keyboard::KeyboardHandle},
    utils::{Logical, Rectangle, SERIAL_COUNTER, alive_tracker::AliveTracker},
    wayland::{Dispatch2, compositor, seat::WaylandFocus, text_input::TextInputHandle},
};

use super::{
    CompositorTextInput, INPUT_POPUP_SURFACE_ROLE, InputMethodHandler, InputMethodKeyboardUserData,
    InputMethodPopupSurfaceUserData, Preedit, TextInputEdit,
    input_method_keyboard_grab::InputMethodKeyboardGrab,
    input_method_popup_surface::{PopupHandle, PopupParent, PopupSurface},
};

#[derive(Default, Debug)]
pub(crate) struct InputMethod {
    pub instance: Option<Instance>,
    pub popup_handle: PopupHandle,
    pub keyboard_grab: InputMethodKeyboardGrab,
}

impl InputMethod {
    fn is_keyboard_grab_current(&self) -> bool {
        let keyboard = self.keyboard_grab.inner.lock().unwrap();
        keyboard.grab.is_some() && keyboard.is_current
    }
}

/// Arguments of the requests that take effect with the next `commit`.
#[derive(Debug, Default)]
struct PendingText {
    delete_surrounding_text: Option<(u32, u32)>,
    commit_string: Option<String>,
    preedit_string: Option<(String, i32, i32)>,
}

#[derive(Debug)]
pub(crate) struct Instance {
    pub object: ZwpInputMethodV2,
    pub serial: u32,
    /// What the input method sent since its last `commit`.
    pending: PendingText,
    /// The surface of the text input that the input method was last activated for, or `None` if it was
    /// the compositor's own one.
    surface: Option<ObjectId>,
    /// The serial when the input method was last deactivated.
    deactivated_serial: u32,
    /// What the input method commits up to this serial was meant for another text input than the one
    /// that it was last activated for.
    outdated_serial: u32,
    /// The serial of the last `commit`.
    commit_serial: u32,
    /// Whether the input method seems to get its serials right.
    counts_serials: bool,
}

impl Instance {
    /// Send the done incrementing the serial.
    pub(crate) fn done(&mut self) {
        self.object.done();
        self.serial += 1;
    }

    /// Resets the state for a text input on the surface, or for the compositor's own one.
    fn reset(&mut self, surface: Option<&WlSurface>) {
        self.pending = PendingText::default();
        // When the same surface has the text input again, late text still belongs there. Clients can do
        // that in the middle of composing, for example when the user clicks into the text.
        let surface = surface.map(|surface| surface.id());
        if self.surface != surface {
            self.surface = surface;
            self.outdated_serial = self.deactivated_serial;
        }
    }

    /// Takes note of a `commit`, and returns whether it was meant for another text input than the current
    /// one, because the input method hadn't heard of the change when it sent it.
    ///
    /// When in doubt, it wasn't, since dropping everything that an input method writes is worse than late
    /// text. The serial alone doesn't tell: ibus 1.5.32 to 1.5.34, for example, start counting from 0
    /// again whenever a global appears.
    fn is_commit_outdated(&mut self, serial: u32, grab_is_current: bool) -> bool {
        if serial == self.serial {
            self.counts_serials = true;
        } else if serial > self.serial || serial < self.commit_serial {
            self.counts_serials = false;
        }
        self.commit_serial = serial;

        // Having grabbed the keyboard anew, it must know.
        self.counts_serials && !grab_is_current && serial <= self.outdated_serial
    }
}

/// Handle to an input method instance
#[derive(Default, Debug, Clone)]
pub struct InputMethodHandle {
    pub(crate) inner: Arc<Mutex<InputMethod>>,
}

impl InputMethodHandle {
    pub(super) fn add_instance(&self, instance: &ZwpInputMethodV2) {
        let mut inner = self.inner.lock().unwrap();
        if inner.instance.is_some() {
            // Only one input method per seat: a newcomer is made unavailable and inert.
            instance.unavailable();
        } else {
            inner.instance = Some(Instance {
                object: instance.clone(),
                serial: 0,
                pending: PendingText::default(),
                surface: None,
                deactivated_serial: 0,
                outdated_serial: 0,
                commit_serial: 0,
                counts_serials: false,
            });
        }
    }

    /// Whether there's an active instance of input-method.
    pub fn has_instance(&self) -> bool {
        self.inner.lock().unwrap().instance.is_some()
    }

    /// The client of the active input method instance
    pub fn client(&self) -> Option<Client> {
        let inner = self.inner.lock().unwrap();
        inner.instance.as_ref()?.object.client()
    }

    /// Whether `object` is the seat's active input method instance.
    pub(super) fn is_active_instance(&self, object: &ZwpInputMethodV2) -> bool {
        self.inner
            .lock()
            .unwrap()
            .instance
            .as_ref()
            .is_some_and(|i| i.object.id() == object.id())
    }

    /// Callback function to access the input method object
    pub(crate) fn with_instance<F>(&self, f: F)
    where
        F: FnOnce(&mut Instance),
    {
        let mut inner = self.inner.lock().unwrap();
        if let Some(instance) = inner.instance.as_mut() {
            f(instance);
        }
    }

    /// Callback function to access the input method.
    pub(crate) fn with_input_method<F>(&self, mut f: F)
    where
        F: FnMut(&mut InputMethod),
    {
        let mut inner = self.inner.lock().unwrap();
        f(&mut inner);
    }

    /// Indicates that an input method has grabbed a keyboard
    pub fn keyboard_grabbed(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        let keyboard = inner.keyboard_grab.inner.lock().unwrap();
        keyboard.grab.is_some()
    }

    /// The client of the input method that has grabbed the keyboard, if any.
    ///
    /// This is necessary since input methods like fcitx typically grab the
    /// keyboard, and forward unhandled keys through its own virtual keyboard.
    /// These may result in an infinite loop if forwarded back through the grab.
    /// The compositor should compare the client of virtual keyboards with this,
    /// and forward keys from them with
    /// [`KeyboardHandle::input_forward_bypassing_grab`].
    pub fn keyboard_grab_client(&self) -> Option<Client> {
        let inner = self.inner.lock().unwrap();
        let keyboard = inner.keyboard_grab.inner.lock().unwrap();
        keyboard.grab.as_ref()?.client()
    }

    /// Whether the input method has grabbed the keyboard since it was last deactivated.
    ///
    /// Many input methods release their grab when they are deactivated, and grab the keyboard again when
    /// they are activated. In the meantime, keys still go to the old grab, if there is one, and get lost.
    /// A compositor can wait for this before it forwards keys that the user pressed right after a change
    /// of the focus. But it can't rely on it, since other input methods keep the same grab all the time,
    /// or never take one.
    pub fn is_keyboard_grab_current(&self) -> bool {
        self.inner.lock().unwrap().is_keyboard_grab_current()
    }

    pub(crate) fn set_text_input_rectangle<D: SeatHandler + 'static>(
        &self,
        state: &mut D,
        rect: Rectangle<i32, Logical>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        inner.popup_handle.rectangle = rect;

        let mut popup_surface = match inner.popup_handle.surface.clone() {
            Some(popup_surface) => popup_surface,
            None => return,
        };

        popup_surface.set_text_input_rectangle(rect.loc.x, rect.loc.y, rect.size.w, rect.size.h);

        if let Some(instance) = &inner.instance {
            let data = instance.object.data::<InputMethodUserData<D>>().unwrap();
            (data.popup_repositioned)(state, popup_surface);
        };
    }

    /// Activate input method on the given surface.
    pub(crate) fn activate_input_method<D: SeatHandler + 'static>(&self, state: &mut D, surface: &WlSurface) {
        self.activate(state, Some(surface));
    }

    /// Activate the input method on the given surface, or on the compositor's own text input.
    fn activate<D: SeatHandler + 'static>(&self, state: &mut D, surface: Option<&WlSurface>) {
        self.with_input_method(|im| {
            if let Some(instance) = im.instance.as_mut() {
                instance.object.activate();
                instance.reset(surface);
                if let Some(popup) = im.popup_handle.surface.as_mut() {
                    let data = instance.object.data::<InputMethodUserData<D>>().unwrap();
                    let parent = surface.map(|surface| PopupParent {
                        surface: surface.clone(),
                        location: (data.popup_geometry_callback)(state, surface),
                    });
                    // Remove old popup.
                    (data.dismiss_popup)(state, popup.clone());

                    // Add a new one with updated parent.
                    popup.set_parent(parent);
                    (data.new_popup)(state, popup.clone());
                }
            }
        });
    }

    /// Deactivate the active input method, unless it is active on the compositor's own text input,
    /// which doesn't depend on what clients do.
    ///
    /// The `done` is always send when deactivating IME.
    pub(crate) fn deactivate_input_method<D: SeatHandler + 'static>(&self, state: &mut D) {
        self.deactivate(state, false);
    }

    fn deactivate<D: SeatHandler + 'static>(&self, state: &mut D, for_compositor: bool) {
        self.with_input_method(|im| {
            if let Some(instance) = im.instance.as_mut() {
                let object = instance.object.clone();
                let data = object.data::<InputMethodUserData<D>>().unwrap();
                if data.text_input_handle.has_compositor_text_input() != for_compositor {
                    return;
                }

                instance.object.deactivate();
                instance.done();
                instance.deactivated_serial = instance.serial;
                im.keyboard_grab.inner.lock().unwrap().is_current = false;
                if let Some(popup) = im.popup_handle.surface.as_mut() {
                    if popup.get_parent().is_some() || for_compositor {
                        (data.dismiss_popup)(state, popup.clone());
                    }
                    popup.set_parent(None);
                }
            }
        });
    }

    /// Activate the input method for the compositor's own text input.
    pub(super) fn activate_for_compositor<D: SeatHandler + 'static>(
        &self,
        state: &mut D,
        text_input: &CompositorTextInput,
    ) {
        self.activate(state, None);
        self.update_for_compositor(state, None, text_input);
    }

    /// Tell the input method what changed in the compositor's own text input.
    pub(super) fn update_for_compositor<D: SeatHandler + 'static>(
        &self,
        state: &mut D,
        old: Option<&CompositorTextInput>,
        new: &CompositorTextInput,
    ) {
        self.with_instance(|instance| {
            if let Some((text, cursor, anchor)) = &new.surrounding_text {
                if old.is_none_or(|old| old.surrounding_text != new.surrounding_text) {
                    let object = &instance.object;
                    object.surrounding_text(text.clone(), *cursor, *anchor);
                    object.text_change_cause(new.change_cause);
                }
            }
            if old.is_none_or(|old| old.content_type != new.content_type) {
                let (hint, purpose) = new.content_type;
                instance.object.content_type(hint, purpose);
            }
        });
        if old.is_none_or(|old| old.cursor_rectangle != new.cursor_rectangle) {
            self.set_text_input_rectangle(state, new.cursor_rectangle);
        }
        self.with_instance(|instance| instance.done());
    }

    /// Deactivate the input method for the compositor's own text input.
    pub(super) fn deactivate_for_compositor<D: SeatHandler + 'static>(&self, state: &mut D) {
        self.deactivate(state, true);
    }
}

/// User data of ZwpInputMethodV2 object
pub struct InputMethodUserData<D: SeatHandler> {
    pub(super) handle: InputMethodHandle,
    pub(crate) text_input_handle: TextInputHandle,
    pub(crate) keyboard_handle: KeyboardHandle<D>,
    pub(crate) popup_geometry_callback: fn(&D, &WlSurface) -> Rectangle<i32, Logical>,
    pub(crate) new_popup: fn(&mut D, PopupSurface),
    pub(crate) popup_repositioned: fn(&mut D, PopupSurface),
    pub(crate) dismiss_popup: fn(&mut D, PopupSurface),
}

impl<D: SeatHandler> fmt::Debug for InputMethodUserData<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InputMethodUserData")
            .field("handle", &self.handle)
            .field("text_input_handle", &self.text_input_handle)
            .field("keyboard_handle", &self.keyboard_handle)
            .finish()
    }
}

impl<D> Dispatch2<ZwpInputMethodV2, D> for InputMethodUserData<D>
where
    D: Dispatch<ZwpInputPopupSurfaceV2, InputMethodPopupSurfaceUserData>,
    D: Dispatch<ZwpInputMethodKeyboardGrabV2, InputMethodKeyboardUserData<D>>,
    D: SeatHandler,
    D: InputMethodHandler,
    <D as SeatHandler>::KeyboardFocus: WaylandFocus,
    D: 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        seat: &ZwpInputMethodV2,
        request: zwp_input_method_v2::Request,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        // An inert newcomer drives nothing, but new-id requests must still init a child.
        if !self.handle.is_active_instance(seat) {
            match request {
                zwp_input_method_v2::Request::GetInputPopupSurface { id, .. } => {
                    data_init.init(
                        id,
                        InputMethodPopupSurfaceUserData {
                            alive_tracker: AliveTracker::default(),
                        },
                    );
                }
                zwp_input_method_v2::Request::GrabKeyboard { keyboard } => {
                    let keyboard_grab = self.handle.inner.lock().unwrap().keyboard_grab.clone();
                    data_init.init(
                        keyboard,
                        InputMethodKeyboardUserData {
                            handle: keyboard_grab,
                            keyboard_handle: self.keyboard_handle.clone(),
                        },
                    );
                }
                _ => {}
            }
            return;
        }
        match request {
            zwp_input_method_v2::Request::CommitString { text } => {
                self.handle.with_instance(|instance| {
                    instance.pending.commit_string = Some(text);
                });
            }
            zwp_input_method_v2::Request::SetPreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                self.handle.with_instance(|instance| {
                    instance.pending.preedit_string = Some((text, cursor_begin, cursor_end));
                });
            }
            zwp_input_method_v2::Request::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                self.handle.with_instance(|instance| {
                    instance.pending.delete_surrounding_text = Some((before_length, after_length));
                });
            }
            zwp_input_method_v2::Request::Commit { serial } => {
                let mut text = PendingText::default();
                let mut current_serial = 0;
                let mut is_outdated = false;
                self.handle.with_input_method(|im| {
                    let grab_is_current = im.is_keyboard_grab_current();
                    if let Some(instance) = im.instance.as_mut() {
                        text = mem::take(&mut instance.pending);
                        current_serial = instance.serial;
                        is_outdated = instance.is_commit_outdated(serial, grab_is_current);
                    }
                });

                if is_outdated {
                    debug!("discarding input method commit for a text input that is not active anymore");
                    return;
                }

                if self.text_input_handle.has_compositor_text_input() {
                    let seat = self.keyboard_handle.get_seat(state);
                    let edit = TextInputEdit {
                        delete_surrounding_text: text.delete_surrounding_text,
                        commit_string: text.commit_string,
                        preedit: text
                            .preedit_string
                            .map(|(text, begin, end)| Preedit::new(text, begin, end)),
                    };
                    state.compositor_text_input_edited(&seat, edit);
                    return;
                }

                self.text_input_handle.with_active_text_input(|ti, _surface| {
                    if let Some((before_length, after_length)) = text.delete_surrounding_text {
                        ti.delete_surrounding_text(before_length, after_length);
                    }
                    if let Some(string) = text.commit_string.take() {
                        ti.commit_string(Some(string));
                    }
                    if let Some((string, begin, end)) = text.preedit_string.take() {
                        ti.preedit_string(Some(string), begin, end);
                    }
                });
                self.text_input_handle.done(serial != current_serial);
            }
            zwp_input_method_v2::Request::GetInputPopupSurface { id, surface } => {
                if compositor::give_role(&surface, INPUT_POPUP_SURFACE_ROLE).is_err()
                    && compositor::get_role(&surface) != Some(INPUT_POPUP_SURFACE_ROLE)
                {
                    // Protocol requires this raise an error, but doesn't define an error enum
                    seat.post_error(0u32, "Surface already has a role.");
                    return;
                }

                let for_compositor = self.text_input_handle.has_compositor_text_input();
                let parent = match self.text_input_handle.focus().filter(|_| !for_compositor) {
                    Some(parent) => {
                        let location = state.parent_geometry(&parent);
                        Some(PopupParent {
                            surface: parent,
                            location,
                        })
                    }
                    None => None,
                };
                let mut input_method = self.handle.inner.lock().unwrap();

                let instance = data_init.init(
                    id,
                    InputMethodPopupSurfaceUserData {
                        alive_tracker: AliveTracker::default(),
                    },
                );
                let popup_rect = Arc::new(Mutex::new(input_method.popup_handle.rectangle));
                let popup = PopupSurface::new(instance, surface, popup_rect, parent);
                input_method.popup_handle.surface = Some(popup.clone());
                if popup.get_parent().is_some() || for_compositor {
                    state.new_popup(popup);
                }
            }
            zwp_input_method_v2::Request::GrabKeyboard { keyboard } => {
                let input_method = self.handle.inner.lock().unwrap();
                self.keyboard_handle.set_grab(
                    state,
                    input_method.keyboard_grab.clone(),
                    SERIAL_COUNTER.next_serial(),
                );
                let instance = data_init.init(
                    keyboard,
                    InputMethodKeyboardUserData {
                        handle: input_method.keyboard_grab.clone(),
                        keyboard_handle: self.keyboard_handle.clone(),
                    },
                );
                let mut keyboard = input_method.keyboard_grab.inner.lock().unwrap();
                keyboard.grab = Some(instance.clone());
                keyboard.is_current = true;
                keyboard.text_input_handle = self.text_input_handle.clone();
                let guard = self.keyboard_handle.arc.internal.lock().unwrap();
                instance.repeat_info(guard.repeat_rate, guard.repeat_delay);
                let keymap_file = self.keyboard_handle.arc.keymap.lock().unwrap();
                let res = keymap_file.with_fd(false, |fd, size| {
                    instance.keymap(KeymapFormat::XkbV1, fd, size as u32);
                });

                if let Err(err) = res {
                    warn!(err = ?err, "Failed to send keymap to client");
                } else {
                    keyboard.keymap_id = Some(keymap_file.id());

                    // Modifiers can be latched when taking the grab, thus we must send them to keep
                    // them in sync.
                    let mods = guard.mods_state.serialized;
                    instance.modifiers(
                        SERIAL_COUNTER.next_serial().into(),
                        mods.depressed,
                        mods.latched,
                        mods.locked,
                        mods.layout_effective,
                    );
                }
            }
            zwp_input_method_v2::Request::Destroy => {
                // Nothing to do
            }
            _ => unreachable!(),
        }
    }

    fn destroyed(&self, state: &mut D, _client: ClientId, input_method: &ZwpInputMethodV2) {
        // Only the active instance leaving frees the seat.
        if self.handle.is_active_instance(input_method) {
            self.handle.inner.lock().unwrap().instance = None;
            self.text_input_handle.leave();

            if self.text_input_handle.has_compositor_text_input() {
                let popup = self.handle.inner.lock().unwrap().popup_handle.surface.take();
                if let Some(popup) = popup {
                    state.dismiss_popup(popup);
                }
                // Nobody will finish the text that it was composing.
                let seat = self.keyboard_handle.get_seat(state);
                state.compositor_text_input_edited(&seat, TextInputEdit::default());
            }
        }
    }
}
