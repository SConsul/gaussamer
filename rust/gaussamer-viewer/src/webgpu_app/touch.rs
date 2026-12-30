use glam::Vec2;
use web_time::{Duration, Instant};
use winit::event::{Touch, TouchPhase};

const DOUBLE_TAP_INTERVAL: Duration = Duration::from_millis(400);
/// Maximum distance between the two taps, in logical pixels.
const DOUBLE_TAP_RADIUS: f32 = 40.0;
const TAP_DURATION: Duration = Duration::from_millis(250);
/// How far a finger may drift during a tap, in logical pixels.
const TAP_SLOP: f32 = 10.0;

/// Camera motion asked for by a touch event, in physical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum TouchAction {
    DoubleTap,
    Orbit {
        delta: Vec2,
    },
    /// The midpoint of two fingers moved, and their distance grew by `zoom`.
    Pinch {
        from: Vec2,
        to: Vec2,
        zoom: f32,
    },
}

struct Contact {
    id: u64,
    position: Vec2,
}

#[derive(Clone, Copy)]
struct Tap {
    at: Instant,
    position: Vec2,
}

/// Turns raw touch contacts into camera motion.
///
/// One finger orbits, two fingers pinch and pan, further fingers are ignored.
pub(super) struct TouchGesture {
    contacts: Vec<Contact>,
    /// The press that is still short and still enough to become a tap.
    pressed: Option<Tap>,
    previous_tap: Option<Tap>,
}

impl TouchGesture {
    pub(super) const fn new() -> Self {
        Self {
            contacts: Vec::new(),
            pressed: None,
            previous_tap: None,
        }
    }

    pub(super) fn on_touch(
        &mut self,
        touch: &Touch,
        now: Instant,
        scale_factor: f32,
    ) -> Option<TouchAction> {
        let position = Vec2::new(touch.location.x as f32, touch.location.y as f32);
        match touch.phase {
            TouchPhase::Started => {
                self.start(touch.id, position, now);
                None
            }
            TouchPhase::Moved => self.move_to(touch.id, position, scale_factor),
            TouchPhase::Ended => self.end(touch.id, now, scale_factor),
            TouchPhase::Cancelled => {
                self.contacts.retain(|contact| contact.id != touch.id);
                self.pressed = None;
                None
            }
        }
    }

    fn start(&mut self, id: u64, position: Vec2, now: Instant) {
        self.pressed = self
            .contacts
            .is_empty()
            .then_some(Tap { at: now, position });
        self.contacts.push(Contact { id, position });
    }

    fn move_to(&mut self, id: u64, position: Vec2, scale_factor: f32) -> Option<TouchAction> {
        // A contact that began on a widget was never tracked.
        let index = self.contacts.iter().position(|contact| contact.id == id)?;
        self.pressed = self
            .pressed
            .filter(|press| press.position.distance(position) <= TAP_SLOP * scale_factor);

        let pair_before = self.pair();
        let previous = std::mem::replace(&mut self.contacts[index].position, position);
        match (index, pair_before, self.pair()) {
            (0, None, None) => Some(TouchAction::Orbit {
                delta: position - previous,
            }),
            (0 | 1, Some(before), Some(after)) => Some(TouchAction::Pinch {
                from: before.center,
                to: after.center,
                zoom: after.spread / before.spread,
            }),
            (_third_finger, _before, _after) => None,
        }
    }

    fn end(&mut self, id: u64, now: Instant, scale_factor: f32) -> Option<TouchAction> {
        let index = self.contacts.iter().position(|contact| contact.id == id)?;
        self.contacts.remove(index);
        let tap = self
            .pressed
            .take()
            .filter(|press| now.duration_since(press.at) <= TAP_DURATION);
        let previous_tap = std::mem::replace(&mut self.previous_tap, tap)?;
        let tap = tap?;
        let is_double = tap.at.duration_since(previous_tap.at) <= DOUBLE_TAP_INTERVAL
            && tap.position.distance(previous_tap.position) <= DOUBLE_TAP_RADIUS * scale_factor;
        is_double.then(|| {
            self.previous_tap = None;
            TouchAction::DoubleTap
        })
    }

    fn pair(&self) -> Option<Pair> {
        let [first, second, ..] = self.contacts.as_slice() else {
            return None;
        };
        Some(Pair {
            center: first.position.midpoint(second.position),
            // Two contacts can report the same pixel, and `zoom` divides by this.
            spread: first.position.distance(second.position).max(1.0),
        })
    }
}

struct Pair {
    center: Vec2,
    spread: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalPosition;
    use winit::event::DeviceId;

    struct Fingers {
        gesture: TouchGesture,
        start: Instant,
    }

    impl Fingers {
        fn new() -> Self {
            Self {
                gesture: TouchGesture::new(),
                start: Instant::now(),
            }
        }

        fn send(
            &mut self,
            ms: u64,
            id: u64,
            phase: TouchPhase,
            at: [f64; 2],
        ) -> Option<TouchAction> {
            let touch = Touch {
                device_id: DeviceId::dummy(),
                phase,
                location: PhysicalPosition::new(at[0], at[1]),
                force: None,
                id,
            };
            self.gesture
                .on_touch(&touch, self.start + Duration::from_millis(ms), 1.0)
        }

        fn tap(&mut self, ms: u64, at: [f64; 2]) -> Option<TouchAction> {
            assert_eq!(self.send(ms, 0, TouchPhase::Started, at), None);
            self.send(ms + 50, 0, TouchPhase::Ended, at)
        }
    }

    #[test]
    fn one_finger_orbits() {
        let mut fingers = Fingers::new();
        fingers.send(0, 0, TouchPhase::Started, [10.0, 10.0]);
        assert_eq!(
            fingers.send(10, 0, TouchPhase::Moved, [15.0, 7.0]),
            Some(TouchAction::Orbit {
                delta: Vec2::new(5.0, -3.0)
            })
        );
    }

    #[test]
    fn spreading_two_fingers_zooms_in() {
        let mut fingers = Fingers::new();
        fingers.send(0, 0, TouchPhase::Started, [100.0, 0.0]);
        fingers.send(5, 1, TouchPhase::Started, [200.0, 0.0]);
        assert_eq!(
            fingers.send(10, 1, TouchPhase::Moved, [300.0, 0.0]),
            Some(TouchAction::Pinch {
                from: Vec2::new(150.0, 0.0),
                to: Vec2::new(200.0, 0.0),
                zoom: 2.0
            })
        );
    }

    #[test]
    fn remaining_finger_orbits_without_a_jump() {
        let mut fingers = Fingers::new();
        fingers.send(0, 0, TouchPhase::Started, [100.0, 0.0]);
        fingers.send(5, 1, TouchPhase::Started, [200.0, 0.0]);
        fingers.send(10, 0, TouchPhase::Ended, [100.0, 0.0]);
        assert_eq!(
            fingers.send(15, 1, TouchPhase::Moved, [201.0, 0.0]),
            Some(TouchAction::Orbit {
                delta: Vec2::new(1.0, 0.0)
            })
        );
    }

    #[test]
    fn third_finger_is_ignored() {
        let mut fingers = Fingers::new();
        for id in 0..3 {
            fingers.send(0, id, TouchPhase::Started, [id as f64 * 100.0, 0.0]);
        }
        assert_eq!(fingers.send(10, 2, TouchPhase::Moved, [900.0, 0.0]), None);
    }

    #[test]
    fn untracked_contact_is_ignored() {
        let mut fingers = Fingers::new();
        assert_eq!(fingers.send(0, 7, TouchPhase::Moved, [1.0, 1.0]), None);
        assert_eq!(fingers.send(1, 7, TouchPhase::Ended, [1.0, 1.0]), None);
    }

    #[test]
    fn two_quick_taps_are_a_double_tap() {
        let mut fingers = Fingers::new();
        assert_eq!(fingers.tap(0, [50.0, 50.0]), None);
        assert_eq!(fingers.tap(200, [55.0, 50.0]), Some(TouchAction::DoubleTap));
        assert_eq!(fingers.tap(400, [50.0, 50.0]), None);
    }

    #[test]
    fn slow_or_distant_taps_are_separate() {
        let mut fingers = Fingers::new();
        assert_eq!(fingers.tap(0, [50.0, 50.0]), None);
        assert_eq!(fingers.tap(500, [50.0, 50.0]), None);
        assert_eq!(fingers.tap(700, [200.0, 50.0]), None);
    }

    #[test]
    fn swipes_and_pinches_are_not_taps() {
        let mut fingers = Fingers::new();
        fingers.tap(0, [50.0, 50.0]);
        fingers.send(100, 0, TouchPhase::Started, [50.0, 50.0]);
        fingers.send(120, 0, TouchPhase::Moved, [80.0, 50.0]);
        fingers.send(130, 0, TouchPhase::Moved, [50.0, 50.0]);
        assert_eq!(fingers.send(140, 0, TouchPhase::Ended, [50.0, 50.0]), None);

        fingers.tap(1000, [50.0, 50.0]);
        fingers.send(1100, 0, TouchPhase::Started, [50.0, 50.0]);
        fingers.send(1110, 1, TouchPhase::Started, [60.0, 50.0]);
        assert_eq!(fingers.send(1120, 0, TouchPhase::Ended, [50.0, 50.0]), None);
        assert_eq!(fingers.send(1130, 1, TouchPhase::Ended, [60.0, 50.0]), None);
    }
}
