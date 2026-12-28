//! Track retries per CRTC. A capable driver can still reject a particular modifier.
#[derive(Debug, Default)]
pub(super) struct AsyncFlip {
    retry_after: u8,
}

impl AsyncFlip {
    /// Returns the mode actually accepted by KMS. Retry the same frame without
    /// ASYNC before exposing a failure to the compositor's buffer bookkeeping.
    pub(super) fn submit<E>(
        &mut self,
        eligible: bool,
        mut flip: impl FnMut(bool) -> Result<(), E>,
    ) -> Result<bool, E> {
        if !eligible {
            self.retry_after = 0;
        } else if self.retry_after != 0 {
            self.retry_after -= 1;
        } else if flip(true).is_ok() {
            return Ok(true);
        } else {
            self.retry_after = 120;
        }
        flip(false).map(|()| false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_once() {
        let mut flips = AsyncFlip::default();
        let mut calls = vec![];
        assert_eq!(
            flips.submit(true, |mode| {
                calls.push(mode);
                Ok::<_, ()>(())
            }),
            Ok(true)
        );
        assert_eq!(calls, [true]);
    }

    #[test]
    fn reject_retry_and_recover() {
        let mut flips = AsyncFlip::default();
        let mut calls = vec![];
        assert_eq!(
            flips.submit(true, |mode| {
                calls.push(mode);
                if mode { Err(1) } else { Ok(()) }
            }),
            Ok(false)
        );
        assert_eq!(calls, [true, false]);
        for _ in 0..120 {
            assert_eq!(
                flips.submit(true, |mode| {
                    assert!(!mode);
                    Ok::<_, ()>(())
                }),
                Ok(false)
            );
        }
        assert_eq!(flips.submit(true, |_| Ok::<_, ()>(())), Ok(true));
    }

    #[test]
    fn report_last_error_and_reset_on_transition() {
        let mut flips = AsyncFlip::default();
        assert_eq!(flips.submit(true, |mode| Err(mode)), Err(false));
        assert_eq!(
            flips.submit(false, |mode| {
                assert!(!mode);
                Ok::<_, ()>(())
            }),
            Ok(false)
        );
        assert_eq!(flips.submit(true, |_| Ok::<_, ()>(())), Ok(true));
    }
}
