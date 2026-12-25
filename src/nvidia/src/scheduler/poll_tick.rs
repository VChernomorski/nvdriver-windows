//! When the completion poller may sleep instead of spin.

/// Largest granted clock tick (100 ns units, 1 ms) at which the completion poller sleeps one
/// tick instead of spinning while work is in flight.
pub const POLLER_FINE_TICK_MAX_100NS: u32 = 10_000;

/// True when the clock tick granted by `ExSetTimerResolution` (100 ns units, 0 = not granted) is
/// fine enough for the poller to sleep instead of spin. Spinning keeps one CPU core busy; a sleep
/// costs at most one tick of completion latency, which is only acceptable at 1 ms or less, not at
/// the default 15.6 ms.
#[inline]
pub const fn poller_can_sleep(granted_tick_100ns: u32) -> bool {
    granted_tick_100ns != 0 && granted_tick_100ns <= POLLER_FINE_TICK_MAX_100NS
}

/// After a completion or a submission, the poller keeps polling back to back for this long
/// (microseconds) before it sleeps a clock tick: dependent work often completes in bursts.
pub const POLLER_BUSY_WINDOW_US: i64 = 200;

/// True while `now` is within [`POLLER_BUSY_WINDOW_US`] after `last_progress` (performance
/// counter ticks at `freq` per second). False without a usable frequency or before any progress.
#[inline]
pub const fn in_busy_window(now: i64, last_progress: i64, freq: i64) -> bool {
    if freq <= 0 || last_progress <= 0 || now < last_progress {
        return false;
    }
    (now - last_progress) as i128 * 1_000_000 < POLLER_BUSY_WINDOW_US as i128 * freq as i128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_window_is_timed_with_the_performance_counter() {
        let f = 10_000_000; // 10 MHz QPC
        assert!(in_busy_window(1_000 + 1_999, 1_000, f)); // 199.9 us
        assert!(!in_busy_window(1_000 + 2_000, 1_000, f)); // 200 us
        assert!(!in_busy_window(1_000, 0, f)); // no progress yet
        assert!(!in_busy_window(500, 1_000, f)); // counter went backwards
        assert!(!in_busy_window(1_001, 1_000, 0)); // no frequency
    }

    #[test]
    fn poller_sleeps_only_with_a_fine_clock_tick() {
        assert!(poller_can_sleep(5_000)); // 0.5 ms, what the poller requests
        assert!(poller_can_sleep(POLLER_FINE_TICK_MAX_100NS)); // 1 ms
        assert!(!poller_can_sleep(POLLER_FINE_TICK_MAX_100NS + 1));
        assert!(!poller_can_sleep(156_250)); // default 15.625 ms tick
        assert!(!poller_can_sleep(0)); // not granted
    }
}
