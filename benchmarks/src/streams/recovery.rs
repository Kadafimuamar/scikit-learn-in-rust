//! Restore a learner, never a missed observation. The first process may
//! have stopped before writing its manifest, so mark the origin estimate.
use super::{FEEDS, Feed, Manifest, Poll, Restart, Track, replay};
use anyhow::{Context, Result, ensure};

#[derive(Default)]
pub(super) struct Session {
    pub tracks: [Track; FEEDS.len()],
    pub prefix: Vec<u8>,
    pub resumed: Option<Restart>,
    pub origin: Option<i64>,
}

fn origin(polls: &[Poll]) -> Result<i64> {
    let first = polls.first().context("empty recording")?;
    ensure!(
        first.minute == 0 && first.feed == Feed::Weather && first.fetch_us <= 60_000_000,
        "cannot recover schedule origin"
    );
    let ms = first.received_ms - (first.fetch_us / 1000) as i64;
    ensure!(
        (1_500_000_000_000..4_102_444_800_000).contains(&ms),
        "invalid schedule origin"
    );
    Ok(ms)
}

fn last_clock(poll: &Poll) -> i64 {
    poll.forecast.map_or(poll.received_ms, |f| f.issued_ms)
}

pub(super) fn restore(input: replay::Snapshot, minutes: u32, now: i64) -> Result<Session> {
    ensure!(
        input.manifest.is_none() && input.minutes < minutes,
        "need an earlier preview"
    );
    let start = origin(&input.polls)?;
    ensure!(input.events.ends_with(b"\n"), "incomplete last record");
    ensure!(
        last_clock(input.polls.last().unwrap()) <= now
            && now <= start + i64::from(minutes - 1) * 60_000 + 30_000,
        "outside original capture window"
    );
    let mut tracks = FEEDS.map(|_| Track::default());
    for (track, feed) in tracks.iter_mut().zip(FEEDS) {
        for p in input.polls.iter().filter(|p| p.feed == feed) {
            track.observe(feed, p.reading, p.received_ms, || {
                Ok(p.forecast.context("missing forecast")?.issued_ms)
            })?;
        }
    }
    Ok(Session {
        tracks,
        prefix: input.events,
        origin: Some(start),
        resumed: Some(Restart {
            through_minute: input.minutes - 1,
            prefix_polls: input.polls.len(),
            prefix_sha256: input.hash,
            resumed_ms: now,
            start_estimated_from_first_fetch: true,
        }),
    })
}

/// Check both sides of the join, including rejected polls. A digest of
/// the whole log alone cannot establish where the original run stopped.
pub(super) fn check(meta: &Manifest, polls: &[Poll], bytes: &[u8]) -> Result<()> {
    let Some(restart) = &meta.resumed else {
        return Ok(());
    };
    let n = restart.prefix_polls;
    ensure!(
        n > 0
            && n <= polls.len()
            && restart.start_estimated_from_first_fetch
            && meta.start_ms == origin(polls)?
            && restart.through_minute < meta.minutes - 1
            && polls[n - 1].minute == restart.through_minute
            && polls[n - 1].feed == Feed::Bikes
            && last_clock(&polls[n - 1]) <= restart.resumed_ms
            && restart.resumed_ms <= meta.end_ms
            && polls.get(n).is_none_or(
                |p| p.minute > restart.through_minute && p.received_ms >= restart.resumed_ms
            ),
        "invalid capture restart boundary"
    );
    let end: usize = bytes
        .split_inclusive(|&c| c == b'\n')
        .take(n)
        .map(<[u8]>::len)
        .sum();
    ensure!(
        bytes[..end].ends_with(b"\n") && restart.prefix_sha256 == replay::digest(&bytes[..end]),
        "restart prefix SHA-256 mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::{verify, write_new};
    use std::fs;

    #[test]
    fn continue_the_fixture_with_unanswered_questions_and_original_issue_clocks() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let data = include_bytes!("../../fixtures/streams.jsonl");
        let polls = replay::parse(data, 1, i64::MAX, 54, 126)?;
        let n = polls.partition_point(|p| p.minute <= 33);
        let boundary: usize = data
            .split_inclusive(|&b| b == b'\n')
            .take(n)
            .map(<[u8]>::len)
            .sum();
        // A crash during a later write must not leave a partial question.
        fs::write(tmp.path().join("events.jsonl"), &data[..boundary + 12])?;
        let saved = tmp.path().join("snapshot");
        verify::preview(tmp.path(), None, 1000, &saved)?;
        assert!(!saved.join("windows.jsonl").exists());
        let input = || replay::Snapshot::open(&saved);
        let now = last_clock(&polls[n - 1]) + 1000;
        assert!(restore(input()?, 34, now).is_err());
        assert!(restore(input()?, 54, now - 2000).is_err());
        assert!(restore(input()?, 54, now + 54 * 60_000).is_err());
        let mut session = restore(input()?, 54, now)?;
        assert_eq!(session.prefix, data[..boundary]);
        for (track, feed) in session.tracks.iter_mut().zip(FEEDS) {
            for p in polls[n..].iter().filter(|p| p.feed == feed) {
                let step = track.observe(feed, p.reading, p.received_ms, || {
                    Ok(p.forecast.unwrap().issued_ms)
                })?;
                assert_eq!(step.forecast.is_some(), p.forecast.is_some());
                if let Some(f) = step.forecast {
                    let original = p.forecast.unwrap();
                    assert!((f.online - original.online).abs() < 1e-9);
                    assert_eq!(f.update_ns.is_some(), original.update_ns.is_some());
                    match (f.frozen, original.frozen) {
                        (Some(x), Some(y)) => assert!((x - y).abs() < 1e-9),
                        (None, None) => (),
                        _ => panic!("wrong warm-up boundary"),
                    }
                }
            }
        }
        let mut meta = Manifest {
            version: 1,
            system: "test".into(),
            minutes: 54,
            polls: polls.len(),
            start_ms: session.origin.unwrap(),
            end_ms: last_clock(polls.last().unwrap()),
            resumed: session.resumed,
            sha256: replay::digest(data),
        };
        fs::write(tmp.path().join("events.jsonl"), data)?;
        write_new(&tmp.path().join("manifest.json"), &meta)?;
        let complete = replay::Snapshot::complete(tmp.path())?;
        assert_eq!(complete.reports[1].scored, 23);
        assert!(restore(complete, 60, now).is_err());
        let r = meta.resumed.as_mut().unwrap();
        r.resumed_ms = polls[n].received_ms + 1;
        assert!(check(&meta, &polls, data).is_err());
        meta.resumed.as_mut().unwrap().resumed_ms = now;
        meta.resumed.as_mut().unwrap().prefix_polls -= 1;
        assert!(check(&meta, &polls, data).is_err());
        let r = meta.resumed.as_mut().unwrap();
        r.prefix_polls = n;
        r.prefix_sha256 = meta.sha256.clone();
        assert!(check(&meta, &polls, data).is_err());
        Ok(())
    }
}
