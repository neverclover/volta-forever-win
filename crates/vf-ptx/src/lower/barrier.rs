//! Shared CTA barriers with a fixed number of arrivals per phase.

use std::fmt::Write as _;

use super::Unsupported;
use super::body::Body;
use super::types::{integer, place_of};
use crate::scan;

impl Body<'_> {
    pub(super) fn cta_barrier(
        &mut self,
        guard: &str,
        words: &[&str],
        operands: &[&str],
        followed: bool,
    ) -> Result<(), Unsupported> {
        let error = |why: &str| Unsupported(format!("{}: {why}", words.join(".")));
        // For an initialized barrier with count N, the low word counts arrivals modulo 2N.
        // Progress in [0,N) is phase 0, progress in [N,2N) phase 1. The high word holds N
        // (updated atomically via 64-bit CAS on `arrive_drop`).
        let high_word = |address: &str| {
            let (base, offset) = place_of(address)?;
            Some(format!("[{base}+{}]", offset.checked_add(4)?))
        };
        let bad = || error("operands not recognised");
        let source = |s: &str| scan::register(s).is_some() || integer(s).is_some();
        fn parse_arrive_ops<'a>(ops: &[&'a str]) -> Option<(Option<&'a str>, &'a str, Option<&'a str>)> {
            let source = |s: &str| scan::register(s).is_some() || integer(s).is_some();
            let state_dest = |s: &str| s == "_" || scan::register(s).is_some();
            match ops {
                &[address] if place_of(address).is_some() => Some((None, address, None)),
                &[address, count] if place_of(address).is_some() && source(count) => Some((None, address, Some(count))),
                &[state, address] if state_dest(state) && place_of(address).is_some() => {
                    Some((Some(state), address, None))
                }
                &[state, address, count] if state_dest(state) && place_of(address).is_some() && source(count) => {
                    Some((Some(state), address, Some(count)))
                }
                _ => None,
            }
        }
        match words {
            ["mbarrier", "init", "shared" | "shared::cta", "b64"] => {
                let &[address, count] = operands else { return Err(bad()) };
                let high = high_word(address).filter(|_| source(count)).ok_or_else(bad)?;
                emit!(self, "{guard}st.shared.u32 {high}, {count};");
                emit!(self, "{guard}st.shared.u32 {address}, 0;");
            }
            [
                "cp",
                "async",
                "mbarrier",
                "arrive",
                "noinc",
                "shared" | "shared::cta",
                "b64",
            ] => {
                let &[address] = operands else { return Err(bad()) };
                let high = high_word(address).ok_or_else(bad)?;
                let [count, limit, old] = self.fresh_n();
                emit!(self, "{guard}ld.shared.u32 {count}, {high};");
                emit!(self, "{guard}mad.lo.u32 {limit}, {count}, 2, -1;");
                // A noinc arrive accounts for one arrival after this thread's copies, which
                // Volta lowering already made synchronous.
                emit!(
                    self,
                    "{guard}atom.acq_rel.cta.shared.inc.u32 {old}, {address}, {limit};"
                );
            }
            ["mbarrier", "arrive", mid @ .., "shared" | "shared::cta", "b64"]
                if mid
                    .iter()
                    .all(|q| matches!(*q, "noComplete" | "relaxed" | "release" | "cta")) =>
            {
                let (state, address, count_arg) = parse_arrive_ops(operands).ok_or_else(bad)?;
                let high = high_word(address).ok_or_else(bad)?;
                if count_arg.is_none_or(|c| integer(c) == Some(1)) {
                    let [count, limit, old] = self.fresh_n();
                    emit!(self, "{guard}ld.shared.u32 {count}, {high};");
                    emit!(self, "{guard}mad.lo.u32 {limit}, {count}, 2, -1;");
                    emit!(
                        self,
                        "{guard}atom.acq_rel.cta.shared.inc.u32 {old}, {address}, {limit};"
                    );
                    if let Some(state) = state.filter(|s| *s != "_") {
                        self.written(state);
                        emit!(self, "{guard}mov.b64 {state}, {{{old}, {count}}};");
                    }
                } else {
                    let delta = count_arg.unwrap();
                    let n = self.atomic_loops;
                    self.atomic_loops += 1;
                    self.scratch_predicate = true;
                    let predicate = guard.trim().strip_prefix('@');
                    if let Some(predicate) = predicate {
                        let inverse = match predicate.strip_prefix('!') {
                            Some(plain) => format!("@{plain}"),
                            None => format!("@!{predicate}"),
                        };
                        emit!(self, "{inverse} bra $vf_as{n};");
                    }
                    let [count, lim2, seen, next, wrapped, now]: [String; 6] = self.fresh_n();
                    emit!(self, "ld.shared.u32 {count}, {high};");
                    emit!(self, "shl.b32 {lim2}, {count}, 1;");
                    emit!(self, "ld.shared.u32 {seen}, {address};");
                    let _ = write!(self.out, "\n$vf_at{n}:");
                    emit!(self, "add.u32 {next}, {seen}, {delta};");
                    emit!(self, "sub.u32 {wrapped}, {next}, {lim2};");
                    emit!(self, "setp.ge.u32 %vf_n, {next}, {lim2};");
                    emit!(self, "selp.u32 {next}, {wrapped}, {next}, %vf_n;");
                    emit!(self, "atom.acq_rel.cta.shared.cas.b32 {now}, {address}, {seen}, {next};");
                    emit!(self, "setp.ne.b32 %vf_n, {now}, {seen};");
                    emit!(self, "mov.b32 {seen}, {now};");
                    emit!(self, "@%vf_n bra $vf_at{n};");
                    if let Some(state) = state.filter(|s| *s != "_") {
                        self.written(state);
                        emit!(self, "mov.b64 {state}, {{{now}, {count}}};");
                    }
                    if predicate.is_some() {
                        let _ = write!(self.out, "\n$vf_as{n}:");
                        self.shuffles = 0;
                        self.nothing(followed);
                    }
                }
            }
            ["mbarrier", "arrive_drop", mid @ .., "shared" | "shared::cta", "b64"]
                if mid
                    .iter()
                    .all(|q| matches!(*q, "noComplete" | "relaxed" | "release" | "cta")) =>
            {
                let (state, address, count_arg) = parse_arrive_ops(operands).ok_or_else(bad)?;
                let drop = count_arg.unwrap_or("1");
                let n = self.atomic_loops;
                self.atomic_loops += 1;
                self.scratch_predicate = true;
                let predicate = guard.trim().strip_prefix('@');
                if let Some(predicate) = predicate {
                    let inverse = match predicate.strip_prefix('!') {
                        Some(plain) => format!("@{plain}"),
                        None => format!("@!{predicate}"),
                    };
                    emit!(self, "{inverse} bra $vf_as{n};");
                }
                // Update both progress (low u32) and expected count (high u32) atomically via
                // 64-bit shared CAS:
                // - Phase 0 (prog < cnt): new_cnt = cnt - drop, new_prog = prog (if prog == new_cnt,
                //   phase 0 just completed and prog >= new_cnt puts it at phase 1, 0 arrivals).
                // - Phase 1 (prog >= cnt): new_cnt = cnt - drop, new_prog = prog - drop (wrapping
                //   to 0 when new_prog >= 2 * new_cnt, completing phase 1).
                let [seen, next, now] = [self.fresh_wide(), self.fresh_wide(), self.fresh_wide()];
                let [prog, cnt, new_cnt, p1, lim, new_prog]: [String; 6] = self.fresh_n();
                emit!(self, "ld.shared.b64 {seen}, {address};");
                let _ = write!(self.out, "\n$vf_at{n}:");
                emit!(self, "mov.b64 {{{prog}, {cnt}}}, {seen};");
                emit!(self, "sub.u32 {new_cnt}, {cnt}, {drop};");
                emit!(self, "sub.u32 {p1}, {prog}, {drop};");
                emit!(self, "shl.b32 {lim}, {new_cnt}, 1;");
                emit!(self, "setp.ge.u32 %vf_n, {p1}, {lim};");
                emit!(self, "selp.u32 {p1}, 0, {p1}, %vf_n;");
                emit!(self, "setp.lt.u32 %vf_n, {prog}, {cnt};");
                emit!(self, "selp.u32 {new_prog}, {prog}, {p1}, %vf_n;");
                emit!(self, "mov.b64 {next}, {{{new_prog}, {new_cnt}}};");
                emit!(self, "atom.acq_rel.cta.shared.cas.b64 {now}, {address}, {seen}, {next};");
                emit!(self, "setp.ne.b64 %vf_n, {now}, {seen};");
                emit!(self, "mov.b64 {seen}, {now};");
                emit!(self, "@%vf_n bra $vf_at{n};");
                if let Some(state) = state.filter(|s| *s != "_") {
                    self.written(state);
                    emit!(self, "mov.b64 {state}, {now};");
                }
                if predicate.is_some() {
                    let _ = write!(self.out, "\n$vf_as{n}:");
                    self.shuffles = 0;
                    self.nothing(followed);
                }
            }
            ["mbarrier", "expect_tx", mid @ .., "shared" | "shared::cta", "b64"]
                if mid.iter().all(|q| matches!(*q, "relaxed" | "release" | "cta")) =>
            {
                let &[address, tx_count] = operands else { return Err(bad()) };
                let _ = high_word(address).filter(|_| source(tx_count)).ok_or_else(bad)?;
                // Volta has no asynchronous bulk transaction engine (cp.async is already lowered
                // synchronously), so expect_tx completes immediately; preserve release ordering if
                // requested.
                if mid.contains(&"release") {
                    emit!(self, "{guard}fence.acq_rel.cta;");
                } else {
                    self.nothing(followed);
                }
            }
            [
                "mbarrier",
                op @ ("test_wait" | "try_wait"),
                mid @ ..,
                "shared" | "shared::cta",
                "b64",
            ] if mid.contains(&"parity")
                && mid
                    .iter()
                    .all(|q| matches!(*q, "parity" | "acquire" | "relaxed" | "cta")) =>
            {
                let (ready, address, parity) = match (*op, operands) {
                    (_, &[ready, address, parity]) => (ready, address, parity),
                    ("try_wait", &[ready, address, parity, hint]) if source(hint) => (ready, address, parity),
                    _ => return Err(bad()),
                };
                let high = high_word(address)
                    .filter(|_| scan::register(ready).is_some() && source(parity))
                    .ok_or_else(bad)?;
                let [count, progress, phase] = self.fresh_n();
                self.written(ready);
                emit!(self, "{guard}ld.shared.u32 {count}, {high};");
                emit!(self, "{guard}ld.acquire.cta.shared.u32 {progress}, {address};");
                emit!(self, "{guard}set.ge.u32.u32 {phase}, {progress}, {count};");
                emit!(self, "{guard}neg.s32 {phase}, {phase};");
                emit!(self, "{guard}setp.ne.u32 {ready}, {phase}, {parity};");
            }
            _ => return Err(error("no Volta sequence for this form")),
        }
        Ok(())
    }
}
