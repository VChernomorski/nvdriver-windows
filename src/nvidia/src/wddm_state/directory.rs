//! External paging directories. VidMm supplies a PD2 for this profile.
//! The CE consumes the installed PD4. Keep that distinction through
//! publication, process lookup and the last command using a directory.

use super::{Aperture, Architecture, WddmState, GP_HEADER_BYTES, PAGING_NODE};
use crate::paging::table::{ChannelFlush, Flush, Root, Tracking};

/// Evidence from a scheduled channel on a bound coherent VA space.
/// The control input to SET_PAGE_DIRECTORY encodes coherent as 1.
/// RAMIN and MEM_OP_C encode it as 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Installed {
    pd2: u64,
    slot: usize,
    pd4: u64,
    tracking: u64,
}

impl Installed {
    /// Call only after a successful RM bind and channel setup. Require
    /// agreement with the actual device-visible instance at +200h.
    pub fn coherent(pd2: u64, slot: usize, pd4: u64, instance: u64, tracking: u64) -> Option<Self> {
        if slot >= 64
            || pd2 == 0
            || pd2 & 4095 != 0
            || pd4 == 0
            || pd4 == pd2
            || pd4 >> 59 != 0
            || instance & !4095 != pd4
            || instance & 3 != 2
            || tracking == 0
            || tracking & 4095 != 0
            || tracking >> 40 != 0
        {
            return None;
        }
        Some(Self {
            pd2,
            slot,
            pd4,
            tracking,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    installed: Installed,
    channel: Tracking,
}

impl WddmState {
    /// A repeated SetRoot for the same live channel must not reset its
    /// semaphore token. A different channel requires a new publication.
    pub fn publish_installed(&mut self, context: u32, installed: Installed) -> bool {
        let Some(c) = self
            .contexts
            .iter_mut()
            .find(|c| c.in_use && c.handle == context)
        else {
            return false;
        };
        if c.root_pa != installed.pd2 || c.private_pde == 0 {
            return false;
        }
        if let Some(binding) = c.directory {
            return binding.installed == installed;
        }
        c.directory = Some(Binding {
            installed,
            channel: Tracking {
                base: installed.tracking,
                rows: (GP_HEADER_BYTES / 32) as u32,
                next: 0,
            },
        });
        true
    }

    // The target of FlushTlb is Q+38. The system context at Q+128 owns
    // the tracking header, never the target by implication. An external
    // directory is usable only while the exact process still owns it.
    fn target_directory(&self, token: usize) -> Option<Installed> {
        let process = self.process_owner(token)?;
        let space = self
            .processes
            .iter()
            .find(|p| p.in_use && p.process_handle == process)?;
        if space.arch != Architecture::Blackwell
            || space.root_aperture != Aperture::SystemCoherent
            || space.root_pdb_pa == 0
        {
            return None;
        }
        let mut target: Option<Installed> = None;
        for c in &self.contexts {
            if !c.in_use || c.root_pa == 0 || self.device_owner(c.device_handle) != Some(process) {
                continue;
            }
            if c.root_pa != space.root_pdb_pa {
                return None;
            }
            let Some(binding) = c.directory else { continue };
            let d = binding.installed;
            if d.pd2 != c.root_pa
                || target.is_some_and(|old| old.slot != d.slot || old.pd4 != d.pd4)
            {
                return None;
            }
            target = Some(d);
        }
        target
    }

    /// 141995cc0 and 141996e70. Native GB202 single-member channel,
    /// caps 66/69/80. The installed external root is not an ordinary
    /// process 1809 result and uses its own backing and aperture.
    #[inline(never)]
    pub fn channel_flush(
        &mut self,
        system: u32,
        token: usize,
        start: u64,
        end: u64,
    ) -> Option<ChannelFlush<'_>> {
        let target = self.target_directory(token)?;
        if self.system_context() != Some(system) {
            return None;
        }
        let c = self.contexts.iter_mut().find(|c| {
            c.in_use && c.handle == system && c.system && c.node_ordinal == PAGING_NODE
        })?;
        let b = c.directory.as_mut()?;
        if c.root_pa != b.installed.pd2 {
            return None;
        }
        Some(ChannelFlush {
            // A submitted operation references both the command buffer
            // mapping and the target PDB even when their owners differ.
            directories: (1u64 << target.slot) | (1u64 << b.installed.slot),
            flush: Flush {
                generation: 0x1b0,
                extended: true,
                invalidate_flag: true,
                root: Some(Root {
                    address: target.pd4,
                    aperture: 2,
                }),
                start,
                end,
                channel: &mut b.channel,
            },
        })
    }

    /// `FlushTlb` for a root that no live context references: none of
    /// our channels can have walked it, so there is no GPU TLB state to
    /// invalidate. Windows issues these at boot, before the process has
    /// a context with a bound directory. A root that some context still
    /// uses is never treated this way.
    pub fn flush_root_unbound(&self, root: u64) -> bool {
        root != 0
            && !self.contexts.iter().any(|c| {
                c.in_use
                    && (c.root_pa == root || c.directory.is_some_and(|b| b.installed.pd2 == root))
            })
    }

    /// Diagnostic for a `channel_flush` miss, in check order:
    /// 1 unknown process, 2 no VA space, 3 VA space not a Blackwell
    /// coherent root, 4 contexts disagree on the directory, 5 no context
    /// of the process has an installed directory, 6 no system context
    /// or a different one, 7 no system paging context, 8 paging context
    /// without a directory, 9 paging context root changed, 0 no miss.
    pub fn flush_miss(&self, system: u32, token: usize) -> u32 {
        let Some(process) = self.process_owner(token) else {
            return 1;
        };
        let Some(space) = self
            .processes
            .iter()
            .find(|p| p.in_use && p.process_handle == process)
        else {
            return 2;
        };
        if space.arch != Architecture::Blackwell
            || space.root_aperture != Aperture::SystemCoherent
            || space.root_pdb_pa == 0
        {
            return 3;
        }
        if self.target_directory(token).is_none() {
            let bound = self.contexts.iter().any(|c| {
                c.in_use
                    && c.root_pa == space.root_pdb_pa
                    && c.directory.is_some()
                    && self.device_owner(c.device_handle) == Some(process)
            });
            return if bound { 4 } else { 5 };
        }
        if self.system_context() != Some(system) {
            return 6;
        }
        let Some(c) = self
            .contexts
            .iter()
            .find(|c| c.in_use && c.handle == system && c.system && c.node_ordinal == PAGING_NODE)
        else {
            return 7;
        };
        let Some(b) = c.directory else {
            return 8;
        };
        if c.root_pa != b.installed.pd2 {
            return 9;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_root_unbound_only_for_roots_no_context_uses() {
        let mut s = WddmState::new();
        assert!(!s.flush_root_unbound(0));
        assert!(s.flush_root_unbound(0x20000));
        let device = s.create_device(0).unwrap();
        let context = s.create_context(device, PAGING_NODE, 1).unwrap();
        assert!(s.flush_root_unbound(0x20000));
        s.publish_context_root(context, 0x20000, 0x3000_0003)
            .unwrap();
        assert!(!s.flush_root_unbound(0x20000));
        assert!(s.flush_root_unbound(0x21000));
        s.withdraw_context_root(context);
        assert!(s.flush_root_unbound(0x20000));
    }

    #[test]
    fn flush_miss_reports_an_unknown_process_first() {
        let s = WddmState::new();
        assert_eq!(s.flush_miss(1, 0), 1);
        assert_eq!(s.flush_miss(1, 0x1234), 1);
    }
}
