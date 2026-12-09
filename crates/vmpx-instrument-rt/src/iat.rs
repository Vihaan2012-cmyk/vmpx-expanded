//! Import Address Table lookup/patch, shared by the in-process hooks (file sink,
//! net sink, data redirection). Walks a loaded module's import directory to find
//! the IAT slot for a `dll!func` import and rewrites it to a replacement pointer,
//! returning the original. IAT hooking modifies only the import table (writable
//! data), never code bytes, so a target's code CRC still passes.
#![cfg(windows)]

use crate::{MemoryAccess, RtError, imp::SelfProcess};

fn import_dir(base: u64) -> Option<(u64, usize)> {
    // Safety: base is a loaded module; header fields are read in-image.
    unsafe {
        let e_lfanew = u64::from(*((base + 0x3C) as *const u32));
        let nt = base + e_lfanew;
        if *(nt as *const u32) != 0x0000_4550 {
            return None; // "PE\0\0"
        }
        let import_rva = u64::from(*((nt + 0x90) as *const u32));
        let import_size = *((nt + 0x94) as *const u32) as usize;
        if import_rva == 0 {
            return None;
        }
        Some((base + import_rva, import_size))
    }
}

fn read_cstr(addr: u64) -> String {
    // Safety: addr points at a NUL-terminated ASCII name in the import table.
    unsafe {
        let mut len = 0usize;
        while *((addr + len as u64) as *const u8) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(addr as *const u8, len);
        String::from_utf8_lossy(slice).into_owned()
    }
}

/// Find the IAT slot (an 8-byte pointer cell) for `dll!func` in `base`'s import
/// table. Case-insensitive on the DLL name, ignoring a trailing `.dll`.
#[must_use]
pub fn find_iat_slot(base: u64, dll: &str, func: &str) -> Option<u64> {
    let (mut desc, _) = import_dir(base)?;
    // Safety: iterate IMAGE_IMPORT_DESCRIPTORs until the null terminator.
    unsafe {
        loop {
            let orig_thunk = u64::from(*((desc) as *const u32)); // OriginalFirstThunk
            let name_rva = u64::from(*((desc + 0x0C) as *const u32));
            let first_thunk = u64::from(*((desc + 0x10) as *const u32));
            if name_rva == 0 && first_thunk == 0 {
                break;
            }
            let dll_name = read_cstr(base + name_rva);
            if dll_name
                .trim_end_matches(".dll")
                .eq_ignore_ascii_case(dll.trim_end_matches(".dll"))
            {
                let int_base = if orig_thunk != 0 { base + orig_thunk } else { base + first_thunk };
                let iat_base = base + first_thunk;
                let mut i = 0u64;
                loop {
                    let int_entry = *((int_base + i * 8) as *const u64);
                    if int_entry == 0 {
                        break;
                    }
                    // Skip import-by-ordinal (high bit set).
                    if int_entry & (1 << 63) == 0 {
                        let by_name = base + (int_entry & 0xFFFF_FFFF);
                        let fname = read_cstr(by_name + 2); // skip hint (u16)
                        if fname == func {
                            return Some(iat_base + i * 8);
                        }
                    }
                    i += 1;
                }
            }
            desc += 20;
        }
    }
    None
}

/// Overwrite the pointer in IAT `slot` with `replacement`, returning the original
/// pointer value that was there.
///
/// # Errors
/// [`RtError`] if the slot cannot be written.
pub fn patch_slot(slot: u64, replacement: u64) -> Result<u64, RtError> {
    // Safety: slot is an 8-byte IAT entry in a loaded module's image.
    let original = unsafe { *(slot as *const u64) };
    SelfProcess.write(slot, &replacement.to_le_bytes())?;
    Ok(original)
}
