//! Method 7 — data substitution.
//!
//! [`FileResolver`] is the decision core: given a path the target opens, it
//! returns the replacement path (file redirect / plaintext system) or synthetic
//! bytes (virtual file). It is pure and fully tested. Delivery is an in-process
//! IAT hook on `kernel32!CreateFileW` that consults a global resolver and swaps
//! the path before calling the original; that half is Windows-only and runs
//! after injection.

use vmpx_instrument_config::schema::DataSection;

/// What to serve for a requested path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// Open this replacement path instead.
    Redirect(String),
    /// Serve these bytes (virtual file).
    Virtual(Vec<u8>),
}

#[derive(Debug, Clone)]
struct Rule {
    pattern: String,
    replacement: String,
}

/// Resolves target file opens against the configured redirect / plaintext /
/// virtual-file tables.
#[derive(Debug, Clone, Default)]
pub struct FileResolver {
    rules: Vec<Rule>,
    virtual_files: Vec<(String, Vec<u8>)>,
}

fn norm(p: &str) -> String {
    p.replace('\\', "/").to_ascii_lowercase()
}

/// Match `pattern` (optionally containing a single `*`) against `path`,
/// returning the captured `*` segment (empty string for a non-wildcard match).
fn match_pattern(pattern: &str, path: &str) -> Option<String> {
    let np = norm(path);
    let pat = norm(pattern);
    if let Some(star) = pat.find('*') {
        let pre = &pat[..star];
        let post = &pat[star + 1..];
        let i = np.find(pre)?;
        let after = &np[i + pre.len()..];
        if !after.ends_with(post) {
            return None;
        }
        Some(after[..after.len() - post.len()].to_owned())
    } else if np.ends_with(&pat) {
        Some(String::new())
    } else {
        None
    }
}

fn build_replacement(replacement: &str, captured: &str) -> String {
    if replacement.contains('*') {
        replacement.replacen('*', captured, 1)
    } else {
        replacement.to_owned()
    }
}

impl FileResolver {
    /// Build from a `data:` section: file redirects and plaintext systems become
    /// path rules (redirects take precedence), virtual files serve bytes.
    #[must_use]
    pub fn from_section(section: &DataSection) -> Self {
        let mut rules = Vec::new();
        for r in &section.redirects {
            rules.push(Rule {
                pattern: r.original.clone(),
                replacement: r.replacement.clone(),
            });
        }
        for p in &section.plaintext_systems {
            rules.push(Rule {
                pattern: p.original.clone(),
                replacement: p.plaintext.clone(),
            });
        }
        let virtual_files = section
            .virtual_files
            .iter()
            .map(|v| (v.path.clone(), v.content.iter().map(|&b| b as u8).collect()))
            .collect();
        FileResolver {
            rules,
            virtual_files,
        }
    }

    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.rules.len() + self.virtual_files.len()
    }

    /// Resolve a requested path. Virtual files win, then the first matching rule.
    #[must_use]
    pub fn resolve(&self, requested: &str) -> Option<Resolution> {
        for (vp, bytes) in &self.virtual_files {
            if match_pattern(vp, requested).is_some() {
                return Some(Resolution::Virtual(bytes.clone()));
            }
        }
        for rule in &self.rules {
            if let Some(cap) = match_pattern(&rule.pattern, requested) {
                return Some(Resolution::Redirect(build_replacement(&rule.replacement, &cap)));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(yaml: &str) -> DataSection {
        let cfg = vmpx_instrument_config::parse(yaml).unwrap();
        cfg.data.unwrap()
    }

    #[test]
    fn exact_redirect() {
        let s = section(
            "data:\n  redirects:\n    - { original: \"data/encrypted.dat\", replacement: \"mods/plaintext.dat\" }",
        );
        let r = FileResolver::from_section(&s);
        assert_eq!(
            r.resolve("C:\\game\\data\\encrypted.dat"),
            Some(Resolution::Redirect("mods/plaintext.dat".to_owned()))
        );
        assert_eq!(r.resolve("data/other.dat"), None);
    }

    #[test]
    fn wildcard_capture_and_substitute() {
        let s = section(
            "data:\n  redirects:\n    - { original: \"textures/*.dds\", replacement: \"mods/textures/*.dds\" }",
        );
        let r = FileResolver::from_section(&s);
        assert_eq!(
            r.resolve("game/textures/panel.dds"),
            Some(Resolution::Redirect("mods/textures/panel.dds".to_owned()))
        );
    }

    #[test]
    fn directory_tree_wildcard() {
        let s = section(
            "data:\n  plaintext_systems:\n    - { original: \"data/encrypted/*\", plaintext: \"plaintext/data/*\" }",
        );
        let r = FileResolver::from_section(&s);
        assert_eq!(
            r.resolve("data/encrypted/sub/config.enc"),
            Some(Resolution::Redirect("plaintext/data/sub/config.enc".to_owned()))
        );
    }

    #[test]
    fn virtual_file_wins() {
        let s = section(
            "data:\n  virtual_files:\n    - { path: \"data/license.bin\", content: [1, 0, 0, 0] }",
        );
        let r = FileResolver::from_section(&s);
        assert_eq!(
            r.resolve("data/license.bin"),
            Some(Resolution::Virtual(vec![1, 0, 0, 0]))
        );
    }

    #[test]
    fn case_insensitive_and_slashes() {
        let s = section(
            "data:\n  redirects:\n    - { original: \"Data\\\\Config.BIN\", replacement: \"mods/config.bin\" }",
        );
        let r = FileResolver::from_section(&s);
        assert!(r.resolve("c:/game/data/config.bin").is_some());
    }
}

// ── In-process delivery: CreateFileW/A IAT hooks (Windows only) ──────────────

#[cfg(windows)]
pub use win_hook::install_file_hooks;

#[cfg(windows)]
mod win_hook {
    use std::os::raw::c_void;
    use std::sync::{Mutex, OnceLock};

    use super::{FileResolver, Resolution};
    use crate::sink::{self, FileEvent};
    use vmpx_instrument_rt::iat;

    type CreateFileW = unsafe extern "system" fn(
        name: *const u16,
        access: u32,
        share: u32,
        sa: *mut c_void,
        creation: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;

    type CreateFileA = unsafe extern "system" fn(
        name: *const u8,
        access: u32,
        share: u32,
        sa: *mut c_void,
        creation: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;

    static ORIGINAL_W: OnceLock<CreateFileW> = OnceLock::new();
    static ORIGINAL_A: OnceLock<CreateFileA> = OnceLock::new();
    static RESOLVER: OnceLock<Mutex<FileResolver>> = OnceLock::new();

    fn read_wide(p: *const u16) -> String {
        if p.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        // Safety: caller passes a NUL-terminated wide string per the Win32 ABI.
        unsafe {
            while *p.add(len) != 0 {
                len += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
        }
    }

    fn read_ansi(p: *const u8) -> String {
        if p.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        // Safety: caller passes a NUL-terminated ANSI string per the Win32 ABI.
        unsafe {
            while *p.add(len) != 0 {
                len += 1;
            }
            String::from_utf8_lossy(std::slice::from_raw_parts(p, len)).into_owned()
        }
    }

    /// Record the open and resolve a redirect replacement, if any.
    fn observe(path: &str, access: u32) -> Option<String> {
        let redirected = match RESOLVER.get().and_then(|m| m.lock().ok()).and_then(|r| r.resolve(path)) {
            // Virtual-file bytes are served by a separate read hook; the open
            // itself proceeds, so only a path redirect changes the call here.
            Some(Resolution::Redirect(repl)) => Some(repl),
            _ => None,
        };
        sink::record_file(&FileEvent { path: path.to_owned(), access, redirected: redirected.clone() });
        redirected
    }

    unsafe extern "system" fn hooked_w(
        name: *const u16,
        access: u32,
        share: u32,
        sa: *mut c_void,
        creation: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void {
        let original = *ORIGINAL_W.get().expect("hook installed before original saved");
        let path = read_wide(name);
        if let Some(repl) = observe(&path, access) {
            let wide: Vec<u16> = repl.encode_utf16().chain(std::iter::once(0)).collect();
            // Safety: wide is NUL-terminated and outlives the call.
            return unsafe { original(wide.as_ptr(), access, share, sa, creation, flags, template) };
        }
        // Safety: forwarding the original arguments unchanged.
        unsafe { original(name, access, share, sa, creation, flags, template) }
    }

    unsafe extern "system" fn hooked_a(
        name: *const u8,
        access: u32,
        share: u32,
        sa: *mut c_void,
        creation: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void {
        let original = *ORIGINAL_A.get().expect("hook installed before original saved");
        let path = read_ansi(name);
        if let Some(repl) = observe(&path, access) {
            let bytes: Vec<u8> = repl.bytes().chain(std::iter::once(0)).collect();
            // Safety: bytes is NUL-terminated and outlives the call.
            return unsafe { original(bytes.as_ptr(), access, share, sa, creation, flags, template) };
        }
        // Safety: forwarding the original arguments unchanged.
        unsafe { original(name, access, share, sa, creation, flags, template) }
    }

    /// Install the file hooks into `module_base`'s import table: `CreateFileW`
    /// always, `CreateFileA` when `ansi`. Opens are routed through `resolver`
    /// (redirects) and recorded to the file sink. In-process only. Succeeds as
    /// long as at least `CreateFileW` is hooked.
    ///
    /// # Errors
    /// Returns an error string if `CreateFileW` cannot be found or patched.
    pub fn install_file_hooks(module_base: u64, resolver: FileResolver, ansi: bool) -> Result<(), String> {
        let _ = RESOLVER.set(Mutex::new(resolver));

        let slot_w = iat::find_iat_slot(module_base, "kernel32", "CreateFileW")
            .ok_or("CreateFileW not found in import table (may be bound/delay-loaded)")?;
        let hook_w = hooked_w as *const () as usize as u64;
        let original_w = iat::patch_slot(slot_w, hook_w).map_err(|e| e.to_string())?;
        // Safety: the slot held a valid CreateFileW pointer before patching.
        let _ = ORIGINAL_W.set(unsafe { std::mem::transmute::<u64, CreateFileW>(original_w) });

        if ansi {
            if let Some(slot_a) = iat::find_iat_slot(module_base, "kernel32", "CreateFileA") {
                let hook_a = hooked_a as *const () as usize as u64;
                if let Ok(original_a) = iat::patch_slot(slot_a, hook_a) {
                    // Safety: the slot held a valid CreateFileA pointer before patching.
                    let _ = ORIGINAL_A.set(unsafe { std::mem::transmute::<u64, CreateFileA>(original_a) });
                }
            }
        }
        Ok(())
    }
}
